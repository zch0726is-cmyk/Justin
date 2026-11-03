"""Important-file backup, recoverable deletion (trash), junk scanning, chmod.

Nothing here deletes data outright except `empty_trash`, which only removes
items that were already moved into envman's own trash.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
import tarfile
import time
import uuid
from pathlib import Path

from . import platforms
from .config import ConfigError, home
from .policy import is_secret, protected_reason


def backups_dir() -> Path:
    return home() / "backups"


def trash_dir() -> Path:
    return home() / "trash"


def _abs(p: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(p)))


def _safe_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,120}", value):
        raise ConfigError("invalid backup or trash identifier")
    return value


def _private_json(path: Path, obj: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        json.dump(obj, out, indent=2)
        out.write("\n")


def _size(p: Path) -> int:
    if p.is_symlink() or p.is_file():
        return p.lstat().st_size
    total = 0
    for root, _, names in os.walk(p, onerror=lambda e: None):
        for n in names:
            try:
                total += os.lstat(os.path.join(root, n)).st_size
            except OSError:
                pass
    return total


def human(n: float) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024 or unit == "T":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return str(n)


# ---- inspection --------------------------------------------------------------

def list_dir(path: str, limit: int = 200) -> list[dict]:
    d = _abs(path)
    if not d.is_dir():
        raise ConfigError(f"not a directory: {d}")
    rows = []
    for e in sorted(d.iterdir(), key=lambda x: x.name)[:limit]:
        try:
            st = e.lstat()
        except OSError:
            continue
        rows.append({"name": e.name, "type": "dir" if e.is_dir() else "file",
                     "size": st.st_size, "mode": stat.filemode(st.st_mode),
                     "modified": int(st.st_mtime)})
    return rows


def read_text(path: str, max_bytes: int = 4096) -> str:
    p = _abs(path)
    # Resolve the target before applying the secret-file policy. In particular,
    # an innocently named symlink must not expose a protected credential file.
    real = p.resolve(strict=True)
    if is_secret(p) or is_secret(real):
        raise ConfigError(f"refusing to read secret-looking file: {p}")
    with real.open("rb") as f:
        data = f.read(max_bytes)
    if b"\0" in data:
        raise ConfigError("binary file")
    return data.decode("utf-8", "replace")


def disk_usage(path: str, top: int = 15) -> list[dict]:
    """Largest direct children of `path`."""
    d = _abs(path)
    rows = [{"path": str(c), "size": _size(c)} for c in d.iterdir()] if d.is_dir() else []
    rows.sort(key=lambda r: r["size"], reverse=True)
    return [{**r, "human": human(r["size"])} for r in rows[:top]]


def find_junk(min_size: int = 1 << 20, scan_dir: str | None = None, old_days: int = 30) -> list[dict]:
    """Non-essential files: caches, trash, build leftovers, old logs/tmp files."""
    out = []
    for p, why in platforms.current().junk_candidates():
        if p.exists():
            s = _size(p)
            if s >= min_size:
                out.append({"path": str(p), "size": s, "human": human(s), "reason": why})
    if scan_dir:
        cutoff = time.time() - old_days * 86400
        for root, dirs, names in os.walk(_abs(scan_dir), onerror=lambda e: None):
            for d in list(dirs):
                if d in ("__pycache__", ".pytest_cache", "node_modules", ".mypy_cache"):
                    p = Path(root, d)
                    s = _size(p)
                    if s >= min_size:
                        out.append({"path": str(p), "size": s, "human": human(s),
                                    "reason": f"{d} (regenerable)"})
                    dirs.remove(d)
                elif d.startswith(".git"):
                    dirs.remove(d)
            for n in names:
                if n.endswith((".log", ".tmp", ".bak", "~")) or n == ".DS_Store":
                    p = Path(root, n)
                    try:
                        st = p.lstat()
                    except OSError:
                        continue
                    if st.st_mtime < cutoff and st.st_size >= min_size:
                        out.append({"path": str(p), "size": st.st_size, "human": human(st.st_size),
                                    "reason": f"old {p.suffix or n} file"})
    out.sort(key=lambda r: r["size"], reverse=True)
    return out


# ---- backup --------------------------------------------------------------------

def backup(paths: list[str], label: str = "") -> dict:
    srcs = [_abs(p) for p in paths]
    missing = [str(p) for p in srcs if not p.exists()]
    if missing:
        raise ConfigError(f"not found: {', '.join(missing)}")
    store = backups_dir()
    store.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        store.chmod(0o700)
    safe_label = re.sub(r"[^A-Za-z0-9_-]", "-", label)[:40]
    bid = time.strftime("%Y%m%d-%H%M%S") + (f"-{safe_label}" if safe_label else "") + "-" + uuid.uuid4().hex[:4]
    archive = store / f"{bid}.tar.gz"
    fd = os.open(archive, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as out, tarfile.open(fileobj=out, mode="w:gz") as tar:
            for s in srcs:
                tar.add(s, arcname=str(s).lstrip("/\\").replace(":", ""))
        meta = {"id": bid, "created": int(time.time()), "paths": [str(s) for s in srcs],
                "size": archive.stat().st_size}
        _private_json(store / f"{bid}.json", meta)
    except Exception:
        archive.unlink(missing_ok=True)
        raise
    return meta


def list_backups() -> list[dict]:
    d = backups_dir()
    return [json.loads(f.read_text(encoding="utf-8-sig")) for f in sorted(d.glob("*.json"))] if d.is_dir() else []


def restore_backup(bid: str, dest: str | None = None) -> str:
    """Extract a backup into `dest` (default: a new folder, never overwrites originals)."""
    bid = _safe_id(bid)
    archive = backups_dir() / f"{bid}.tar.gz"
    if not archive.is_file():
        raise ConfigError(f"no such backup: {bid}")
    target = _abs(dest) if dest else Path.home() / "envman-restore" / bid
    why = protected_reason(target)
    if why:
        raise ConfigError(f"refusing to restore into {target}: {why}")
    if target.exists() or target.is_symlink():
        raise ConfigError(f"restore target already exists; refusing to overwrite: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".envman-restore-", dir=target.parent))
    try:
        with tarfile.open(archive) as tar:
            tar.extractall(staging, filter="data")
        if target.exists() or target.is_symlink():
            raise ConfigError(f"restore target already exists: {target}")
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return str(target)


# ---- trash (recoverable delete) ----------------------------------------------

def trash(paths: list[str]) -> list[dict]:
    # Validate the entire batch before moving anything. A mixed safe/protected
    # request must not leave the first safe file unexpectedly in the trash.
    srcs = [_abs(raw) for raw in paths]
    for i, p in enumerate(srcs):
        if not p.exists() and not p.is_symlink():
            raise ConfigError(f"not found: {p}")
        why = protected_reason(p)
        if why:
            raise ConfigError(f"refusing to delete {p}: {why}")
        if any(p == other or p in other.parents or other in p.parents
               for j, other in enumerate(srcs) if i != j):
            raise ConfigError("trash paths must be distinct and must not overlap")
    moved = []
    slot = None
    pending = None
    try:
        for p in srcs:
            tid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            slot = trash_dir() / tid
            slot.mkdir(parents=True, mode=0o700)
            size = _size(p)
            pending = p
            shutil.move(str(p), str(slot / p.name))
            meta = {"id": tid, "original": str(p), "deleted": int(time.time()), "size": size}
            _private_json(slot / ".envman-trash.json", meta)
            moved.append(meta)
            pending = None
            slot = None
    except Exception:
        # Best-effort rollback for failures during a multi-file operation.
        if slot is not None and slot.exists():
            if pending is not None:
                source = slot / pending.name
                if (source.exists() or source.is_symlink()) and not (pending.exists() or pending.is_symlink()):
                    shutil.move(str(source), str(pending))
            shutil.rmtree(slot, ignore_errors=True)
        for entry in reversed(moved):
            previous = trash_dir() / entry["id"]
            original = Path(entry["original"])
            source = previous / original.name
            if (source.exists() or source.is_symlink()) and not (original.exists() or original.is_symlink()):
                shutil.move(str(source), str(original))
                shutil.rmtree(previous)
        raise
    return moved


def list_trash() -> list[dict]:
    d = trash_dir()
    if not d.is_dir():
        return []
    out = []
    for slot in sorted(d.iterdir()):
        m = slot / ".envman-trash.json"
        if m.exists():
            out.append(json.loads(m.read_text(encoding="utf-8-sig")))
    return out


def restore_trash(tid: str) -> str:
    slot = trash_dir() / _safe_id(tid)
    m = slot / ".envman-trash.json"
    if not m.exists():
        raise ConfigError(f"no such trash item: {tid}")
    meta = json.loads(m.read_text(encoding="utf-8-sig"))
    orig = Path(meta["original"])
    if orig.exists() or orig.is_symlink():
        raise ConfigError(f"{orig} exists again; move it away first")
    orig.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(slot / orig.name), str(orig))
    shutil.rmtree(slot)
    return str(orig)


def empty_trash(older_days: int = 30) -> dict:
    if older_days < 0:
        raise ConfigError("older_days must be nonnegative")
    cutoff = time.time() - older_days * 86400
    freed, n, failed = 0, 0, []
    for meta in list_trash():
        if meta["deleted"] <= cutoff:
            try:
                shutil.rmtree(trash_dir() / _safe_id(meta["id"]))
            except OSError as e:
                failed.append({"id": meta["id"], "error": str(e)})
                continue
            freed += meta.get("size", 0)
            n += 1
    return {"removed": n, "freed": human(freed), "failed": failed}


# ---- permissions on files ----------------------------------------------------------

def chmod(path: str, mode: str) -> str:
    """POSIX: octal mode like '600'. Windows: '600' means owner-only access (icacls)."""
    p = _abs(path)
    why = protected_reason(p)
    if why:
        raise ConfigError(f"refusing to change permissions of {p}: {why}")
    if not p.exists():
        raise ConfigError(f"not found: {p}")
    try:
        return platforms.current().set_mode(p, mode)
    except ValueError as e:
        raise ConfigError(str(e)) from None


def find_loose_permissions(path: str, limit: int = 50) -> list[dict]:
    """World-writable files and secret-looking files others can read."""
    return platforms.current().loose_permissions(_abs(path), limit)
