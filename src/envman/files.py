"""Important-file backup, recoverable deletion (trash), junk scanning, chmod.

Nothing here deletes data outright except `empty_trash`, which only removes
items that were already moved into envman's own trash.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import tarfile
import time
import uuid
from pathlib import Path

from .config import ConfigError, home
from .policy import is_secret, protected_reason


def backups_dir() -> Path:
    return home() / "backups"


def trash_dir() -> Path:
    return home() / "trash"


def _abs(p: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(p)))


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
    if is_secret(p):
        raise ConfigError(f"refusing to read secret-looking file: {p}")
    with p.open("rb") as f:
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


def _junk_candidates() -> list[tuple[Path, str]]:
    h = Path.home()
    return [
        (h / ".cache", "user cache (apps rebuild it)"),
        (h / "Library" / "Caches", "macOS user caches"),
        (h / ".npm" / "_cacache", "npm cache"),
        (h / ".cache" / "pip", "pip cache"),
        (h / ".gradle" / "caches", "gradle cache"),
        (h / ".local" / "share" / "Trash", "desktop trash"),
        (h / ".Trash", "macOS trash"),
        (h / "Library" / "Developer" / "Xcode" / "DerivedData", "Xcode build data"),
    ]


def find_junk(min_size: int = 1 << 20, scan_dir: str | None = None, old_days: int = 30) -> list[dict]:
    """Non-essential files: caches, trash, build leftovers, old logs/tmp files."""
    out = []
    for p, why in _junk_candidates():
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
    backups_dir().mkdir(parents=True, exist_ok=True)
    bid = time.strftime("%Y%m%d-%H%M%S") + (f"-{label}" if label else "") + "-" + uuid.uuid4().hex[:4]
    archive = backups_dir() / f"{bid}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for s in srcs:
            tar.add(s, arcname=str(s).lstrip("/\\").replace(":", ""))
    meta = {"id": bid, "created": int(time.time()), "paths": [str(s) for s in srcs],
            "size": archive.stat().st_size}
    (backups_dir() / f"{bid}.json").write_text(json.dumps(meta, indent=2))
    return meta


def list_backups() -> list[dict]:
    d = backups_dir()
    return [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))] if d.is_dir() else []


def restore_backup(bid: str, dest: str | None = None) -> str:
    """Extract a backup into `dest` (default: a new folder, never overwrites originals)."""
    archive = backups_dir() / f"{bid}.tar.gz"
    if not archive.exists():
        raise ConfigError(f"no such backup: {bid}")
    target = _abs(dest) if dest else Path.home() / "envman-restore" / bid
    if protected_reason(target):
        raise ConfigError(f"refusing to restore into {target}: {protected_reason(target)}")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    return str(target)


# ---- trash (recoverable delete) ----------------------------------------------

def trash(paths: list[str]) -> list[dict]:
    moved = []
    for raw in paths:
        p = _abs(raw)
        if not p.exists() and not p.is_symlink():
            raise ConfigError(f"not found: {p}")
        why = protected_reason(p)
        if why:
            raise ConfigError(f"refusing to delete {p}: {why}")
        tid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        slot = trash_dir() / tid
        slot.mkdir(parents=True)
        size = _size(p)
        shutil.move(str(p), str(slot / p.name))
        meta = {"id": tid, "original": str(p), "deleted": int(time.time()), "size": size}
        (slot / ".envman-trash.json").write_text(json.dumps(meta))
        moved.append(meta)
    return moved


def list_trash() -> list[dict]:
    d = trash_dir()
    if not d.is_dir():
        return []
    out = []
    for slot in sorted(d.iterdir()):
        m = slot / ".envman-trash.json"
        if m.exists():
            out.append(json.loads(m.read_text()))
    return out


def restore_trash(tid: str) -> str:
    slot = trash_dir() / tid
    m = slot / ".envman-trash.json"
    if not m.exists():
        raise ConfigError(f"no such trash item: {tid}")
    meta = json.loads(m.read_text())
    orig = Path(meta["original"])
    if orig.exists():
        raise ConfigError(f"{orig} exists again; move it away first")
    orig.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(slot / orig.name), str(orig))
    shutil.rmtree(slot)
    return str(orig)


def empty_trash(older_days: int = 30) -> dict:
    cutoff = time.time() - older_days * 86400
    freed, n = 0, 0
    for meta in list_trash():
        if meta["deleted"] <= cutoff:
            shutil.rmtree(trash_dir() / meta["id"], ignore_errors=True)
            freed += meta.get("size", 0)
            n += 1
    return {"removed": n, "freed": human(freed)}


# ---- permissions on files ----------------------------------------------------------

def chmod(path: str, mode: str) -> str:
    """mode is octal like '600' or '755'."""
    p = _abs(path)
    why = protected_reason(p)
    if why:
        raise ConfigError(f"refusing to chmod {p}: {why}")
    try:
        m = int(mode, 8)
    except ValueError:
        raise ConfigError(f"mode must be octal, got {mode!r}") from None
    if m & 0o002:
        raise ConfigError("refusing to make a path world-writable")
    os.chmod(p, m)
    return stat.filemode(p.stat().st_mode)


def find_loose_permissions(path: str, limit: int = 50) -> list[dict]:
    """World-writable files, and secret-looking files readable by group/others."""
    out = []
    for root, dirs, names in os.walk(_abs(path), onerror=lambda e: None):
        dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", "proc")]
        for n in names:
            p = Path(root, n)
            try:
                st = p.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                continue
            mode = st.st_mode
            if mode & 0o002:
                out.append({"path": str(p), "mode": stat.filemode(mode), "issue": "world-writable"})
            elif is_secret(p) and mode & 0o077:
                out.append({"path": str(p), "mode": stat.filemode(mode),
                            "issue": "secret readable by others (suggest 600)"})
            if len(out) >= limit:
                return out
    return out
