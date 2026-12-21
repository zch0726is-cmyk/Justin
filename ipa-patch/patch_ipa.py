#!/usr/bin/env python3
"""Patch Luma 0.12.0 (build 11) into an unsigned 0.12.1 IPA.

    python3 patch_ipa.py --ipa input/Luma-0.12-unsigned.ipa \
        --dylib build/LumaFix.dylib --out build/Luma-0.12.1-unsigned.ipa

Steps:
  1. In-place arm64 instruction patches (see PATCHES). Each one checks the
     original bytes first; any mismatch aborts without writing anything.
  2. Adds LC_LOAD_WEAK_DYLIB @executable_path/Frameworks/LumaFix.dylib and
     copies the dylib in (skip with --no-dylib).
  3. Optionally bundles compiled Core ML models (--model, repeatable:
     LumaVision.mlmodelc, LumaDepth.mlmodelc, LumaMotion.mlmodelc), which
     LumaFix runs alongside the app's own scene classification.
  4. Bumps CFBundleShortVersionString / CFBundleVersion.

The output is unsigned, like the input: sign it with your own certificate
(Xcode, Sideloadly, AltStore, ...) before installing. Runs on Linux or macOS
with the standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import plistlib
import shutil
import struct
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

APP = "Payload/Luma.app"
EXECUTABLE = f"{APP}/Luma"
DYLIB_NAME = "LumaFix.dylib"
DYLIB_INSTALL = f"@executable_path/Frameworks/{DYLIB_NAME}"
MODEL_NAMES = {"LumaVision.mlmodelc", "LumaDepth.mlmodelc", "LumaMotion.mlmodelc", "LumaScene.mlmodelc"}
TEXT_VMADDR = 0x100000000  # __TEXT maps file offset 0 here

EXPECTED_VERSION = ("0.12.0", "11")
NEW_VERSION = ("0.12.1", "12")


@dataclass(frozen=True)
class Patch:
    group: str
    address: int
    original: str  # little-endian instruction bytes, hex
    patched: str
    asm: str


# Addresses and original bytes come from the 0.12.0 binary; see
# docs/luma-0.12-reverse-engineering.md and ipa-patch/README.md.
PATCHES = [
    # CameraScreen.displayedHint: show pose tips without a tap.
    # Was: guard pose >= 1; k = pose % (n + 1). Now: k = (pose + 1) % (n + 1),
    # so the default state shows poses[0], each tap advances, and the last
    # step returns to the general hint.
    Patch("pose-default", 0x10001C0D0, "1f0500f1", "1c050091", "cmp x8,#1 -> add x28,x8,#1"),
    Patch("pose-default", 0x10001C0D4, "ab0c0054", "1f2003d5", "b.lt -> nop"),
    Patch("pose-default", 0x10001C0E8, "fc9f42f9", "1f2003d5", "ldr x28,[sp,#0x538] -> nop"),
    # CameraScreen.hint: subject motion > 0.54 replaced every hint with
    # "动态抓拍，AI 暂不裁切". Raise to 0.85 so people adjusting a pose keep
    # their tips.
    Patch("motion-hint", 0x10001BA24, "28ae8752", "48339352", "mov w8,#0x3d71 -> #0x999a"),
    Patch("motion-hint", 0x10001BA28, "48e1a772", "28eba772", "movk w8,#0x3f0a -> #0x3f59 (0.54 -> 0.85)"),
    # VisionGuide.read: labels = results.prefix(12).filter { conf > 0.15 }.
    # Use prefix(8) and > 0.25 so weak tail labels stop deciding the scene.
    Patch("labels", 0x100078134, "1f3000f1", "1f2000f1", "cmp x0,#12 -> #8"),
    Patch("labels", 0x100078138, "88018052", "08018052", "mov w8,#12 -> #8"),
    Patch("labels", 0x1000781A0, "48339352", "08008052", "mov w8,#0x999a -> #0"),
    Patch("labels", 0x1000781A4, "28c3a772", "08d0a772", "movk w8,#0x3e19 -> #0x3e80 (0.15 -> 0.25)"),
    # Developer.encode: CGImageDestination type "public.jpeg" -> "public.heic"
    # (Swift small string in x0/x1; same length).
    Patch("heic", 0x100073E38, "c045edf2", "c005edf2", 'movk x0,"j." -> "h."'),
    Patch("heic", 0x100073E3C, "01ae8cd2", "a12c8dd2", 'mov x1,"pe" -> "ei"'),
    Patch("heic", 0x100073E40, "e10ca0f2", "610ca0f2", 'movk x1,"g" -> "c"'),
]

LC_LOAD_WEAK_DYLIB = 0x80000018
LC_LOAD_DYLIB = 0xC
LC_CODE_SIGNATURE = 0x1D
MH_MAGIC_64 = 0xFEEDFACF


class PatchError(Exception):
    pass


def apply_patches(binary: bytearray, groups: set[str] | None = None) -> list[Patch]:
    """Checks every selected patch first, then writes them all."""
    selected = [p for p in PATCHES if groups is None or p.group in groups]
    for p in selected:
        off = p.address - TEXT_VMADDR
        have = bytes(binary[off:off + 4]).hex()
        if have == p.patched:
            raise PatchError(f"{p.address:#x} already patched ({p.group}); use the original IPA")
        if have != p.original:
            raise PatchError(f"{p.address:#x} ({p.group}): expected {p.original}, found {have}; "
                             "this is not Luma 0.12.0 build 11")
    for p in selected:
        off = p.address - TEXT_VMADDR
        binary[off:off + 4] = bytes.fromhex(p.patched)
    return selected


def load_commands(binary: bytes):
    magic, _cpu, _sub, _ftype, ncmds, sizeofcmds, _flags, _res = struct.unpack_from("<8I", binary, 0)
    if magic != MH_MAGIC_64:
        raise PatchError("not a thin 64-bit Mach-O")
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<2I", binary, off)
        yield off, cmd, size
        off += size
    return


def add_weak_dylib(binary: bytearray, install_name: str) -> None:
    magic, cpu, sub, ftype, ncmds, sizeofcmds, flags, res = struct.unpack_from("<8I", binary, 0)
    first_section = None
    for off, cmd, size in load_commands(binary):
        if cmd == LC_CODE_SIGNATURE:
            raise PatchError("binary is signed; start from the unsigned IPA")
        if cmd in (LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB):
            name_off = struct.unpack_from("<I", binary, off + 8)[0]
            name = bytes(binary[off + name_off:off + size]).split(b"\0")[0].decode()
            if name == install_name:
                raise PatchError(f"{install_name} already linked")
        if cmd == 0x19:  # LC_SEGMENT_64: find the first section's file offset
            nsects = struct.unpack_from("<I", binary, off + 64)[0]
            for i in range(nsects):
                s = off + 72 + i * 80
                sect_off = struct.unpack_from("<I", binary, s + 48)[0]
                if sect_off and (first_section is None or sect_off < first_section):
                    first_section = sect_off
    name = install_name.encode() + b"\0"
    cmdsize = (24 + len(name) + 7) & ~7
    end = 32 + sizeofcmds
    if first_section is None or end + cmdsize > first_section:
        raise PatchError("no room for another load command")
    if any(binary[end:end + cmdsize]):
        raise PatchError("load command padding is not empty")
    cmd = struct.pack("<6I", LC_LOAD_WEAK_DYLIB, cmdsize, 24, 2, 0x10000, 0x10000) + name
    binary[end:end + cmdsize] = cmd.ljust(cmdsize, b"\0")
    struct.pack_into("<8I", binary, 0, magic, cpu, sub, ftype, ncmds + 1, sizeofcmds + cmdsize, flags, res)


def patch_ipa(src: Path, out: Path, dylib: Path | None, groups: set[str] | None = None,
              models: list[Path] | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                target = (root / info.filename).resolve()
                if not str(target).startswith(str(root.resolve())):
                    raise PatchError(f"unsafe path in IPA: {info.filename}")
            z.extractall(root)
        exe = root / EXECUTABLE
        plist_path = root / APP / "Info.plist"
        if not exe.is_file() or not plist_path.is_file():
            raise PatchError(f"{EXECUTABLE} not found: is this the Luma IPA?")

        info = plistlib.loads(plist_path.read_bytes())
        version = (info.get("CFBundleShortVersionString"), info.get("CFBundleVersion"))
        if version != EXPECTED_VERSION:
            raise PatchError(f"expected version {EXPECTED_VERSION}, found {version}")

        binary = bytearray(exe.read_bytes())
        applied = apply_patches(binary, groups)
        if dylib is not None:
            add_weak_dylib(binary, DYLIB_INSTALL)
            frameworks = root / APP / "Frameworks"
            frameworks.mkdir(exist_ok=True)
            shutil.copy2(dylib, frameworks / DYLIB_NAME)
        exe.write_bytes(bytes(binary))
        exe.chmod(0o755)
        for model in models or []:
            if dylib is None:
                raise PatchError("--model needs the LumaFix dylib, which is what runs it")
            if model.name not in MODEL_NAMES or not model.is_dir():
                raise PatchError(f"--model must be a compiled model directory: {', '.join(sorted(MODEL_NAMES))}")
            shutil.copytree(model, root / APP / model.name)

        info["CFBundleShortVersionString"], info["CFBundleVersion"] = NEW_VERSION
        plist_path.write_bytes(plistlib.dumps(info, fmt=plistlib.FMT_BINARY))

        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.rglob("*")):
                rel = path.relative_to(root).as_posix()
                if path.is_dir():
                    continue
                zi = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
                zi.external_attr = (path.stat().st_mode & 0o777 | 0o100000) << 16
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, path.read_bytes())
        return {
            "patches": [f"{p.group} {p.address:#x}: {p.asm}" for p in applied],
            "dylib": DYLIB_INSTALL if dylib else None,
            "models": [m.name for m in models or []],
            "version": NEW_VERSION,
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ipa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dylib", type=Path, help="LumaFix.dylib built for arm64 iOS")
    ap.add_argument("--no-dylib", action="store_true", help="binary patches only")
    ap.add_argument("--model", type=Path, action="append", default=[],
                    help="compiled model to bundle (repeatable): " + ", ".join(sorted(MODEL_NAMES)))
    ap.add_argument("--only", nargs="*", help="patch groups to apply (default: all)",
                    choices=sorted({p.group for p in PATCHES}))
    args = ap.parse_args(argv)
    if not args.no_dylib and args.dylib is None:
        ap.error("--dylib is required unless --no-dylib")
    try:
        result = patch_ipa(args.ipa, args.out, None if args.no_dylib else args.dylib,
                           set(args.only) if args.only else None, args.model)
    except PatchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for line in result["patches"]:
        print("patched", line)
    print("dylib:", result["dylib"] or "none")
    print("models:", ", ".join(result["models"]) or "none")
    print("version:", ".".join(result["version"][:1]), "build", result["version"][1])
    print("sha256:", result["sha256"])
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
