#!/usr/bin/env python3
"""Retarget an unpacked arm64 iOS .app to the arm64 iOS Simulator, for a
launch smoke test on an Apple Silicon Mac. Rewrites LC_BUILD_VERSION platform
2 (iOS) -> 7 (iOS Simulator) in the main executable and fixes Info.plist.
Never ship the result: it is for CI only.

    make_sim_app.py path/to/Luma.app
"""
import plistlib
import struct
import sys
from pathlib import Path

LC_BUILD_VERSION = 0x32
PLATFORM_IOS, PLATFORM_IOSSIMULATOR = 2, 7


def retarget(binary: bytearray) -> int:
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from("<8I", binary, 0)
    assert magic == 0xFEEDFACF, "not a thin 64-bit Mach-O"
    off, changed = 32, 0
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<2I", binary, off)
        if cmd == LC_BUILD_VERSION:
            platform = struct.unpack_from("<I", binary, off + 8)[0]
            if platform == PLATFORM_IOS:
                struct.pack_into("<I", binary, off + 8, PLATFORM_IOSSIMULATOR)
                changed += 1
        off += size
    return changed


def main(app: str) -> int:
    app_path = Path(app)
    info_path = app_path / "Info.plist"
    info = plistlib.loads(info_path.read_bytes())
    exe = app_path / info["CFBundleExecutable"]
    data = bytearray(exe.read_bytes())
    if retarget(data) != 1:
        print("error: expected exactly one iOS LC_BUILD_VERSION", file=sys.stderr)
        return 1
    exe.write_bytes(bytes(data))
    info["CFBundleSupportedPlatforms"] = ["iPhoneSimulator"]
    info["DTPlatformName"] = "iphonesimulator"
    info_path.write_bytes(plistlib.dumps(info, fmt=plistlib.FMT_BINARY))
    print(f"retargeted {exe} to the iOS Simulator")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
