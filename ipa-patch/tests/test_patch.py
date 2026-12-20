import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import patch_ipa as P  # noqa: E402

IPA = HERE.parent / "input" / "Luma-0.12-unsigned.ipa"


def original_binary() -> bytearray:
    with zipfile.ZipFile(IPA) as z:
        return bytearray(z.read(P.EXECUTABLE))


class PatchTableTests(unittest.TestCase):
    def test_patches_are_word_aligned_and_distinct(self):
        addrs = [p.address for p in P.PATCHES]
        self.assertEqual(len(addrs), len(set(addrs)))
        for p in P.PATCHES:
            self.assertEqual(p.address % 4, 0)
            self.assertEqual(len(bytes.fromhex(p.original)), 4)
            self.assertEqual(len(bytes.fromhex(p.patched)), 4)
            self.assertNotEqual(p.original, p.patched)

    def test_heic_string(self):
        # x0/x1 hold the Swift small string after the patch.
        b = original_binary()
        P.apply_patches(b, {"heic"})
        def imm(addr):
            word = struct.unpack_from("<I", b, addr - P.TEXT_VMADDR)[0]
            return (word >> 5) & 0xFFFF, (word >> 21) & 3
        x0 = x1 = 0
        for a in (0x100073E2C, 0x100073E30, 0x100073E34, 0x100073E38):
            v, hw = imm(a); x0 |= v << (16 * hw)
        for a in (0x100073E3C, 0x100073E40):
            v, hw = imm(a); x1 |= v << (16 * hw)
        text = (struct.pack("<Q", x0) + struct.pack("<Q", x1)[:3]).decode()
        self.assertEqual(text, "public.heic")


@unittest.skipUnless(IPA.exists(), "input IPA not present")
class BinaryTests(unittest.TestCase):
    def test_original_bytes_match(self):
        b = original_binary()
        applied = P.apply_patches(b)
        self.assertEqual(len(applied), len(P.PATCHES))

    def test_double_patch_refused(self):
        b = original_binary()
        P.apply_patches(b)
        with self.assertRaises(P.PatchError):
            P.apply_patches(b)

    def test_mismatch_writes_nothing(self):
        b = original_binary()
        last = P.PATCHES[-1]
        off = last.address - P.TEXT_VMADDR
        b[off:off + 4] = b"\0\0\0\0"
        before = bytes(b)
        with self.assertRaises(P.PatchError):
            P.apply_patches(b)
        self.assertEqual(bytes(b), before)

    def test_add_weak_dylib(self):
        b = original_binary()
        ncmds = struct.unpack_from("<I", b, 16)[0]
        P.add_weak_dylib(b, P.DYLIB_INSTALL)
        self.assertEqual(struct.unpack_from("<I", b, 16)[0], ncmds + 1)
        last = list(P.load_commands(b))[-1]
        self.assertEqual(last[1], P.LC_LOAD_WEAK_DYLIB)
        self.assertIn(P.DYLIB_INSTALL.encode(), bytes(b[last[0]:last[0] + last[2]]))
        with self.assertRaises(P.PatchError):
            P.add_weak_dylib(b, P.DYLIB_INSTALL)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            dylib = Path(tmp) / "LumaFix.dylib"
            dylib.write_bytes(b"\xcf\xfa\xed\xfe")
            out = Path(tmp) / "out.ipa"
            result = P.patch_ipa(IPA, out, dylib)
            self.assertEqual(result["version"], P.NEW_VERSION)
            with zipfile.ZipFile(out) as z:
                names = set(z.namelist())
                self.assertIn(f"{P.APP}/Frameworks/LumaFix.dylib", names)
                exe = z.getinfo(P.EXECUTABLE)
                self.assertTrue((exe.external_attr >> 16) & 0o111)
            with self.assertRaises(P.PatchError):  # output is not a valid input
                P.patch_ipa(out, Path(tmp) / "again.ipa", dylib)

    def test_models_bundled(self):
        with tempfile.TemporaryDirectory() as tmp:
            dylib = Path(tmp) / "LumaFix.dylib"
            dylib.write_bytes(b"\xcf\xfa\xed\xfe")
            models = []
            for name in ("LumaVision.mlmodelc", "LumaDepth.mlmodelc"):
                m = Path(tmp) / name
                m.mkdir()
                (m / "coremldata.bin").write_bytes(b"x")
                models.append(m)
            out = Path(tmp) / "out.ipa"
            result = P.patch_ipa(IPA, out, dylib, models=models)
            self.assertEqual(result["models"], ["LumaVision.mlmodelc", "LumaDepth.mlmodelc"])
            with zipfile.ZipFile(out) as z:
                for name in ("LumaVision", "LumaDepth"):
                    self.assertIn(f"{P.APP}/{name}.mlmodelc/coremldata.bin", z.namelist())
            with self.assertRaises(P.PatchError):  # models need the dylib
                P.patch_ipa(IPA, Path(tmp) / "x.ipa", None, models=models)
            other = Path(tmp) / "Other.mlmodelc"
            other.mkdir()
            with self.assertRaises(P.PatchError):  # unknown model name
                P.patch_ipa(IPA, Path(tmp) / "y.ipa", dylib, models=[other])

if __name__ == "__main__":
    unittest.main()
