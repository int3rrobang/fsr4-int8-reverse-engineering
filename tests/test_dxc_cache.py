#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for provider/scripts/dxc_cache.py content-hash DXBC cache."""
from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "provider" / "scripts"))

import dxc_cache as dc  # noqa: E402


def _make_fake_dxc(tmp: Path) -> Path:
    script = tmp / "fake_dxc.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        "if '--version' in sys.argv:\n"
        "    print('fake-dxc 1.9.0')\n"
        "    sys.exit(0)\n"
        "if '-dumpbin' in sys.argv:\n"
        "    print('define void @main() { ret void }')\n"
        "    sys.exit(0)\n"
        "fo = sys.argv[sys.argv.index('-Fo') + 1]\n"
        "src = Path(sys.argv[1]).read_bytes()\n"
        "Path(fo).write_bytes(b'DXBC' + src)\n",
        encoding="utf8",
    )
    if os.name == "nt":
        # Windows cannot execute a shebang script directly; wrap it in a .cmd shim.
        wrapper = tmp / "fake_dxc.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf8")
        return wrapper
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


class TestDxcCache(unittest.TestCase):
    def test_cache_key_ignores_paths_but_tracks_transitive_includes_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dxc = str(_make_fake_dxc(root))
            inc_a = root / "inc_a"
            inc_b = root / "inc_b"
            inc_a.mkdir()
            inc_b.mkdir()
            (inc_a / "common.hlsli").write_text("#define K 1\n", encoding="utf8")
            (inc_b / "common.hlsli").write_text("#define K 1\n", encoding="utf8")
            shader = root / "test.hlsl"
            shader.write_text('#include "common.hlsli"\nvoid main() {}\n', encoding="utf8")

            j1 = dc.CompileJob("k", shader, ("-T", "cs_6_6", "-I", str(inc_a)), root / "o1.dxbc")
            j2 = dc.CompileJob("k", shader, ("-T", "cs_6_6", "-I", str(inc_b)), root / "o2.dxbc")
            self.assertEqual(dc._cache_key(dxc, j1), dc._cache_key(dxc, j2))

            # Flag change -> different key
            j3 = dc.CompileJob("k", shader, ("-T", "cs_6_6", "-DLITE_K=2", "-I", str(inc_a)), root / "o3.dxbc")
            self.assertNotEqual(dc._cache_key(dxc, j1), dc._cache_key(dxc, j3))

            # Transitive include content change -> different key
            (inc_a / "common.hlsli").write_text("#define K 2\n", encoding="utf8")
            self.assertNotEqual(dc._cache_key(dxc, j1), dc._cache_key(dxc, j2))

    def test_compile_batch_miss_then_hit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dxc = str(_make_fake_dxc(root))
            cache = root / "cache"
            shader = root / "s.hlsl"
            shader.write_text("void main() {}\n", encoding="utf8")

            job1 = dc.CompileJob("a", shader, ("-T", "cs_6_6"), root / "out1.dxbc", verify_vega=True)
            res1, hits1, comp1 = dc.compile_batch([job1], dxc, cache_dir=cache, max_workers=1)
            self.assertEqual((hits1, comp1), (0, 1))
            self.assertTrue(res1["a"].startswith(b"DXBC"))

            job2 = dc.CompileJob("a", shader, ("-T", "cs_6_6"), root / "out2.dxbc", verify_vega=True)
            res2, hits2, comp2 = dc.compile_batch([job2], dxc, cache_dir=cache, max_workers=1)
            self.assertEqual((hits2, comp2), (1, 0))
            self.assertEqual(res1["a"], res2["a"])


if __name__ == "__main__":
    unittest.main()
