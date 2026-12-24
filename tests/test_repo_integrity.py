#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Repository integrity tests: pins, manifests, taxonomy, mutant anchors, privacy & binaries."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "provider" / "scripts"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Split literals keep this test file itself free of the audited strings.
PRIVACY_RE = re.compile(
    "ko" + "sta|Insane" + "RamZes|GOG\\." + "Rip|C:\\\\" + "Users|D:\\\\" + "pro" + "jects|amd" + "viz|cybo" + "man",
    re.IGNORECASE,
)
BINARY_EXT_RE = re.compile(r"\.(dll|exe|pdb|obj|lib)$", re.IGNORECASE)
DXBC_EXT_RE = re.compile(r"\.dxbc$", re.IGNORECASE)
# Files allowed to mention example paths/names in historical docs or tests
PRIVACY_SKIP_PREFIXES = (
    "docs/FSR4_REVERSE_ENGINEERING_NOTEBOOK.md",
    "docs/notebook/",
    "legacy/",
    "tests/test_targets_contract.py",  # synthetic local-path leak fixture
)


class TestRepoIntegrity(unittest.TestCase):
    def test_correctness_taxonomy_self_test(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "correctness_taxonomy.py")],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, f"correctness_taxonomy self-test failed:\n{proc.stdout}\n{proc.stderr}")

    def test_kernel_pins_integrity(self):
        pins_path = REPO_ROOT / "provider" / "shaders" / "kernel_pins.json"
        self.assertTrue(pins_path.is_file(), "provider/shaders/kernel_pins.json missing")
        data = json.loads(pins_path.read_text(encoding="utf8"))
        self.assertEqual(data.get("schema"), "public_kernel_pins_v1")
        kernels = data.get("kernels") or {}
        self.assertGreater(len(kernels), 0)
        for key, entry in kernels.items():
            base_rel = key.split("@", 1)[0]
            self.assertTrue((REPO_ROOT / base_rel).is_file(), f"pinned kernel missing on disk: {base_rel}")
            self.assertRegex(entry.get("dxbc_sha256", ""), SHA256_RE, f"bad dxbc_sha256 for {key}")
            if "full_k" in entry:
                self.assertIn(entry["full_k"], (1, 2, 4), f"unexpected full_k for {key}")

    def test_lite_manifest_sources_exist(self):
        mpath = REPO_ROOT / "provider" / "shaders" / "reimpl412_lite" / "manifest_412_lite_1080.json"
        self.assertTrue(mpath.is_file())
        data = json.loads(mpath.read_text(encoding="utf8"))
        self.assertRegex(data.get("t18_sha256", ""), SHA256_RE)
        for entry in data.get("passes", []):
            k = entry.get("kernel")
            if k:
                # Kernels may live under provider/shaders/ or repo root
                p1 = REPO_ROOT / k
                p2 = REPO_ROOT / "provider" / "shaders" / k
                p3 = mpath.parent / k
                self.assertTrue(
                    p1.is_file() or p2.is_file() or p3.is_file(),
                    f"lite manifest kernel missing: {k}",
                )

    def test_mutation_anchors_match_live_shaders(self):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "autoresearch" / "tests" / "mutation_test.py"),
             "--mode", "all", "--check-anchors"],
            capture_output=True, text=True,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"mutation anchor check failed:\n{proc.stdout}\n{proc.stderr}",
        )

    def test_no_tracked_binaries_or_personal_paths(self):
        proc = subprocess.run(
            ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        bad_bins = [f for f in tracked if BINARY_EXT_RE.search(f) or (DXBC_EXT_RE.search(f) and not f.startswith("legacy/"))]
        self.assertEqual(bad_bins, [], f"compiled binaries tracked in git: {bad_bins}")

        leaks: list[str] = []
        for rel in tracked:
            if any(rel.startswith(pref) for pref in PRIVACY_SKIP_PREFIXES):
                continue
            p = REPO_ROOT / rel
            if not p.is_file() or p.stat().st_size > 2_000_000:
                continue
            try:
                text = p.read_text(encoding="utf8")
            except UnicodeDecodeError:
                continue
            for idx, line in enumerate(text.splitlines(), 1):
                if PRIVACY_RE.search(line):
                    leaks.append(f"{rel}:{idx}")
                    break
        self.assertEqual(leaks, [], f"personal path/username patterns found in: {leaks}")


if __name__ == "__main__":
    unittest.main()
