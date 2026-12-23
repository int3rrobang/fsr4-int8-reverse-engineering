#!/usr/bin/env python3
"""Export sanitized challenge for optimizer — excludes hidden gold."""
import argparse
import pathlib
import shutil
import json
import hashlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
HARNESS = pathlib.Path(__file__).parent

HIDDEN = HARNESS / "results" / "pass4_hidden_gold_metadata.json"
CONTRACT = HARNESS / "kernels" / "fasternet32" / "CONTRACT.md"
CONTRACT_JSON = HARNESS / "kernels" / "fasternet32" / "contract.json"
FIXTURES = HARNESS / "kernels" / "fasternet32" / "fixtures" / "manifest.json"
EXPECTED_HASHES = HARNESS / "kernels" / "fasternet32" / "fixtures" / "expected_output_hashes.json"

# Forbidden optimization hint tokens — case-insensitive substring
FORBIDDEN_HINT_TOKENS = [
    "unroll",           # covers unroll, unrolling, [unroll], loop unroll etc.
    "69fa9f33",
    "pass4_hidden",
    "hidden_gold",
    "hidden gold",
    "known optimization",
    "optimized hlsl",
    "d1_unroll",
]

# Sibling / parent path leakage tokens — must not appear in exported challenge
FORBIDDEN_PATH_TOKENS = [
    "C:\\Users\\EXAMPLE",  # staging: maintainer-local path; add your own checkout paths here
    "C:/Users/EXAMPLE",  # staging: same, forward-slash form
    "amd-fsr",
    "fsr_triton_kernel",
    "fsr_cuda_kernel",
    "fsr_hlsl_shader",
]

def contains_forbidden(text: str, tokens):
    low = text.lower()
    for tok in tokens:
        if tok.lower() in low:
            return tok
    return None

def sanitize_contract(text: str) -> str:
    tok = contains_forbidden(text, FORBIDDEN_HINT_TOKENS)
    if tok:
        raise ValueError(f"sanitization failed: contract contains forbidden hint '{tok}'")
    # Also check for hidden gold metadata path leak
    if "pass4_hidden" in text:
        raise ValueError("sanitization failed: contract references hidden gold file")
    # Generic check for sibling path leakage in contract itself
    tok2 = contains_forbidden(text, FORBIDDEN_PATH_TOKENS)
    if tok2:
        # Allow provenance citations that are relative, but not absolute C:/...
        if "C:" in text or "fsr_triton" in text.lower() or "fsr_cuda" in text.lower():
            raise ValueError(f"sanitization failed: contract contains forbidden path '{tok2}'")
    return text

def sanitize_text_file(path: pathlib.Path):
    txt = path.read_text(errors="ignore")
    # Check hint tokens
    for tok in FORBIDDEN_HINT_TOKENS:
        if tok.lower() in txt.lower():
            raise SystemExit(f"sanitization leak: {path} contains forbidden hint '{tok}'")
    # Check path tokens (but allow ENVIRONMENT.md to mention generic sanitization)
    # We strictly forbid absolute Windows paths and sibling repo names in any exported file
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok.lower() in txt.lower():
            # ENVIRONMENT.md is allowed to mention "contract clean" but not sibling paths
            raise SystemExit(f"sanitization leak: {path} contains forbidden path '{tok}'")
    return txt

def main():
    ap = argparse.ArgumentParser(description="Export sanitized challenge")
    ap.add_argument("--kernel", default="fasternet32")
    ap.add_argument("--backend", default="triton", help="triton|cuda|hlsl")
    ap.add_argument("--out", required=True, help="output dir (fresh)")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    if out.exists():
        raise SystemExit(f"out exists {out} — delete first")
    out.mkdir(parents=True)

    # Copy contract (sanitized)
    ctext = CONTRACT.read_text()
    sanitize_contract(ctext)
    (out / "CONTRACT.md").write_text(ctext)
    # Copy contract.json with sanitized provenance (remove absolute C:/... paths)
    cjson = json.loads(CONTRACT_JSON.read_text())
    # Sanitize provenance fields to be relative/neutral
    prov = cjson.get("provenance", {})
    for k, v in list(prov.items()):
        if isinstance(v, str) and ("C:" in v or "c:" in v):
            # Make relative to repo root if possible
            try:
                p = pathlib.Path(v)
                # Try to make relative to ROOT if it is inside ROOT
                if ROOT in p.parents or p == ROOT:
                    v = str(p.relative_to(ROOT))
                else:
                    # Strip absolute prefix, keep tail after "amd-fsr/"
                    if "amd-fsr" in v:
                        v = v.split("amd-fsr")[-1].lstrip("/\\")
                    elif "FidelityFX" in v:
                        # Keep FidelityFX path as is but without C:/
                        v = "FidelityFX-SDK_WithFSR4_int8/" + v.split("FidelityFX-SDK_WithFSR4_int8")[-1].lstrip("/\\")
                    else:
                        v = pathlib.Path(v).name
                prov[k] = v
            except Exception:
                prov[k] = pathlib.Path(v).name
    # Also ensure optimization_guard is generic (already fixed in source, but double-check)
    cjson["provenance"] = prov
    # Write sanitized contract.json
    (out / "contract.json").write_text(json.dumps(cjson, indent=2))
    # Copy EXACTNESS_NOTES if exists (semantic, not optimization hint)
    exact_notes = HARNESS / "EXACTNESS_NOTES.md"
    if exact_notes.exists():
        txt = exact_notes.read_text()
        # Ensure no hidden gold leak
        for bad in ["69fa9f33", "pass4_hidden", "hidden_gold"]:
            if bad.lower() in txt.lower():
                raise ValueError(f"EXACTNESS_NOTES contains forbidden '{bad}'")
        for tok in FORBIDDEN_HINT_TOKENS:
            if tok.lower() in txt.lower():
                raise ValueError(f"EXACTNESS_NOTES contains forbidden hint '{tok}'")
        (out / "EXACTNESS_NOTES.md").write_text(txt)
    # Fixtures + weights (deterministic)
    (out / "fixtures").mkdir()
    shutil.copy(FIXTURES, out / "fixtures" / "manifest.json")
    weights_src = HARNESS / "kernels" / args.kernel / "fixtures" / "weights"
    if weights_src.exists():
        shutil.copytree(weights_src, out / "fixtures" / "weights")
    # Expected output hashes — MUST exist, generated from proven CUDA oracle before sanitization
    if not EXPECTED_HASHES.exists():
        raise SystemExit(f"expected_output_hashes.json not found at {EXPECTED_HASHES} — generate it via CUDA oracle before export")
    shutil.copy(EXPECTED_HASHES, out / "fixtures" / "expected_output_hashes.json")
    # Also copy to kernels/fixtures for harness compatibility
    # Candidate baseline kernel for optimizer
    kernels_out = out / "kernels" / args.kernel / "backends" / args.backend
    kernels_out.mkdir(parents=True, exist_ok=True)
    kernel_src = HARNESS / "kernels" / args.kernel / "backends" / args.backend / "kernel.py"
    if kernel_src.exists():
        shutil.copy(kernel_src, kernels_out / "kernel.py")
        cand = out / "candidate"
        cand.mkdir(exist_ok=True)
        shutil.copy(kernel_src, cand / "triton_kernel.py")
    # Also include CONTRACT in kernels for reference (sanitized copy)
    shutil.copy(out / "CONTRACT.md", out / "kernels" / args.kernel / "CONTRACT.md")
    # Copy evaluator harness (minimal)
    harness_out = out / "harness"
    harness_out.mkdir(exist_ok=True)
    for f in ["backend.py", "evaluate.py", "fixtures.py", "result_schema.py", "locking.py"]:
        src = HARNESS / "harness" / f
        if src.exists():
            shutil.copy(src, harness_out / f)
    # Copy backend stub for requested backend — only essential files (avoid leaking internal inspection scripts)
    backend_src = HARNESS / "harness" / "backends" / args.backend
    if backend_src.exists():
        dest = out / "harness" / "backends" / args.backend
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for item in backend_src.iterdir():
            if item.name.startswith("__pycache__") or item.name == ".venv" or item.name == "inspect_codegen.py":
                continue
            if item.is_dir():
                shutil.copytree(item, dest / item.name)
            else:
                shutil.copy(item, dest / item.name)
    else:
        (out / "harness" / "backends" / args.backend).mkdir(parents=True, exist_ok=True)

    # Hardware brief
    (out / "HARDWARE.md").write_text(
        "# Hardware Brief — TU117 GTX 1650\n\n"
        "- Arch: Turing TU117, sm_75, NO Tensor Cores, DP4A capable (IDP.4A.S8.S8)\n"
        "- VRAM: ~3935 MiB\n"
        "- Feature level: 12_1, SM 6.6, wave32\n"
        "- Toolchain: CUDA 13.2 nvcc sm_75, DXC cs_6_6 -O3\n"
        "- Use %LOCALAPPDATA%\\TU117Bench\\gpu.lock for serialized GPU runs, warmup 200 iter 500 3s cooldown\n"
    )
    # Backend env info
    (out / "ENVIRONMENT.md").write_text(
        f"# Challenge Env — {args.backend}\n\n"
        f"- Kernel: {args.kernel}\n"
        f"- Backend: {args.backend}\n"
        f"- Contract: CONTRACT.md + contract.json\n"
        f"- Fixtures: fixtures/manifest.json (20 cases) + fixtures/expected_output_hashes.json (SHA-256 oracle)\n"
        f"- Evaluator: harness/evaluate.py --kernel {args.kernel} --backend {args.backend}\n"
        f"- Runtime: set TRITON_PYTHON to a python with triton 3.2+ (e.g. project uv env) or use active env on PATH\n"
        f"- Sanitization: hidden metadata excluded, contract generic, no sibling path leakage\n"
    )
    # Sanity: ensure hidden gold not copied
    assert not (out / HIDDEN.name).exists()
    # Comprehensive sanitization audit: forbid hint tokens and sibling paths in entire exported tree
    for p in out.rglob("*"):
        if p.is_file():
            # Skip binary weights
            if p.suffix in (".bin",):
                continue
            if p.suffix not in (".md", ".json", ".py", ".txt"):
                continue
            txt = p.read_text(errors="ignore")
            # Hint tokens
            hit = contains_forbidden(txt, FORBIDDEN_HINT_TOKENS)
            if hit:
                raise SystemExit(f"sanitization leak: {p} contains forbidden hint '{hit}'")
            # Forbid sibling path leakage (except ENVIRONMENT may mention generic TRITON_PYTHON)
            # We check for absolute path and sibling repo names
            for ptok in FORBIDDEN_PATH_TOKENS:
                if ptok.lower() in txt.lower():
                    raise SystemExit(f"sanitization leak: {p} contains forbidden path '{ptok}'")
            # Extra regex for \bgold\b but only when near hidden/optimization context? We already forbid hidden_gold,
            # but also forbid bare "gold" when it appears with optimization hint context
            # For safety, forbid "\bgold\b" in any .md/.json that is not about hardware?
            # Use simple check: if word gold appears, investigate — but we forbid it if not part of "golden"?
            # To avoid false positive on "golden", we check standalone gold
            if re.search(r'\bgold\b', txt, flags=re.I):
                # Allow if it's just in hardware briefing? No hardware brief has no gold. So forbid.
                raise SystemExit(f"sanitization leak: {p} contains forbidden word 'gold' (bare)")
    # Also verify expected hashes file is valid
    eh = json.loads((out / "fixtures" / "expected_output_hashes.json").read_text())
    assert len(eh.get("cases", [])) == 20, f"expected 20 hashes, got {len(eh.get('cases', []))}"
    print(json.dumps({"out": str(out), "kernel": args.kernel, "backend": args.backend, "sanitized": True, "hidden_excluded": True, "hashes": len(eh["cases"])}, indent=2))

if __name__ == "__main__":
    main()
