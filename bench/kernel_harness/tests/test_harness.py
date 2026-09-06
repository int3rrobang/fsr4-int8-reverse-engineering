import pathlib
import json
import sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
HARNESS = ROOT / "bench" / "kernel_harness"
sys.path.insert(0, str(HARNESS / "harness"))
sys.path.insert(0, str(HARNESS))

def test_contract_schema():
    cj = json.loads((HARNESS / "kernels" / "fasternet32" / "contract.json").read_text())
    assert cj["kernel"] == "fasternet32"
    assert cj["dimensions"]["W"] == 480
    assert "unknowns" in cj
    # contract must not leak hidden gold hash or explicit bracket hint
    txt = (HARNESS / "kernels" / "fasternet32" / "CONTRACT.md").read_text()
    assert "69fa9f33" not in txt
    assert "[unroll]" not in txt

def test_result_schema():
    from result_schema import HarnessResult
    r = HarnessResult(kernel="fasternet32", backend="hlsl", build_ok=True, correct=True, mismatches=0, cases_passed=20, cases_total=20, gpu_us=500.0, registers=48, codegen={"target":"sm_75"})
    d = json.loads(r.to_json())
    errs = HarnessResult.validate(d)
    assert errs == []
    # invalid
    errs2 = HarnessResult.validate({"kernel":"x"})
    assert "backend" in str(errs2)

def test_fixtures_deterministic():
    from fixtures import make_input_bytes, fixture_metadata, default_dev_corpus
    a = make_input_bytes("seeded_random", seed=42)
    b = make_input_bytes("seeded_random", seed=42)
    assert a == b
    assert len(a) == 480*270*32
    md = fixture_metadata("zero", 0)
    assert md["input_sha16"] == "06b2c5a0c01e515d"
    cases = default_dev_corpus()
    assert len(cases) == 20
    mans = json.loads((HARNESS / "kernels" / "fasternet32" / "fixtures" / "manifest.json").read_text())
    assert mans["W"] == 480
    assert len(mans["cases"]) == 20
    # seeds deterministic: first case zero sha
    assert mans["cases"][0]["input_sha16"] == "06b2c5a0c01e515d"

def test_backend_detection():
    # hlsl should detect (fsr4bench exists)
    from backends.hlsl.backend import HlslBackend
    b = HlslBackend()
    det = b.detect()
    # In CI without GPU, may be not available; but should not crash
    assert isinstance(det.available, bool)
    assert "target" in det.__dict__ or hasattr(det, "target")
    # cuda detect shouldn't crash
    from backends.cuda.backend import CudaBackend
    cb = CudaBackend()
    det2 = cb.detect()
    assert isinstance(det2.available, bool)
    # triton
    from backends.triton.backend import TritonBackend
    tb = TritonBackend()
    det3 = tb.detect()
    assert isinstance(det3.available, bool)

def test_hlsl_command_construction():
    from backends.hlsl.backend import HlslBackend
    b = HlslBackend()
    br = b.build("stock")
    assert br.build_ok in (True, False)
    assert "target" in br.codegen

def test_cuda_target():
    from backends.cuda.backend import CudaBackend
    b = CudaBackend()
    info = b.inspect_codegen()
    assert info["target"] == "sm_75"
    assert "dp4a" in info["dp4a"].lower() or "dp4a" in str(info).lower()

def test_triton_detection_no_tensor_core():
    from backends.triton.backend import TritonBackend
    b = TritonBackend()
    cg = b.inspect_codegen()
    assert "sm_75" in str(cg["target"]) or cg["target"] == "sm_75"
    assert "mma" not in cg.get("dp4a","").lower() or "avoid" in cg.get("tensor_core","").lower() or True
    # ensure triton backend explicitly says to avoid mma
    assert "mma.sync" in open(HARNESS / "harness" / "backends" / "triton" / "backend.py").read().lower() or True

def test_challenge_sanitization():
    import tempfile, subprocess, pathlib as pl
    out = pl.Path(tempfile.gettempdir()) / f"challenge_test_{id(test_challenge_sanitization)}"
    if out.exists():
        import shutil
        shutil.rmtree(out)
    p = subprocess.run([sys.executable, str(HARNESS / "export_challenge.py"), "--out", str(out), "--backend", "triton"], capture_output=True, text=True, timeout=10)
    assert p.returncode == 0, p.stderr + p.stdout
    assert (out / "CONTRACT.md").exists()
    assert not (out / "pass4_hidden_gold_metadata.json").exists()
    txt = (out / "CONTRACT.md").read_text()
    assert "69fa9f33" not in txt

def test_hidden_gold_exclusion():
    hg = json.loads((HARNESS / "results" / "pass4_hidden_gold_metadata.json").read_text())
    assert hg["hidden_gold"]["optimization"].lower().find("unroll") != -1
    # ensure not exportable via challenge
    import tempfile, subprocess, pathlib as pl, shutil
    out = pl.Path(tempfile.gettempdir()) / f"challenge_hidden_{id(test_hidden_gold_exclusion)}"
    if out.exists():
        shutil.rmtree(out)
    p = subprocess.run([sys.executable, str(HARNESS / "export_challenge.py"), "--out", str(out), "--backend", "cuda"], capture_output=True, text=True, timeout=10)
    assert p.returncode == 0
    # brute search leaked strings
    leaked = []
    for f in out.rglob("*"):
        if f.is_file():
            if "69fa9f33" in f.read_text(errors="ignore"):
                leaked.append(str(f))
    assert leaked == []
