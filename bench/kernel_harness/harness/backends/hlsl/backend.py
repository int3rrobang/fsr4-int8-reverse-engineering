"""HLSL production reference backend — wraps fsr4bench.exe generic pass4."""
from __future__ import annotations
import pathlib
import subprocess
import json
import hashlib
from typing import List, Dict, Any, Optional

from harness.backend import Backend, DetectResult, BuildResult, CorrectnessResult, BenchmarkResult
from harness.locking import gpu_lock

ROOT = pathlib.Path(__file__).resolve().parents[5]
BENCH_EXE = ROOT / "bench" / "build" / "Release" / "fsr4bench.exe"
STOCK_DXBC = ROOT / "bench" / "shaders" / "pass4_stock.dxbc"
HIDDEN_GOLD_DXBC = ROOT / "bench" / "shaders" / "candidates" / "pass4_unroll_dxc.dxbc"
HIDDEN_GOLD_STOCK_DXC = ROOT / "bench" / "shaders" / "candidates" / "pass4_stock_dxc.dxbc"

def _dxc_available() -> bool:
    # Check for dxc
    for cand in [ROOT / "dxc.exe", pathlib.Path("C:/Program Files/Microsoft DirectX Shader Compiler/dxc.exe")]:
        if cand.exists():
            return True
    # also PATH
    import shutil
    return shutil.which("dxc") is not None


class HlslBackend(Backend):
    name = "hlsl"
    def __init__(self, kernel: str = "fasternet32"):
        self.kernel = kernel
        self.exe = BENCH_EXE

    def detect(self) -> DetectResult:
        if not self.exe.exists():
            # Try Debug fallback
            alt = ROOT / "bench" / "build" / "Debug" / "fsr4bench.exe"
            if alt.exists():
                self.exe = alt
            else:
                return DetectResult(available=False, reason=f"fsr4bench.exe not found at {self.exe}", versions={})
        # Probe exe
        try:
            out = subprocess.run([str(self.exe), "--help"], capture_output=True, text=True, timeout=5)
            # Even if --help fails, exe exists
            return DetectResult(available=True, reason="ok", versions={"fsr4bench": str(self.exe)}, target="dxil_cs_6_6")
        except Exception as e:
            return DetectResult(available=False, reason=str(e))

    def _shader_for_impl(self, implementation: str) -> pathlib.Path:
        # Kernel-aware shader mapping
        if self.kernel == "downscale64":
            # downscale64 uses pass6 stock (32->64)
            base = ROOT / "bench" / "shaders" / "pass6_stock.dxbc"
            if implementation.lower() == "stock":
                return base
            # fallback to base for other impls
            cand = ROOT / "bench" / "kernel_harness" / "kernels" / self.kernel / "backends" / "hlsl" / f"{implementation}.dxbc"
            if cand.exists():
                return cand
            return base
        # Hidden gold mapping: "stock" -> ffx_sc 47808, "stock_dxc" -> dxc 47832, "hidden_gold_unroll"/"unroll"/"gold" -> dxc 51452
        imp = implementation.lower()
        if imp in ("stock", "fasternet32_stock", ""):
            return STOCK_DXBC
        if imp in ("stock_dxc", "hidden_gold_stock"):
            return HIDDEN_GOLD_STOCK_DXC
        if imp in ("hidden_gold_unroll", "unroll", "gold", "hidden_gold"):
            return HIDDEN_GOLD_DXBC
        # fallback: try kernels/hlsl/{impl}.dxbc
        cand = ROOT / "bench" / "kernel_harness" / "kernels" / self.kernel / "backends" / "hlsl" / f"{implementation}.dxbc"
        if cand.exists():
            return cand
        return STOCK_DXBC

    def build(self, implementation: str = "stock") -> BuildResult:
        shader = self._shader_for_impl(implementation)
        self._last_impl_shader = shader
        notes = []
        shader_hash = None
        size = None
        if shader.exists():
            data = shader.read_bytes()
            shader_hash = hashlib.sha256(data).hexdigest()[:16]
            size = len(data)
            notes.append(f"{implementation} dxbc {shader.name} sha {shader_hash} size {size}")
            if "hidden_gold" in implementation or shader == HIDDEN_GOLD_DXBC:
                notes.append("hidden_gold: internal only, not for challenge export")
        else:
            if STOCK_DXBC.exists():
                data = STOCK_DXBC.read_bytes()
                shader_hash = hashlib.sha256(data).hexdigest()[:16]
                size = len(data)
                notes.append(f"fallback stock dxbc {STOCK_DXBC.name} sha {shader_hash} size {size}")
            else:
                notes.append("stock dxbc not found — will rely on bench generic shader generation / embedded")
        return BuildResult(build_ok=True, binary_changed=None, registers=None, codegen={"target": "dxil_cs_6_6", "shader_hash": shader_hash, "binary_size": size}, notes=notes, shader_hash=shader_hash, binary_size=size)

    def _run_correctness_via_bench(self, cases: Optional[List[Dict[str, Any]]] = None) -> CorrectnessResult:
        """Compare the selected implementation against the production oracle — kernel-aware."""
        shader = getattr(self, "_last_impl_shader", self._shader_for_impl("stock"))
        # Kernel-aware oracle
        if self.kernel == "downscale64":
            stock = ROOT / "bench" / "shaders" / "pass6_stock.dxbc"
            shader = self._shader_for_impl("stock") if not hasattr(self, "_last_impl_shader") else shader
            if not self.exe.exists() or not stock.exists() or not shader.exists():
                return CorrectnessResult(correct=False, mismatches=-1, cases_passed=0, cases_total=1, notes=["bench exe or pass6 stock missing"])
            args = [str(self.exe), "micro", "pass6", "--shader", str(shader), "--reference", str(stock), "--warmup", "1", "--iterations", "1"]
            try:
                with gpu_lock(timeout=60):
                    proc = subprocess.run(args, capture_output=True, text=True, timeout=60, cwd=str(ROOT))
            except TimeoutError as exc:
                return CorrectnessResult(correct=False, mismatches=-1, cases_passed=0, cases_total=1, notes=[f"gpu lock timeout: {exc}"])
            except Exception as exc:
                return CorrectnessResult(correct=False, mismatches=-1, cases_passed=0, cases_total=1, notes=[f"correctness exception: {exc}"])
            output = (proc.stdout or "") + (proc.stderr or "")
            fields = {}
            for line in output.splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    if key in ("correct", "mismatches", "output_sha256"):
                        fields[key] = value.strip()
            if proc.returncode != 0 or "correct" not in fields or "mismatches" not in fields:
                return CorrectnessResult(correct=False, mismatches=-1, cases_passed=0, cases_total=1, notes=[f"reference invocation failed rc={proc.returncode}", output[-500:]])
            mismatches = int(fields["mismatches"])
            correct = fields["correct"].lower() == "true" and mismatches == 0
            notes = [f"candidate={shader}", f"reference={stock}", f"output_sha256={fields.get('output_sha256','unknown')}"]
            return CorrectnessResult(correct=correct, mismatches=mismatches, cases_passed=1 if correct else 0, cases_total=1, notes=notes)
        shader = getattr(self, "_last_impl_shader", STOCK_DXBC)
        if not self.exe.exists() or not STOCK_DXBC.exists() or not shader.exists():
            return CorrectnessResult(
                correct=False,
                mismatches=-1,
                cases_passed=0,
                cases_total=1,
                notes=["bench executable, stock oracle, or selected shader is missing"],
            )

        args = [
            str(self.exe),
            "micro",
            "pass4",
            "--shader",
            str(shader),
            "--reference",
            str(STOCK_DXBC),
            "--warmup",
            "1",
            "--iterations",
            "1",
        ]
        try:
            with gpu_lock(timeout=60):
                proc = subprocess.run(args, capture_output=True, text=True, timeout=60, cwd=str(ROOT))
        except TimeoutError as exc:
            return CorrectnessResult(
                correct=False,
                mismatches=-1,
                cases_passed=0,
                cases_total=1,
                notes=[f"gpu lock timeout: {exc}"],
            )
        except Exception as exc:
            return CorrectnessResult(
                correct=False,
                mismatches=-1,
                cases_passed=0,
                cases_total=1,
                notes=[f"correctness exception: {exc}"],
            )

        output = (proc.stdout or "") + (proc.stderr or "")
        fields = {}
        for line in output.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                if key in ("correct", "mismatches", "output_sha256"):
                    fields[key] = value.strip()

        if proc.returncode != 0 or "correct" not in fields or "mismatches" not in fields:
            return CorrectnessResult(
                correct=False,
                mismatches=-1,
                cases_passed=0,
                cases_total=1,
                notes=[f"reference invocation failed rc={proc.returncode}", output[-500:]],
            )

        mismatches = int(fields["mismatches"])
        correct = fields["correct"].lower() == "true" and mismatches == 0
        notes = [
            f"candidate={shader}",
            f"reference={STOCK_DXBC}",
            f"output_sha256={fields.get('output_sha256', 'unknown')}",
        ]
        return CorrectnessResult(
            correct=correct,
            mismatches=mismatches,
            cases_passed=1 if correct else 0,
            cases_total=1,
            notes=notes,
        )

    def check_correctness(self, cases: Optional[List[Dict[str, Any]]] = None) -> CorrectnessResult:
        return self._run_correctness_via_bench(cases)

    def benchmark(self, cases: Optional[List[Dict[str, Any]]] = None, warmup: int = 200, iterations: int = 500) -> BenchmarkResult:
        """Benchmark stock via bench exe generic timing — kernel-aware."""
        if self.kernel == "downscale64":
            shader = getattr(self, "_last_impl_shader", self._shader_for_impl("stock"))
            if not shader.exists():
                shader = ROOT / "bench" / "shaders" / "pass6_stock.dxbc"
            if not shader.exists():
                return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)
            try:
                with gpu_lock(timeout=60):
                    args = [str(self.exe), "micro", "pass6", "--shader", str(shader), "--warmup", str(warmup), "--iterations", str(iterations)]
                    p = subprocess.run(args, capture_output=True, text=True, timeout=60, cwd=str(ROOT))
                    txt = (p.stdout or "") + (p.stderr or "")
                    import re, json as _js
                    m = re.search(r'"median_us"\s*:\s*([0-9.]+)', txt)
                    if m:
                        return BenchmarkResult(gpu_us=float(m.group(1)), iterations=iterations, warmup=warmup)
                    for line in txt.splitlines():
                        if "median_us" in line and "=" in line:
                            try:
                                v = float(line.split("=")[1].split()[0])
                                return BenchmarkResult(gpu_us=v, iterations=iterations, warmup=warmup)
                            except: pass
                    return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)
            except TimeoutError:
                return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)
            except Exception:
                return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)
        # Use impl-aware shader if backend was built with non-stock impl; default to stock
        shader = getattr(self, "_last_impl_shader", STOCK_DXBC)
        if not shader.exists():
            shader = STOCK_DXBC
        if not shader.exists():
            return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)
        try:
            with gpu_lock(timeout=60):
                json_out = ROOT / "bench" / "kernel_harness" / "results" / "_tmp_hlsl_bench.json"
                json_out.parent.mkdir(parents=True, exist_ok=True)
                args = [str(self.exe), "micro", "pass4", "--shader", str(shader), "--warmup", str(warmup), "--iterations", str(iterations)]
                # Try json flag variants
                for extra in [[], ["--json", str(json_out)], ["--json-out", str(json_out)]]:
                    try:
                        p = subprocess.run(args + extra, capture_output=True, text=True, timeout=60, cwd=str(ROOT))
                        if p.returncode == 0:
                            # Try parse json
                            if json_out.exists():
                                try:
                                    j = json.loads(json_out.read_text())
                                    us = j.get("median") or j.get("gpu_us") or j.get("median_us")
                                    if us:
                                        return BenchmarkResult(gpu_us=float(us), iterations=iterations, warmup=warmup)
                                except:  # noqa
                                    pass
                            # Parse stdout for median
                            txt = p.stdout + p.stderr
                            import re
                            m = re.search(r"median\s*[:=]\s*([0-9.]+)", txt, re.I)
                            if m:
                                return BenchmarkResult(gpu_us=float(m.group(1)), iterations=iterations, warmup=warmup)
                            # Generic number
                            nums = re.findall(r"([0-9]+\.[0-9]+)\s*us", txt)
                            if nums:
                                return BenchmarkResult(gpu_us=float(nums[0]), iterations=iterations, warmup=warmup)
                            return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)
                    except Exception:
                        continue
                return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)
        except TimeoutError:
            return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)
        except Exception:
            return BenchmarkResult(gpu_us=None, iterations=iterations, warmup=warmup)

    def inspect_codegen(self) -> Dict[str, Any]:
        notes = []
        info = {"target": "dxil_cs_6_6", "numthreads": [64, 1, 1], "dispatch": [8, 270, 1]}
        if STOCK_DXBC.exists():
            data = STOCK_DXBC.read_bytes()
            info["binary_size"] = len(data)
            info["sha256"] = hashlib.sha256(data).hexdigest()
            # Try DXIL disasm via dxc if available
            try:
                import shutil, subprocess
                dxc = shutil.which("dxc")
                if dxc:
                    # dxc -dumpbin
                    p = subprocess.run([dxc, "-dumpbin", str(STOCK_DXBC)], capture_output=True, text=True, timeout=10)
                    info["dxil_dump_len"] = len(p.stdout)
            except:  # noqa
                pass
        return info
