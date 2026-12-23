"""Common Backend API for kernel harness."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import pathlib


@dataclass
class DetectResult:
    available: bool
    reason: str = ""
    versions: Dict[str, str] = field(default_factory=dict)
    target: Optional[str] = None  # e.g. sm_75


@dataclass
class BuildResult:
    build_ok: bool
    binary_changed: Optional[bool] = None
    registers: Optional[int] = None
    codegen: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    shader_hash: Optional[str] = None
    binary_size: Optional[int] = None


@dataclass
class CorrectnessResult:
    correct: bool
    mismatches: int = 0
    cases_passed: int = 0
    cases_total: int = 0
    notes: List[str] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    gpu_us: Optional[float] = None
    p05: Optional[float] = None
    p95: Optional[float] = None
    mean: Optional[float] = None
    stdev: Optional[float] = None
    iterations: int = 0
    warmup: int = 0


class Backend:
    """Base backend interface. All methods should be overridden; unsupported ops return None/unsupported notes."""

    name: str = "base"
    kernel: str = "fasternet32"

    def detect(self) -> DetectResult:
        raise NotImplementedError

    def build(self, implementation: str = "stock") -> BuildResult:
        raise NotImplementedError

    def run_fixture(self, fixture: Dict[str, Any]) -> bytes:
        raise NotImplementedError

    def check_correctness(self, cases: Optional[List[Dict[str, Any]]] = None) -> CorrectnessResult:
        raise NotImplementedError

    def benchmark(self, cases: Optional[List[Dict[str, Any]]] = None, warmup: int = 200, iterations: int = 500) -> BenchmarkResult:
        raise NotImplementedError

    def inspect_codegen(self) -> Dict[str, Any]:
        return {"target": None, "notes": ["unsupported"]}
