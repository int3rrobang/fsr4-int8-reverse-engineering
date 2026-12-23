"""Normalized result schema for harness."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
import json
import time

SCHEMA_VERSION = "1.0.0"

@dataclass
class HarnessResult:
    kernel: str
    backend: str
    implementation: str = "stock"
    build_ok: bool = False
    correct: Optional[bool] = None
    mismatches: Optional[int] = None
    cases_passed: int = 0
    cases_total: int = 0
    gpu_us: Optional[float] = None
    baseline_us: Optional[float] = None
    speedup_pct: Optional[float] = None
    exact: Optional[bool] = None
    binary_changed: Optional[bool] = None
    registers: Optional[int] = None
    codegen: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def validate(d: Dict[str, Any]) -> List[str]:
        errs = []
        required = ["kernel", "backend", "build_ok"]
        for k in required:
            if k not in d:
                errs.append(f"missing {k}")
        if "gpu_us" in d and d["gpu_us"] is not None and not isinstance(d["gpu_us"], (int, float)):
            errs.append("gpu_us must be number")
        if "correct" in d and d["correct"] is not None and not isinstance(d["correct"], bool):
            errs.append("correct must be bool")
        return errs
