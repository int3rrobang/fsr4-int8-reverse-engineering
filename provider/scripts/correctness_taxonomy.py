#!/usr/bin/env python3
"""Shared semantic/correctness taxonomy for the 4.0.2 and 4.1.1 tracks.

The vocabularies deliberately use integers for model/track identifiers because
that is the representation used by JSON and the C++ harness.  ``"none"`` is
the explicit JSON value for an unavailable oracle or absent inspiration.
"""
from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any

# These are frozensets so callers cannot accidentally extend the cross-track
# vocabulary at runtime.
MODEL_FAMILY = frozenset((402, 411))
SEMANTIC_TARGET = frozenset((402, 411))
REFERENCE_ORACLE = frozenset((402, 411, "none"))
CORRECTNESS_CLASS = frozenset(
    (
        "EXACT_402",
        "EXACT_411",
        "APPROX_402",
        "APPROX_411",
        "UNVALIDATED_402",
        "UNVALIDATED_411",
    )
)
INSPIRATION = frozenset((402, 411, "none"))

_FAMILY_TEXT = re.compile(r"(?<!\d)(?:402|4\.0\.2|411|4\.1\.1)(?!\d)", re.IGNORECASE)


def _family(value: Any) -> int | None:
    """Normalize a family value while accepting the common JSON string form."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value in MODEL_FAMILY:
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"402", "4.0.2"}:
            return 402
        if text in {"411", "4.1.1"}:
            return 411
    return None


def _target(value: Any) -> int:
    family = _family(value)
    if family is None:
        raise ValueError(f"semantic_target must be one of {sorted(SEMANTIC_TARGET)}: {value!r}")
    return family


def _oracle(value: Any) -> int | None:
    if value is None or value == "none":
        return None
    family = _family(value)
    if family is None:
        raise ValueError(
            f"reference_oracle must be one of {sorted(REFERENCE_ORACLE, key=str)}: {value!r}"
        )
    return family


def _mismatch_count(value: Any) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"mismatches must be a non-negative number or None: {value!r}")
    return value


def classify(semantic_target: Any, reference_oracle: Any, mismatches: Any) -> str:
    """Return the correctness class for one comparison.

    A comparison is exact or approximate only when the oracle belongs to the
    same semantic family as the target.  Missing, mismatched, or unknown oracle
    provenance is intentionally conservative and returns ``UNVALIDATED`` for
    the semantic target, even when the bytes happen to match.
    """
    target = _target(semantic_target)
    oracle = _oracle(reference_oracle)
    count = _mismatch_count(mismatches)

    if oracle != target:
        return f"UNVALIDATED_{target}"
    if count == 0:
        return f"EXACT_{target}"
    if count is not None and count > 0:
        return f"APPROX_{target}"
    return f"UNVALIDATED_{target}"


def _has_402_context(record: Mapping[str, Any]) -> bool:
    """Detect explicit or textual 4.0.2 context in an old record."""
    # Explicit taxonomy-like keys take precedence and avoid relying on prose.
    for key in (
        "semantic_target",
        "model_family",
        "reference_oracle",
        "target",
        "target_family",
        "model_family_id",
    ):
        if key in record and _family(record[key]) == 402:
            return True

    # Historical records generally identify pass 4 / 4.0.2 in either a pass,
    # candidate, note, source, or context field.  Read values only; never pop,
    # normalize, or otherwise mutate the caller's mapping.
    for key in ("pass", "candidate", "note", "source_path", "context", "description"):
        value = record.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value == 4:
            return True
        if isinstance(value, str):
            matches = {m.group(0).lower() for m in _FAMILY_TEXT.finditer(value)}
            if "402" in matches or "4.0.2" in matches:
                return True
    return False


def parse_legacy(record: Mapping[str, Any]) -> str:
    """Map the historical exact/class shapes into the shared taxonomy.

    Historical records did not carry a semantic target consistently, so the
    explicitly requested legacy mappings remain 4.0.2 mappings.  Unknown or
    incomplete shapes are conservative ``UNVALIDATED_402`` rather than being
    promoted to an exact claim.  The input mapping is only read and is never
    mutated.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")

    if record.get("exact") is True:
        return "EXACT_402"

    legacy_class = record.get("class")
    if legacy_class == "APPROXIMATE":
        return "APPROX_402"
    if legacy_class == "INEXACT" and _has_402_context(record):
        return "APPROX_402"
    return "UNVALIDATED_402"


def _self_test() -> None:
    assert classify(402, 402, 0) == "EXACT_402"
    assert classify(411, 411, 3) == "APPROX_411"
    assert classify(402, "none", 0) == "UNVALIDATED_402"
    assert classify(402, 411, 0) == "UNVALIDATED_402"

    exact = {"exact": True, "mismatches": 0}
    inexact = {"class": "INEXACT", "semantic_target": 402, "mismatches": 3}
    approximate = {"class": "APPROXIMATE", "mismatches": 1848384}
    for legacy, expected in (
        (exact, "EXACT_402"),
        (inexact, "APPROX_402"),
        (approximate, "APPROX_402"),
    ):
        before = copy.deepcopy(legacy)
        assert parse_legacy(legacy) == expected
        assert legacy == before

    # V3 is five bytes off against the 4.0.2 oracle.  The same bytes have no
    # AMD 4.1.1 oracle, so a zero-byte comparison there remains unvalidated.
    assert classify(402, 402, 5) == "APPROX_402"
    assert classify(411, 402, 0) == "UNVALIDATED_411"
    assert classify(411, "none", 0) == "UNVALIDATED_411"


if __name__ == "__main__":
    _self_test()
    print("correctness taxonomy self-test: PASS")
