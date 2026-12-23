"""Fixture generation — deterministic seeds, oracle via existing bench harness. Kernel-aware dimensions."""
from __future__ import annotations
import pathlib
import hashlib
import json
import random
import struct
from typing import List, Dict, Any, Optional

# Legacy Pass4 dimensions (fasternet32)
W, H, C = 480, 270, 32
ELEMENTS = W*H*C  # 4147200

# Kernel-aware dimensions (input dims for fixture generation)
KERNEL_DIMS = {
    "fasternet32": (480, 270, 32),
    "fasternet64": (240, 135, 64),
    "downscale64": (480, 270, 32),  # input 480*270*32 -> output 240*135*64 (stride2)
}

def _dims_for(kernel: Optional[str] = None, W_in: Optional[int] = None, H_in: Optional[int] = None, C_in: Optional[int] = None):
    if W_in is not None and H_in is not None and C_in is not None:
        return W_in, H_in, C_in
    if kernel and kernel in KERNEL_DIMS:
        return KERNEL_DIMS[kernel]
    return W, H, C

def _elements_for(kernel: Optional[str] = None, W_in: Optional[int] = None, H_in: Optional[int] = None, C_in: Optional[int] = None):
    w,h,c = _dims_for(kernel, W_in, H_in, C_in)
    return w*h*c

# Deterministic families
FAMILIES = ["zero", "ones", "sequential", "seeded_random", "edge_saturation", "checker"]

def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]

def make_input_bytes(family: str, seed: int = 0, magnitude: int = 127, kernel: Optional[str] = None, W_in: Optional[int] = None, H_in: Optional[int] = None, C_in: Optional[int] = None) -> bytes:
	"""Produce ELEMENTS int8 bytes deterministically — xorshift for seeded_random. Kernel-aware (overrides W/H/C)."""
	w, h, c = _dims_for(kernel, W_in, H_in, C_in)
	n = w*h*c
	if family == "zero":
		return bytes([0])*n
	if family == "ones":
		return bytes([1 & 0xFF])*n  # note int8 1
	if family == "sequential":
		# 0,1,2,... wrapping int8 range -128..127
		return bytes([(i % 256) for i in range(n)])
	if family == "seeded_random":
		# xorshift64* deterministic
		state = (0x9E3779B97F4A7C15 ^ seed ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
		out = bytearray(n)
		for i in range(n):
			state ^= (state >> 12) & 0xFFFFFFFFFFFFFFFF
			state ^= (state << 25) & 0xFFFFFFFFFFFFFFFF
			state ^= (state >> 27) & 0xFFFFFFFFFFFFFFFF
			state &= 0xFFFFFFFFFFFFFFFF
			r = (state * 2685821657736338717) & 0xFFFFFFFFFFFFFFFF
			out[i] = r & 0xFF
		return bytes(out)
	if family == "edge_saturation":
		# xorshift base then remap via CUDA's choices[ r %7 ] to exercise clamp
		state = (0x9E3779B97F4A7C15 ^ seed ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
		out = bytearray(n)
		choices = [127, 126, 128, 129, 255, 0, 1]  # as bytes: 128=-128,129=-127,255=-1
		for i in range(n):
			state ^= (state >> 12) & 0xFFFFFFFFFFFFFFFF
			state ^= (state << 25) & 0xFFFFFFFFFFFFFFFF
			state ^= (state >> 27) & 0xFFFFFFFFFFFFFFFF
			state &= 0xFFFFFFFFFFFFFFFF
			r = (state * 2685821657736338717) & 0xFFFFFFFFFFFFFFFF
			v = r & 0xFF
			out[i] = choices[v % 7]
		return bytes(out)
	if family == "checker":
		out = bytearray(n)
		for y in range(h):
			for x in range(w):
				for c2 in range(c):
					idx = (y*w + x)*c + c2
					# checker by position
					v = 64 if ((x//8 + y//8 + c2) % 2 == 0) else -64
					out[idx] = v & 0xFF
		return bytes(out)
	raise ValueError(family)

def fixture_metadata(family: str, seed: int = 0, kernel: Optional[str] = None, W_in: Optional[int] = None, H_in: Optional[int] = None, C_in: Optional[int] = None) -> Dict[str, Any]:
	w, h, c = _dims_for(kernel, W_in, H_in, C_in)
	n = w*h*c
	inp = make_input_bytes(family, seed, kernel=kernel, W_in=W_in, H_in=H_in, C_in=C_in)
	hsha = _hash_bytes(inp)
	return {
		"family": family,
		"seed": seed,
		"input_sha16": hsha,
		"elements": n,
		"bytes": n,
		"W": w, "H": h, "C": c,
	}

def default_dev_corpus(kernel: Optional[str] = None) -> List[Dict[str, Any]]:
	"""DEV corpus — 20 cases covering families. Kernel-aware (overrides dims via fixture_metadata elsewhere)."""
	cases = []
	# zero/simple
	cases.append({"family": "zero", "seed": 0})
	cases.append({"family": "ones", "seed": 0})
	cases.append({"family": "sequential", "seed": 0})
	# seeded random multiple seeds
	for s in [0, 1, 42, 123, 999, 2026]:
		cases.append({"family": "seeded_random", "seed": s})
	# edge
	for s in [0, 1]:
		cases.append({"family": "edge_saturation", "seed": s})
	# structured
	cases.append({"family": "checker", "seed": 0})
	# additional random seeds to reach 20
	for s in [7, 17, 73, 144, 256, 512, 1024]:
		cases.append({"family": "seeded_random", "seed": s})
	# ensure 20
	# fill if needed
	while len(cases) < 20:
		cases.append({"family": "seeded_random", "seed": len(cases)*13})
	# annotate with kernel dims for manifest consumers
	if kernel:
		w,h,c = _dims_for(kernel)
		for cas in cases:
			cas["W"]=w; cas["H"]=h; cas["C"]=c
	return cases[:20]

def expected_output_via_hlsl(fixture: Dict[str, Any], weights_path: Optional[str] = None) -> Optional[bytes]:
    """
    Adapter around existing trusted oracle: bench/build/Release/fsr4bench.exe.
    For now returns None (oracle invoked by HLSL backend directly).
    This placeholder keeps API stable; HLSL backend will call the bench binary.
    """
    return None

def save_fixture_manifest(path: pathlib.Path, cases: List[Dict[str, Any]], kernel: Optional[str] = None):
	path.parent.mkdir(parents=True, exist_ok=True)
	enriched = []
	for c in cases:
		md = fixture_metadata(c["family"], c.get("seed", 0), kernel=kernel or c.get("kernel"))
		enriched.append({**c, **md})
	# Determine manifest dims from kernel or first case
	w,h,c = W,H,C
	if kernel and kernel in KERNEL_DIMS:
		w,h,c = KERNEL_DIMS[kernel]
	elif enriched and "W" in enriched[0]:
		w,h,c = enriched[0]["W"], enriched[0]["H"], enriched[0]["C"]
	with open(path, "w") as f:
		json.dump({"version": "1.0.0", "W": w, "H": h, "C": c, "kernel": kernel, "cases": enriched}, f, indent=2)
	return enriched
