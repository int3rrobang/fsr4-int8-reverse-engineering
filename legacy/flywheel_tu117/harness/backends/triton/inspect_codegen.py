#!/usr/bin/env python3
"""Dump Triton PTX/cubin/SASS for fasternet32 exact baseline — TU117 sm_75 DP4A."""
import pathlib, json, sys, hashlib, re, subprocess, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "bench" / "kernel_harness"))
from harness.locking import gpu_lock

KERNEL = ROOT / "bench" / "kernel_harness" / "kernels" / "fasternet32" / "backends" / "triton" / "kernel.py"
WEIGHTS = ROOT / "bench" / "kernel_harness" / "kernels" / "fasternet32" / "fixtures" / "weights"
SCALES = json.loads((WEIGHTS / "scales.json").read_text())

# We will launch via triton venv python to get compilation artifacts
# Use Triton's cache location: look at TRITON_CACHE_DIR env or default
import os
cache_dir = pathlib.Path(os.environ.get("TRITON_CACHE_DIR", pathlib.Path.home() / ".triton" / "cache"))
print(f"TRITON_CACHE_DIR={cache_dir} exists={cache_dir.exists()}")
if cache_dir.exists():
    print(f"cache entries {len(list(cache_dir.rglob('*')))}")

# Directly compile by importing and launching once, then search for newly created cache files
with gpu_lock(timeout=600):
    import importlib.util
    import numpy as np, ctypes
    spec = importlib.util.spec_from_file_location("tk", KERNEL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kern = mod.fasternet32_triton_kernel
    # Check cache before
    before = set(cache_dir.rglob("*")) if cache_dir.exists() else set()
    # Minimal launch to trigger compilation: BLOCK=1, grid 1 (no need for full N)
    W,H=480,270; N=W*H; BLOCK=1
    w0=np.frombuffer((WEIGHTS/"w0.bin").read_bytes(),dtype=np.int32)
    b0=np.frombuffer((WEIGHTS/"b0.bin").read_bytes(),dtype=np.float16)
    w1=np.frombuffer((WEIGHTS/"w1.bin").read_bytes(),dtype=np.int32)
    b1=np.frombuffer((WEIGHTS/"b1.bin").read_bytes(),dtype=np.float16)
    w2=np.frombuffer((WEIGHTS/"w2.bin").read_bytes(),dtype=np.int32)
    b2=np.frombuffer((WEIGHTS/"b2.bin").read_bytes(),dtype=np.float16)
    inp=np.zeros(N*8,dtype=np.int32)
    out=np.zeros(N*8,dtype=np.int32)
    nvcuda=ctypes.WinDLL("nvcuda.dll"); nvcuda.cuInit(0)
    ctx=ctypes.c_void_p(); nvcuda.cuCtxGetCurrent(ctypes.byref(ctx))
    if not ctx.value:
        dev=ctypes.c_int(); nvcuda.cuDeviceGet(ctypes.byref(dev),0)
        nvcuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value); nvcuda.cuCtxSetCurrent(ctx)
    nvcuda.cuMemAlloc_v2.argtypes=[ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]; nvcuda.cuMemAlloc_v2.restype=ctypes.c_int
    nvcuda.cuMemcpyHtoD_v2.argtypes=[ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]; nvcuda.cuMemcpyHtoD_v2.restype=ctypes.c_int
    nvcuda.cuMemcpyDtoH_v2.argtypes=[ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]; nvcuda.cuMemcpyDtoH_v2.restype=ctypes.c_int
    nvcuda.cuMemFree_v2.argtypes=[ctypes.c_uint64]; nvcuda.cuMemFree_v2.restype=ctypes.c_int
    nvcuda.cuCtxSynchronize.argtypes=[]; nvcuda.cuCtxSynchronize.restype=ctypes.c_int
    def alloc(arr):
        d=ctypes.c_uint64(); assert nvcuda.cuMemAlloc_v2(ctypes.byref(d), arr.nbytes)==0
        buf=(ctypes.c_ubyte*arr.nbytes).from_buffer_copy(arr.tobytes())
        assert nvcuda.cuMemcpyHtoD_v2(d.value, ctypes.cast(buf, ctypes.c_void_p), arr.nbytes)==0
        return d
    class DevPtr:
        def __init__(self,d,dt): self._ptr=d.value; self.dtype=np.dtype(dt)
        def data_ptr(self): return self._ptr
    d_in=alloc(inp); d_w0=alloc(w0); d_b0=alloc(b0); d_w1=alloc(w1); d_b1=alloc(b1); d_w2=alloc(w2); d_b2=alloc(b2); d_out=alloc(out)
    in_ptr=DevPtr(d_in,np.int32); w0_ptr=DevPtr(d_w0,np.int32); b0_ptr=DevPtr(d_b0,np.float16); w1_ptr=DevPtr(d_w1,np.int32); b1_ptr=DevPtr(d_b1,np.float16); w2_ptr=DevPtr(d_w2,np.int32); b2_ptr=DevPtr(d_b2,np.float16); out_ptr=DevPtr(d_out,np.int32)
    grid=((N+BLOCK-1)//BLOCK,)
    print(f"launching triton grid {grid} BLOCK {BLOCK} ... (first compile ~60s)")
    kern[grid](in_ptr,w0_ptr,b0_ptr,w1_ptr,b1_ptr,w2_ptr,b2_ptr,out_ptr, SCALES["quantScale0"],SCALES["quantScale1"],SCALES["actScale"],SCALES["outScale0"],SCALES["outScale1"], SCALES["w0Scale"],SCALES["w1Scale"],SCALES["w2Scale"], BLOCK=BLOCK)
    nvcuda.cuCtxSynchronize()
    print("launch done")
    for d in [d_in,d_w0,d_b0,d_w1,d_b1,d_w2,d_b2,d_out]: nvcuda.cuMemFree_v2(d)
    # Find new cache files
    after = set(cache_dir.rglob("*")) if cache_dir.exists() else set()
    new = after - before
    print(f"new cache files {len(new)}")
    for p in sorted(new)[:20]:
        print(f"  {p} {p.stat().st_size if p.is_file() else 'dir'}")
    # Also check alternative cache: ~/AppData/Local/Temp/triton etc.
    for alt in [pathlib.Path("~/AppData/Local/Temp/triton"), pathlib.Path(tempfile.gettempdir())/"triton"]:
        if alt.exists():
            print(f"alt cache {alt} {len(list(alt.rglob('*')))}")
            for p in list(alt.rglob("*.cubin"))[:5]:
                print(f"    cubin {p} {p.stat().st_size}")
            for p in list(alt.rglob("*.ptx"))[:5]:
                print(f"    ptx {p} {p.stat().st_size}")

# Try to locate triton's compiled kernel via triton's own caching API: look at kernel cache
# Also dump via `kern.cache` if available
try:
    print(f"kern cache dir {mod.fasternet32_triton_kernel.cache_manager.cache_dir if hasattr(mod.fasternet32_triton_kernel,'cache_manager') else 'no cache_manager'}")
except Exception as e:
    print(f"cache_manager err {e}")
