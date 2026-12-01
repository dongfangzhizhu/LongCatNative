"""Is a large cudaMalloc's first touch slow on this WDDM card?

The DiT's first forward of every segment runs ~2x slower per layer than the
steady state, and the int8->bf16 weight dequant runs 6.5x slower (200 ms vs
31 ms for 606 MB, i.e. 3 GB/s vs 19.5 GB/s).  Both recover by forward 3 and
both come back for the next segment, which points at WDDM committing video
memory on first touch rather than at the kernels.

    python tools/dev_firsttouch_probe.py [--gb 20] [--reps 3]
"""
from __future__ import annotations

import argparse
import ctypes
import time

cu = ctypes.WinDLL("nvcuda", use_last_error=True)
cu.cuInit.argtypes = [ctypes.c_uint]
cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint,
                              ctypes.c_int]
cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_ulonglong),
                             ctypes.c_size_t]
cu.cuMemFree_v2.argtypes = [ctypes.c_ulonglong]
cu.cuMemsetD32Async.argtypes = [ctypes.c_ulonglong, ctypes.c_uint,
                                ctypes.c_size_t, ctypes.c_void_p]
cu.cuCtxSynchronize.argtypes = []
cu.cuMemGetInfo_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t),
                               ctypes.POINTER(ctypes.c_size_t)]


def check(rc: int, what: str) -> None:
    if rc:
        raise RuntimeError(f"{what} -> CUDA error {rc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=20.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--free-between", action="store_true",
                    help="free and re-allocate before the last pass, which is "
                         "what the decoder does to the DiT pool per segment")
    args = ap.parse_args()

    check(cu.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    check(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    check(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")

    free_b = ctypes.c_size_t()
    total_b = ctypes.c_size_t()
    cu.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b))
    print(f"free {free_b.value / 2**30:.1f} / {total_b.value / 2**30:.1f} GB")

    nbytes = int(args.gb * 2**30)
    words = nbytes // 4
    ptr = ctypes.c_ulonglong()

    def touch(tag: str) -> None:
        for r in range(args.reps):
            t0 = time.perf_counter()
            check(cu.cuMemsetD32Async(ptr.value, 0x3f800000, words, None),
                  "memset")
            check(cu.cuCtxSynchronize(), "sync")
            dt = time.perf_counter() - t0
            print(f"  {tag:18s} pass {r}  {dt * 1e3:8.1f} ms  "
                  f"{nbytes / dt / 2**30:6.1f} GB/s")

    check(cu.cuMemAlloc_v2(ctypes.byref(ptr), nbytes), "cuMemAlloc")
    touch(f"fresh {args.gb:.0f}GB")

    if args.free_between:
        check(cu.cuMemFree_v2(ptr.value), "cuMemFree")
        check(cu.cuMemAlloc_v2(ctypes.byref(ptr), nbytes), "cuMemAlloc 2")
        touch("realloc")

    check(cu.cuMemFree_v2(ptr.value), "cuMemFree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
