"""Measure what the VAE's host-side gather actually costs.

The decoder moves its inter-stage activations through a pageable malloc'd
buffer: 585 MB per chunk for up2, 14.7 GB per stage.  LCAT_VAE_IO_PROF reports
the CPU half of that copy at 2-6 GB/s, i.e. 5x slower than a plain memcpy,
and the rate *degrades* across the stage.  This probe isolates the cause by
replaying the same copy pattern into fresh and into already-touched memory.

    python tools/host_memcpy_probe.py [--gb 14.7] [--chunk-mb 585]
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import time

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.VirtualAlloc.restype = ctypes.c_void_p
kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                  wt.DWORD, wt.DWORD]
kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD]
kernel32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
kernel32.RtlMoveMemory.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_size_t]

MEM_COMMIT, MEM_RESERVE, MEM_RELEASE = 0x1000, 0x2000, 0x8000
PAGE_READWRITE = 0x04


class MEMSTATUS(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem() -> tuple[float, float]:
    m = MEMSTATUS()
    m.dwLength = ctypes.sizeof(m)
    kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30, m.ullAvailPageFile / 2**30


def alloc(nbytes: int) -> ctypes.c_void_p:
    p = kernel32.VirtualAlloc(None, nbytes, MEM_COMMIT | MEM_RESERVE,
                              PAGE_READWRITE)
    if not p:
        raise MemoryError(f"VirtualAlloc {nbytes / 2**30:.1f} GB failed "
                          f"err={ctypes.get_last_error()}")
    return ctypes.c_void_p(p)


def run(dst: ctypes.c_void_p, src: ctypes.c_void_p, chunk: int, n: int,
        label: str) -> None:
    rows = []
    for i in range(n):
        t0 = time.perf_counter()
        kernel32.RtlMoveMemory(ctypes.c_void_p(dst.value + i * chunk), src,
                               chunk)
        dt = time.perf_counter() - t0
        rows.append(chunk / dt / 2**30)
    print(f"{label:22s} {min(rows):5.2f} / {sum(rows) / len(rows):5.2f} / "
          f"{max(rows):5.2f} GB/s   ({rows[0]:.2f} first, {rows[-1]:.2f} last)"
          f"   avail {mem()[0]:.1f} GB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=14.7)
    ap.add_argument("--chunk-mb", type=float, default=585.0)
    ap.add_argument("--src-mb", type=float, default=512.0)
    ap.add_argument("--lock-src", action="store_true")
    args = ap.parse_args()

    chunk = int(args.chunk_mb * 2**20)
    total = int(args.gb * 2**30)
    total = (total + chunk - 1) // chunk * chunk
    n = total // chunk
    src_bytes = int(args.src_mb * 2**20)

    src = alloc(src_bytes)
    kernel32.RtlMoveMemory(src, src, src_bytes)          # fault the source in
    if args.lock_src:
        print("VirtualLock(src):", bool(kernel32.VirtualLock(src, src_bytes)))

    print(f"chunk {chunk / 2**20:.0f} MB x {n} = {total / 2**30:.2f} GB, "
          f"avail {mem()[0]:.1f} GB")
    bufs = []
    for k in range(2):
        b = alloc(total)
        bufs.append(b)
        run(b, src, chunk, n, f"dest{k} fresh")
        run(b, src, chunk, n, f"dest{k} warm ")
    for b in bufs:
        kernel32.VirtualFree(b, 0, MEM_RELEASE)
    kernel32.VirtualFree(src, 0, MEM_RELEASE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
