#!/usr/bin/env python3
"""Diagnosis for metal-lab (standard library only).

  diag.py cpu    CPU phase alone: Apple clang build of ../cuda-lab/diag/cpu_bench.cpp,
                 --impl ref|hoisted, default QoS vs background QoS (E-cores only)
                 -> results/diag-cpu-<stamp>.csv + .json
  diag.py phase  step 0b: the same CPU code around idle gaps, shared buffers and GPU work
                 (diag/cpu_phase.mm, one variable per mode) -> results/diag-phase-<stamp>.csv + .json
  diag.py shared shared against private GPU reads (diag/shared_read.mm): allocation x CPU
                 writes x access pattern x size, one variable per row
                 -> results/diag-shared-<stamp>.csv + .json
  diag.py cache  findings_0712_1930's hypothesis (the read cost is lines the CPU wrote, held in
                 its caches): shared buffer x 9 CPU-touch modes x 7 sizes, sequential reads, the
                 grid 3 times; prints a first verdict -> results/diag-cache-<stamp>.csv + .json
  diag.py all    cpu + phase + shared + cache

The binary is built by `make diag` (build/diag/cpu_bench). The workloads are the
CPU_WORKLOADS of cuda-lab/scripts/diag.py, so rows join with the PC diag-cpu rows on
(workload, impl, core). Do not run it next to a sweep: both measure the same machine.
"""
import csv
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meta  # noqa: E402
from meta import power, power_label, run  # noqa: E402,F401  (power* used by callers too)

ROOT = meta.ROOT
REPO = meta.REPO
RESULTS = ROOT / "results"
EXE = ROOT / "build" / "diag" / "cpu_bench"
PHASE_EXE = ROOT / "build" / "diag" / "cpu_phase"
SHARED_EXE = ROOT / "build" / "diag" / "shared_read"
HMAB = ROOT / "build" / "hmab"
METALLIB = ROOT / "build" / "hmab.metallib"
SOURCES = [REPO / "cuda-lab" / "diag" / "cpu_bench.cpp", ROOT / "diag" / "cpu_phase.mm",
           ROOT / "diag" / "shared_read.mm", ROOT / "src" / "main.mm", REPO / "common" / "hmab_spec.h"]
FRAMES, WARMUP = 30, 5

# Identical to CPU_WORKLOADS in cuda-lab/scripts/diag.py (and the PC checksums they must give).
CPU_WORKLOADS = {
    "crossover d0.5 rb0": ["--state-mb", "32", "--rounds", "8", "--span", "65536", "--dirty", "0.5", "--readback", "0"],
    "ab": ["--state-mb", "64", "--rounds", "8", "--span", "256", "--dirty", "0.2", "--readback", "1"],
}
PC_CHECKSUMS = {"crossover d0.5 rb0": "617fde62eadf40a7", "ab": "044677d1eac91d35"}

# macOS has no thread pinning; background QoS confines a process to the E-cores.
CORES = {"any": [], "E": ["taskpolicy", "-b"]}


def write(kind, rows, note, pw):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"diag-{kind}-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    meta.write(path, f"diag-{kind}", pw, [EXE, PHASE_EXE, SHARED_EXE, HMAB, METALLIB], SOURCES, frames=FRAMES, warmup=WARMUP, note=note)
    print(f"written {path.relative_to(ROOT)}")


def cpu():
    if not EXE.is_file():
        sys.exit(f"{EXE} missing; run `make diag`")
    pw = power()
    print(f"  power: {pw}", flush=True)
    rows = []
    for wl, args in CPU_WORKLOADS.items():
        for impl in ("ref", "hoisted"):
            for core, prefix in CORES.items():
                cmd = prefix + [EXE, "--header", "--frames", FRAMES, "--warmup", WARMUP, "--impl", impl, *args]
                row = next(csv.DictReader(io.StringIO(run(cmd))))
                row = {"workload": wl, "build": "clang", "core": core, "power": power_label(pw), **row}
                rows.append(row)
                print(f"  {wl:20} {impl:8} {core:4} mutate {float(row['mutate_ms_med']):8.3f} ms  "
                      f"count {float(row['count_ms_med']):7.3f} ms  {row['checksum']}", flush=True)
    for wl, expected in PC_CHECKSUMS.items():
        sums = {r["checksum"] for r in rows if r["workload"] == wl}
        if sums != {expected}:
            sys.exit(f"checksum mismatch for {wl}: {sums}, PC gives {expected}")
    write("cpu", rows, "cpu_bench (cuda-lab/diag/cpu_bench.cpp) built by Apple clang -O2; core 'any' = default QoS, "
                       "'E' = taskpolicy -b (background QoS, efficiency cores only); mutate/count are per-frame sums "
                       "over rounds (medians). Checksums equal the PC diag-cpu rows.", pw)


# Modes of diag/cpu_phase.mm; gpu-state runs first and sets the sleep gap.
PHASE_MODES = ["gpu-state", "gpu-state-spin", "gpu-other", "malloc", "malloc-sleep", "shared", "shared-sleep"]


def phase():
    for exe in (PHASE_EXE, HMAB, METALLIB):
        if not exe.is_file():
            sys.exit(f"{exe} missing; run `make diag`")
    pw = power()
    print(f"  power: {pw}", flush=True)
    rows = []
    for wl, args in CPU_WORKLOADS.items():
        gap_us = 0
        by_mode = {}
        for mode in PHASE_MODES:
            cmd = [PHASE_EXE, "--header", "--mode", mode, "--frames", FRAMES, "--warmup", WARMUP,
                   "--metallib", METALLIB, "--gap-us", gap_us, *args]
            row = next(csv.DictReader(io.StringIO(run(cmd))))
            if mode == "gpu-state":
                gap_us = max(1, round(float(row["gap_ms_med"]) * 1000 / int(row["rounds"])))
            row = {"workload": wl, "power": power_label(pw), **row}
            rows.append(row)
            by_mode[mode] = row
            print(f"  {wl:20} {mode:15} cpu {float(row['cpu_ms_med']):8.3f} ms (mutate {float(row['mutate_ms_med']):7.3f}"
                  f" count {float(row['count_ms_med']):6.3f})  gap {float(row['gap_ms_med']):7.3f} ms  {row['checksum']}", flush=True)
        # Invariants: CPU-only state = cpu_bench (PC) checksum; GPU-written state = hmab uma checksum.
        cpu_only = {by_mode[m]["checksum"] for m in ("gpu-other", "malloc", "malloc-sleep", "shared", "shared-sleep")}
        if cpu_only != {PC_CHECKSUMS[wl]}:
            sys.exit(f"{wl}: CPU-only modes give {cpu_only}, cpu_bench gives {PC_CHECKSUMS[wl]}")
        ref = run([HMAB, "--csv", "--variant", "uma", "--frames", FRAMES, "--warmup", WARMUP, "--work", "16", *args]).strip().split(",")[-1]
        gpu_state = {by_mode[m]["checksum"] for m in ("gpu-state", "gpu-state-spin")}
        if gpu_state != {ref}:
            sys.exit(f"{wl}: gpu-state modes give {gpu_state}, hmab uma gives {ref}")
    write("phase", rows, "diag/cpu_phase.mm: the metal-lab CPU phase (cpu_mutate + cpu_count, verbatim from src/main.mm) "
                         "per mode, one variable each; cpu/mutate/count/gap are per-frame sums over rounds (medians); "
                         "sleep gap = gpu-state gap per round. CPU-only modes end in the cpu_bench checksum, gpu-state "
                         "modes in the hmab --variant uma checksum (checked).", pw)


# Step `shared`: why the GPU reads a shared buffer slower than a private one (findings_0412_0845, Q1).
# (alloc, touch) pairs; private is the reference of every (size, pattern).
SHARED_CONFIGS = [("private", "none"), ("shared", "none"), ("shared", "once"), ("shared", "frame"),
                  ("heap", "none"), ("heap", "frame"), ("nocopy", "none"), ("nocopy", "frame")]
SHARED_PATTERNS = ["seq", "line", "page"]
SHARED_SIZES_MB = [1, 4, 16, 64]
SHARED_PASSES = 16


def shared():
    if not SHARED_EXE.is_file():
        sys.exit(f"{SHARED_EXE} missing; run `make diag`")
    pw = power()
    print(f"  power: {pw}", flush=True)
    rows = []
    for size in SHARED_SIZES_MB:
        for pattern in SHARED_PATTERNS:
            ref = None
            for alloc, touch in SHARED_CONFIGS:
                cmd = [SHARED_EXE, "--header", "--alloc", alloc, "--touch", touch, "--pattern", pattern,
                       "--size-mb", size, "--passes", SHARED_PASSES, "--frames", FRAMES, "--warmup", WARMUP]
                row = next(csv.DictReader(io.StringIO(run(cmd))))
                pass_ms = float(row["pass_ms_med"])
                if alloc == "private":
                    ref = pass_ms
                row = {"power": power_label(pw), **row, "vs_private": f"{pass_ms / ref:.3f}" if ref else ""}
                rows.append(row)
                print(f"  {size:3} MB {pattern:5} {alloc:8} {touch:6} pass {pass_ms:7.4f} ms ({row['pass_gbps']:>6} GB/s)"
                      f"  x{row['vs_private']:>6} of private  first {float(row['first_ms_med']):7.4f} ms", flush=True)
        xors = {r["xor"] for r in rows if int(r["size_mb"]) == size}
        if len(xors) != 1:
            sys.exit(f"{size} MB: rows disagree on the data read: {xors}")
    write("shared", rows, "diag/shared_read.mm: GPU read passes over one buffer; pass_ms = (time of 1 + passes read "
                          "passes - time of 1) / passes, per frame, median (GPU timestamps); vs_private = pass_ms over "
                          "private's at the same size and pattern. alloc: private | shared (newBufferWithLength) | heap "
                          "(shared MTLHeap) | nocopy (newBufferWithBytesNoCopy on mmap); touch: none (GPU-filled) | once | "
                          "frame (CPU rewrites the buffer before each command buffer); pattern: seq | line (one 128 B line "
                          "per thread, same 16 KiB page) | page (one 16 KiB page per thread). Every pass checked against "
                          "the CPU's XOR of the data.", pw)


# Step `cache`: tests findings_0712_1930, verdict 5, and what follows from either answer
# (docs/work/findings_0712_2010.md has the decision tree).
CACHE_TOUCHES = ["none", "once", "evict", "flush", "gpu-over", "read", "page-touch", "frame", "frame-e"]
CACHE_SIZES_MB = [1, 2, 4, 8, 16, 32, 64]
CACHE_REPEATS = 3
SMALL_MB = [1, 2, 4]   # where findings_0712_1930 saw the cost of `once`


def cache():
    if not SHARED_EXE.is_file():
        sys.exit(f"{SHARED_EXE} missing; run `make diag`")
    pw = power()
    print(f"  power: {pw}", flush=True)
    rows = []
    for rep_i in range(1, CACHE_REPEATS + 1):
        for size in CACHE_SIZES_MB:
            ref = None
            for alloc, touch in [("private", "none")] + [("shared", t) for t in CACHE_TOUCHES]:
                cmd = [SHARED_EXE, "--header", "--alloc", alloc, "--touch", touch, "--pattern", "seq",
                       "--size-mb", size, "--passes", SHARED_PASSES, "--frames", FRAMES, "--warmup", WARMUP]
                row = next(csv.DictReader(io.StringIO(run(cmd))))
                pass_ms = float(row["pass_ms_med"])
                if alloc == "private":
                    ref = pass_ms
                row = {"run": rep_i, "power": power_label(pw), **row, "vs_private": f"{pass_ms / ref:.3f}"}
                rows.append(row)
                print(f"  run {rep_i} {size:3} MB {alloc:8} {touch:10} pass {pass_ms:7.4f} ms  x{row['vs_private']} of private"
                      f"  setup {float(row['setup_ms']):7.2f} ms  prep {float(row['prep_ms_med']):7.3f} ms", flush=True)
            xors = {r["xor"] for r in rows if int(r["size_mb"]) == size}
            if len(xors) != 1:
                sys.exit(f"{size} MB: rows disagree on the data read: {xors}")
    write("cache", rows, "diag/shared_read.mm, sequential reads; the grid run 3 times (column run). vs_private = pass_ms "
                         "over private's at the same size in the same run. touch modes: see the header of "
                         "shared_read.mm; setup_ms = one-off CPU work after the first fill, prep_ms_med = CPU work "
                         "before each command buffer. Decision tree: docs/work/findings_0712_2010.md.", pw)
    cache_verdict(rows)


def cache_verdict(rows):
    """Medians over the runs, then the first reading of docs/work/findings_0712_2010.md (thresholds there)."""
    def med(vals):
        vals = sorted(vals)
        return vals[len(vals) // 2]
    r = {}
    for row in rows:
        if row["alloc"] == "shared":
            r.setdefault((row["touch"], int(row["size_mb"])), []).append(float(row["vs_private"]))
    m = {k: med(v) for k, v in r.items()}
    print("\n  vs_private, median of the runs (seq):")
    print("  " + "touch".ljust(11) + "".join(f"{s:>7} MB" for s in CACHE_SIZES_MB))
    for t in CACHE_TOUCHES:
        print("  " + t.ljust(11) + "".join(f"{m[(t, s)]:10.2f}" for s in CACHE_SIZES_MB))
    small = {t: med([m[(t, s)] for s in SMALL_MB]) for t in CACHE_TOUCHES}
    base = small["once"] - 1

    def share(t):  # how much of once's excess cost is left with mode t, 0 = none, 1 = all
        return (small[t] - 1) / base

    print(f"\n  1-4 MB medians: " + ", ".join(f"{t} {small[t]:.2f}" for t in CACHE_TOUCHES))
    if base < 0.05:
        print("  verdict: `once` costs < 5 % at 1-4 MB: the effect did not reproduce; case C of the decision tree")
        return
    e = share("evict")
    case = "A (cache residence confirmed)" if e <= 0.3 else "B (not cache residence)" if e >= 0.7 else "C (partial)"
    print(f"  evict keeps {e:.0%} of once's excess: case {case}")
    for t in ("flush", "gpu-over", "read", "page-touch"):
        print(f"  {t:10} keeps {share(t):.0%} of once's excess")
    cost = {}
    for row in rows:
        if row["touch"] == "flush":
            cost.setdefault(int(row["size_mb"]), []).append((float(row["setup_ms"]), float(row["copy_ms"])))
    print("  flush setup_ms (CPU) / copy_ms (GPU blit) by size: "
          + ", ".join(f"{s} MB {med([a for a, _ in cost[s]]):.3f}/{med([b for _, b in cost[s]]):.3f}" for s in CACHE_SIZES_MB))
    print("  frame / frame-e by size: " + ", ".join(f"{s} MB {m[('frame', s)]:.2f}/{m[('frame-e', s)]:.2f}" for s in CACHE_SIZES_MB))
    print("  Read the rows against docs/work/findings_0712_2010.md before writing the note.")


STEPS = {"cpu": cpu, "phase": phase, "shared": shared, "cache": cache}

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step != "all" and step not in STEPS:
        sys.exit(f"unknown step '{step}' (metal-lab has: {', '.join(STEPS)}, all)")
    for name, fn in STEPS.items():
        if step in (name, "all"):
            fn()
