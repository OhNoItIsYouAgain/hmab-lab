#!/usr/bin/env python3
"""HMAB d3d12-lab driver (standard library only), vulkan-lab's scripts/hmab.py for the D3D12 binary.

  hmab.py check            checksum invariant across all variants and copy policies
  hmab.py sweep PRESET     run a preset grid, write results/<preset>[-wait-spin]-<stamp>.csv,
                           print a table (HMAB_BIN selects the binary)

Differences from vulkan-lab (docs/work/PLAN_d3d12.md):
- no --track mprotect: VirtualProtect fails on memory imported into D3D12, so "C dual mprotect"
  is not in VARIANTS, and the ab, recomp and tracking grids have no mprotect row; GetWriteWatch
  ("C dual writewatch") takes its place in make check;
- variant F rebar is CPU-visible VRAM through NVAPI (NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM);
- copy_cmds: spans and pages count one per range, and D3D12 issues one CopyBufferRegion per
  range; gather counts its one dispatch (the item list is read in place, not copied);
- make check runs the shared cases under the D3D12 debug layer (HMAB_D3D12_DEBUG=1).
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import shutil
import csv
import io
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = Path(os.environ.get("HMAB_BIN", ROOT / "build" / ("hmab.exe" if os.name == "nt" else "hmab")))
RESULTS = ROOT / "results"
CUDA_SRC = ROOT.parent / "cuda-lab" / "src"  # the CPU phase is cuda-lab's, the same code in both binaries
SOURCES = [ROOT / "src" / "main.cpp", ROOT / "shaders" / "hmab.hlsl", CUDA_SRC / "cpu_phase.cpp", CUDA_SRC / "cpu_phase.h",
           ROOT.parent / "common" / "hmab_spec.h", ROOT.parent / "common" / "hmab_pool.h",
           ROOT.parent / "common" / "hmab_ranges.h"]

# Every way of running one workload on this machine; all must agree bit for bit.
VARIANTS = {
    "C dual full": ["--variant", "dual", "--upload", "full", "--download", "full"],
    "C dual spans": ["--variant", "dual", "--upload", "spans", "--download", "readback"],
    "C dual pages": ["--variant", "dual", "--upload", "pages", "--download", "full"],
    "D zerocopy": ["--variant", "zerocopy"],
    "E gpu": ["--variant", "gpu"],
}
# Windows only; kept out of VARIANTS so that the shared preset grids stay equal across labs.
# In d3d12-lab it stands in for "C dual mprotect" in make check.
WRITEWATCH = ["--variant", "dual", "--upload", "pages", "--download", "full", "--track", "writewatch"]
# The spans ranges copied by one gather kernel (step 3d-gather). Kept out of VARIANTS so the
# grids that run every variant stay as they were; make check includes it, preset "gather" runs it.
GATHER = ["--variant", "dual", "--upload", "gather", "--download", "readback"]
# F (vulkan-lab and d3d12-lab): the state in CPU-visible VRAM; kept out of VARIANTS so the
# shared grids stay equal across labs; make check includes it, preset "rebar" runs it.
REBAR = ["--variant", "rebar"]
CHECKED = {**VARIANTS, "C dual writewatch": WRITEWATCH, "C dual gather": GATHER, "F rebar": REBAR}
# --inflight N >= 1 (rounds in flight): every variant stages its writes; dual only with gather.
INFLIGHT_VARIANTS = {"C dual gather": GATHER, "D zerocopy": VARIANTS["D zerocopy"], "E gpu": VARIANTS["E gpu"],
                     "F rebar": REBAR}

CHECK_CASES = [
    ["--dirty", "0.2", "--span", "256", "--readback", "1.0"],
    ["--dirty", "0.05", "--span", "4096", "--readback", "0.3", "--dispatches", "7"],
    ["--dirty", "0.0", "--span", "32", "--readback", "0.0"],
    ["--dirty", "1.0", "--span", "65536", "--readback", "0.5", "--rounds", "1"],
]


def run(args, validate=False):
    # validate: the D3D12 debug layer, whose errors fail the run (exit 3)
    env = {**os.environ, "HMAB_D3D12_DEBUG": "1"} if validate else None
    out = subprocess.run([str(BIN), "--csv", "--csv-header", *args], capture_output=True, text=True, env=env)
    if out.returncode != 0:
        sys.exit(f"hmab {' '.join(args)} failed:\n{out.stderr}")
    rows = list(csv.DictReader(io.StringIO(out.stdout)))
    if len(rows) != 1 or len(rows[0]) != 31 or None in rows[0] or None in rows[0].values():
        sys.exit(f"invalid CSV from hmab {' '.join(args)} (exit {out.returncode}): "
                 f"stdout {out.stdout!r}, stderr {out.stderr!r}")
    row = rows[0]
    for column in COLUMNS:
        if not math.isfinite(float(row[column])) or float(row[column]) < 0:
            sys.exit(f"invalid metric {column}: {row[column]}")
    if float(row['frame_ms_med']) <= 0:
        sys.exit('nonpositive frame time')
    return row


def check():
    base = ["--state-mb", "6", "--rounds", "3", "--frames", "4", "--warmup", "1"]
    seen = {}
    failed = False
    for case in CHECK_CASES:
        sums = {name: run(base + case + v, validate=True)["checksum"] for name, v in CHECKED.items()}
        ok = len(set(sums.values())) == 1
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} {' '.join(case)}")
        for name, s in sums.items():
            print(f"       {name:16} {s}")
        seen[" ".join(case)] = next(iter(sums.values()))
    # A frozen state would satisfy the invariant trivially; cases must diverge.
    if len(set(seen.values())) != len(seen):
        print("FAIL different workloads produced the same state")
        failed = True
    # How the CPU waits for the GPU must not change the state.
    case = CHECK_CASES[0]
    spin = {name: run(base + case + v + ["--wait", "spin"])["checksum"] for name, v in CHECKED.items()}
    ok = set(spin.values()) == {seen[" ".join(case)]}
    failed |= not ok
    print(f"{'OK  ' if ok else 'FAIL'} --wait spin, {' '.join(case)}: {sorted(set(spin.values()))}", flush=True)
    # The number of CPU writer threads must not change the state or the pages GetWriteWatch finds.
    for threads in ("2", "4"):
        rows = {name: run(base + case + v + ["--threads", threads]) for name, v in CHECKED.items()}
        up1 = run(base + case + WRITEWATCH)["up_mb"]
        ok = {r["checksum"] for r in rows.values()} == {seen[" ".join(case)]} and rows["C dual writewatch"]["up_mb"] == up1
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} --threads {threads}, {' '.join(case)}: "
              f"{sorted({r['checksum'] for r in rows.values()})}, writewatch up {rows['C dual writewatch']['up_mb']} MB (1 thread: {up1})", flush=True)
    # Extra read-only GPU passes must not change the state.
    reads = {name: run(base + case + v + ["--gpu-reads", "3"])["checksum"] for name, v in CHECKED.items()}
    ok = set(reads.values()) == {seen[" ".join(case)]}
    failed |= not ok
    print(f"{'OK  ' if ok else 'FAIL'} --gpu-reads 3, {' '.join(case)}: {sorted(set(reads.values()))}", flush=True)
    # GetWriteWatch tracking must find the same pages as the slot list (soft); d3d12-lab has no
    # write faults to compare with.
    for threads in ("1", "4"):
        ww = run(base + case + WRITEWATCH + ["--threads", threads])
        soft = run(base + case + VARIANTS["C dual pages"] + ["--threads", threads])
        ok = ww["checksum"] == seen[" ".join(case)] and ww["up_mb"] == soft["up_mb"] and ww["copy_cmds"] == soft["copy_cmds"]
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} --track writewatch --threads {threads}: {ww['checksum']}, "
              f"up {ww['up_mb']} MB / {ww['copy_cmds']} copies (soft: {soft['up_mb']} / {soft['copy_cmds']})", flush=True)
    # Tail page, spans crossing logical tracking pages, empty/full readback,
    # duplicate spans and a dispatch partition that does not divide the state.
    extra = [
        ["--state-mb", "0.10", "--span", "96", "--dirty", "0.7", "--readback", "0.13", "--dispatches", "13"],
        ["--state-mb", "0.20", "--span", "24576", "--dirty", "1", "--readback", "0"],
        ["--state-mb", "0.03", "--span", "32", "--dirty", "0", "--readback", "1", "--work", "0"],
    ]
    for case in extra:
        sums = {}
        for name, variant in CHECKED.items():
            row = run(["--rounds", "2", "--frames", "2", "--warmup", "1", "--verify"] + case + variant, validate=True)
            sums[name] = row['checksum']
            expected = expected_counters(row, warmup=1, case=case)
            for col in ('copy_cmds', 'faults'):
                if abs(float(row[col]) - expected[col]) > 0.51:
                    sys.exit(f'{name} {case}: {col}={row[col]}, expected {expected[col]}')
            for col in ('up_mb', 'down_mb'):
                if abs(float(row[col]) - expected[col]) > 0.00051:
                    sys.exit(f'{name} {case}: {col}={row[col]}, expected {expected[col]}')
        ok = len(set(sums.values())) == 1
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} CPU reference + traffic/fault counts: {' '.join(case)}", flush=True)
    # Rounds in flight: one state per N across variants and the CPU reference (decision from
    # the state N rounds back), different states for different N, extra knobs do not change it.
    for case in CHECK_CASES[:2]:
        per_n = {}
        for n in ("1", "2", "4"):
            sums = {name: run(base + case + v + ["--inflight", n])["checksum"] for name, v in INFLIGHT_VARIANTS.items()}
            extra_run = run(base + case + GATHER + ["--inflight", n, "--threads", "2", "--wait", "spin", "--gpu-reads", "2"])["checksum"]
            rebar_threads = run(base + case + REBAR + ["--inflight", n, "--threads", "4"])["checksum"]
            ok = len(set(sums.values())) == 1 and extra_run in sums.values() and rebar_threads in sums.values()
            failed |= not ok
            per_n[n] = next(iter(sums.values()))
            print(f"{'OK  ' if ok else 'FAIL'} --inflight {n}, {' '.join(case)}: {sorted(set(sums.values()) | {extra_run, rebar_threads})}", flush=True)
        ok = len(set(per_n.values())) == len(per_n) and seen[" ".join(case)] not in per_n.values()
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} --inflight 0/1/2/4 give different states, {' '.join(case)}", flush=True)
    for name, v in INFLIGHT_VARIANTS.items():
        run(["--state-mb", "0.10", "--span", "96", "--dirty", "0.7", "--readback", "0.13", "--dispatches", "13",
             "--rounds", "2", "--frames", "3", "--warmup", "1", "--inflight", "3", "--verify"] + v, validate=True)
    print("OK   --inflight 3: CPU reference for C gather, D, E, F", flush=True)
    invalid = [
        ['--upload', 'full', '--download', 'readback'],
        ['--upload', 'pages', '--download', 'readback'],
        ['--track', 'mprotect', '--upload', 'spans'],
        ['--variant', 'uma'], ['--frames', '0'], ['--warmup', '-1'],
        ['--rounds', '0'], ['--work', '-1'], ['--span', '33'], ['--span', '-32'],
        ['--page', '1'], ['--state-mb', 'nan'], ['--state-mb', 'inf'],
        ['--dirty', 'abc'], ['--dirty', '1.1'], ['--readback', '-0.1'],
        ['--dispatches', '999999999'], ['--rounds', '1.5'], ['--frames'],
        ['--inflight', '17'], ['--inflight', '-1'], ['--inflight', '1', '--upload', 'spans', '--download', 'readback'],
        ['--inflight', '1', '--upload', 'gather', '--download', 'full'], ['--inflight', '1', '--state-mb', '65'],
        ['--variant', 'rebar', '--threads', '0'],
        # d3d12-lab only: no write-fault tracking (VirtualProtect fails on imported memory).
        ['--upload', 'pages', '--download', 'full', '--track', 'mprotect'],
    ]
    for args in invalid:
        result = subprocess.run([str(BIN), '--state-mb', '0.03', *args], capture_output=True, text=True)
        if result.returncode != 2 or 'hmab:' not in result.stderr:
            sys.exit(f'expected argument error (2) for {args}, got {result.returncode}: {result.stderr}')
    print(f'OK   {len(invalid)} invalid argument/coherence cases', flush=True)
    sys.exit(1 if failed else 0)


def hash32(x):
    x &= 0xffffffff
    x ^= x >> 16
    x = x * 0x7feb352d & 0xffffffff
    x ^= x >> 15
    x = x * 0x846ca68b & 0xffffffff
    return x ^ (x >> 16)


def expected_counters(row, warmup, case):
    # Independent integer model, including clipped tail pages and duplicate slots.
    span = int(row['span'])
    # CSV rounds the effective size to .2 MB; derive exact bytes from input.
    requested = float(case[case.index('--state-mb') + 1])
    size = int(requested * 1048576) // span * span
    slots = size // span
    writes = math.floor(float(row['dirty']) * slots + 0.5)
    particles = size // 32
    prefix = math.floor(float(row['readback']) * particles + 0.5) * 32
    frames, rounds, page = int(row['frames']), int(row['rounds']), int(row['page'])
    total = dict(up_mb=0, down_mb=0, copy_cmds=0, faults=0)
    if row['variant'] == 'rebar':  # no upload; one copy of the readback prefix per round
        total['down_mb'] = rounds * prefix / 1048576
        total['copy_cmds'] = rounds * bool(prefix)
        return total
    if row['variant'] != 'dual':
        return total
    for frame in range(warmup, warmup + frames):
        for r in range(rounds):
            seed = hash32(frame * 0x9e3779b1 + r)
            chosen = sorted({hash32(seed ^ (i * 0x85ebca77 & 0xffffffff)) % slots for i in range(writes)})
            pages = sorted({p for slot in chosen for p in range(slot * span // page, ((slot + 1) * span - 1) // page + 1)})
            if row['upload'] == 'full':
                up, commands = size, 1
            elif row['upload'] in ('spans', 'gather'):
                up = len(chosen) * span
                commands = sum(i == 0 or slot != chosen[i-1] + 1 for i, slot in enumerate(chosen))
                if row['upload'] == 'gather':  # one dispatch; it reads the item list in place
                    commands = 1 if commands else 0
            else:
                up = sum(min(page, size - p * page) for p in pages)
                commands = sum(i == 0 or p != pages[i-1] + 1 for i, p in enumerate(pages))
            down = size if row['download'] == 'full' else prefix
            total['up_mb'] += up / 1048576 / frames
            total['down_mb'] += down / 1048576 / frames
            total['copy_cmds'] += (commands + bool(down)) / frames
            total['faults'] += (len(pages) if row['track'] == 'mprotect' else 0) / frames
    return total


def grid(common, axis, values, variants):
    return [(name, common + [axis, str(val)] + VARIANTS[name]) for val in values for name in variants]


MAIN = ["D zerocopy", "C dual full", "C dual spans", "E gpu"]
# Per-block fill (DirectDough's question 2): at what dirty fraction of a 64 KiB block does copying
# the whole block beat copying the exact ranges? Writes are spread uniformly, so --dirty is the fill
# of every block. Both copy policies download the full state, so they differ only in the upload.
BLOCKFILL_DIRTY = ["0.01", "0.02", "0.05", "0.1", "0.2", "0.35", "0.5", "0.75", "0.9"]
BLOCKFILL_COMMON = ["--state-mb", "32", "--rounds", "4", "--page", "65536", "--readback", "0"]

# DirectDough's question 3: dirty page tracking with 1 vs several CPU writer threads (64 KiB
# blocks as in his emulator; small scattered writes into a large buffer). soft = from the slot
# list, writewatch = GetWriteWatch (d3d12-lab has no mprotect: VirtualProtect fails on imported memory).
TRACKING_COMMON = ["--state-mb", "64", "--rounds", "4", "--page", "65536", "--readback", "0"]
TRACKING_GRID = [(span, d, t) for span in ["256", "4096"] for d in ["0.02", "0.2"] for t in ["1", "2", "4", "8"]]

# DirectDough's question 1: data the CPU rewrites every frame, read by the GPU N times per
# frame. Zero-copy (D) pays a PCIe pass per read; copy-to-VRAM (C) pays the copy once and
# reads VRAM. One round per frame, the whole state rewritten in 64 KiB spans, no readback.
GPUREADS_COMMON = ["--rounds", "1", "--span", "65536", "--dirty", "1.0", "--readback", "0"]
INFLIGHT_N = ["0", "1", "2", "4", "8", "16"]
GPUREADS_GRID = [(mb, n) for mb in ["1", "4", "16", "64"] for n in ["1", "2", "4", "8", "16", "32"]]

PRESETS = {
    # Same workload as Metal ab, covering C/D/E and all dual copy policies.
    "ab": [(n, ["--state-mb", "64", "--rounds", "8"] + v) for n, v in VARIANTS.items()],
    # Degradation with exchange frequency (performance retained vs own GPU-only baseline).
    "rounds": grid(["--state-mb", "32"], "--rounds", [1, 2, 4, 8, 16, 32], MAIN),
    # State size at fixed exchange frequency.
    "state": grid(["--rounds", "8"], "--state-mb", [8, 16, 32, 64, 128, 256, 512], MAIN),
    # Numbers from the recomp report: 32 MB mirrored, ~6 MB dirty in ~700 blocks, 8k+ draws.
    "recomp": [(n, ["--state-mb", "32", "--rounds", "1", "--dirty", "0.1875", "--span", "8192",
                    "--readback", "1.0", "--dispatches", "8000"] + VARIANTS[n])
               for n in VARIANTS],
    # Command count alone: same work split into more dispatches.
    "dispatches": grid(["--state-mb", "32", "--rounds", "4"], "--dispatches", [1, 100, 1000, 4000, 16000], ["C dual full", "D zerocopy", "E gpu"]),
    # Same dirty/readback grid as Metal; C full/C spans/D/E cover the PC policies.
    "crossover": [(n, ["--state-mb", "32", "--rounds", "8", "--span", "65536", "--dirty", d, "--readback", rb] + VARIANTS[n])
                  for rb in ["0.0", "0.25", "0.5", "1.0"] for d in ["0.05", "0.2", "0.5"]
                  for n in ["C dual full", "C dual spans", "D zerocopy", "E gpu"]],
    "latency": [(n, ["--state-mb", mb, "--rounds", "32", "--dirty", "0.05", "--readback", "0.05"] + VARIANTS[n])
                for mb in ["1", "4"] for n in ["C dual spans", "D zerocopy", "E gpu"]],
    "blockfill": [(n, BLOCKFILL_COMMON + ["--span", span, "--dirty", d] + v)
                  for span in ["256", "4096"] for d in BLOCKFILL_DIRTY
                  for n, v in [("C spans dl-full", ["--variant", "dual", "--upload", "spans", "--download", "full"]),
                               ("C pages 64K", ["--variant", "dual", "--upload", "pages", "--download", "full"]),
                               ("D zerocopy", VARIANTS["D zerocopy"]),
                               ("E gpu", VARIANTS["E gpu"])]],
    "tracking": [(n, TRACKING_COMMON + ["--span", span, "--dirty", d, "--threads", t] + v)
                 for span, d, t in TRACKING_GRID
                 for n, v in [("C pages soft", VARIANTS["C dual pages"]), ("C pages writewatch", WRITEWATCH)]],
    # The gather upload against one copy region per range, on the blockfill and crossover grids
    # (cuda-lab: against one cudaMemcpyAsync per range, findings_0412_1130).
    "gather": [(n, BLOCKFILL_COMMON + ["--span", span, "--dirty", d] + v)
               for span in ["256", "4096"] for d in BLOCKFILL_DIRTY
               for n, v in [("C spans dl-full", ["--variant", "dual", "--upload", "spans", "--download", "full"]),
                            ("C gather dl-full", ["--variant", "dual", "--upload", "gather", "--download", "full"])]]
              + [(n, ["--state-mb", "32", "--rounds", "8", "--span", "65536", "--dirty", d, "--readback", rb] + v)
                 for rb in ["0.0", "0.25", "0.5", "1.0"] for d in ["0.05", "0.2", "0.5"]
                 for n, v in [("C dual spans", VARIANTS["C dual spans"]), ("C dual gather", GATHER)]],
    # Rounds in flight (step 3e, docs/work/PLAN_inflight.md): N = 0 is the synchronous mode.
    "inflight": [(n, ["--state-mb", "32", "--rounds", "8", "--span", span, "--dirty", d, "--readback", rb, "--inflight", k] + v)
                 for span in ["65536", "4096"] for d in ["0.05", "0.2"] for rb in ["0.05", "0.25"]
                 for k in INFLIGHT_N for n, v in INFLIGHT_VARIANTS.items()]
                + [(n, ["--state-mb", "1", "--rounds", "32", "--dirty", "0.05", "--readback", "0.05", "--inflight", k] + v)
                   for k in INFLIGHT_N for n, v in INFLIGHT_VARIANTS.items()],
    # 3e-wide (a): rounds in flight where the M1 led in synchronous mode, the high-touch crossover
    # rows (findings_0412_1640, 3e-wide). Same variants as "inflight".
    "inflight-wide": [(n, ["--state-mb", "32", "--rounds", "8", "--span", "65536", "--dirty", d, "--readback", rb, "--inflight", k] + v)
                      for d in ["0.2", "0.5"] for rb in ["0.5", "1.0"]
                      for k in ["0", "2", "4", "16"] for n, v in INFLIGHT_VARIANTS.items()],
    "gpureads": [(name, GPUREADS_COMMON + ["--state-mb", mb, "--gpu-reads", n] + VARIANTS[name])
                 for mb, n in GPUREADS_GRID for name in ["C dual spans", "D zerocopy", "E gpu"]],
    # Question 4 of the decision map in a frame (PLAN_vulkan.md): F against the best copy paths,
    # on the crossover grid and on the blockfill grid without readback.
    "rebar": [(n, ["--state-mb", "32", "--rounds", "8", "--span", "65536", "--dirty", d, "--readback", rb] + v)
              for rb in ["0.0", "0.25", "0.5", "1.0"] for d in ["0.05", "0.2", "0.5"]
              for n, v in [("C dual spans", VARIANTS["C dual spans"]), ("C dual gather", GATHER),
                           ("F rebar", REBAR), ("E gpu", VARIANTS["E gpu"])]]
             + [(n, BLOCKFILL_COMMON + ["--span", span, "--dirty", d] + v)
                for span in ["256", "4096"] for d in BLOCKFILL_DIRTY
                for n, v in [("C dual spans", VARIANTS["C dual spans"]), ("C dual gather", GATHER),
                             ("F rebar", REBAR), ("E gpu", VARIANTS["E gpu"])]],
    # F with several CPU writer threads (findings_0412_1120: without GPU work, four threads writing
    # 4 KiB spans over a third of the state lost to RAM + copy, as the BAR takes ~10.5 GB/s on 2-8
    # threads and RAM 30 GB/s). Part 1: the blockfill grid without readback, synchronous. Part 2:
    # 4 KiB spans with readback, synchronous and with 4 rounds in flight (findings_0412_2310).
    "rebar-threads": [(n, BLOCKFILL_COMMON + ["--span", span, "--dirty", d, "--threads", t] + v)
                      for span in ["256", "4096"] for d in ["0.05", "0.2", "0.35", "0.5", "0.75", "0.9"] for t in ["1", "2", "4", "8"]
                      for n, v in [("C dual spans", VARIANTS["C dual spans"]), ("C dual gather", GATHER), ("F rebar", REBAR)]]
                     + [(n, ["--state-mb", "32", "--rounds", "8", "--span", "4096", "--dirty", d, "--readback", rb,
                             "--inflight", k, "--threads", t] + v)
                        for d in ["0.2", "0.5"] for rb in ["0.25", "1.0"] for k in ["0", "4"] for t in ["1", "2", "4", "8"]
                        for n, v in [("C dual gather", GATHER), ("F rebar", REBAR)]],
}

COLUMNS = ["frame_ms_med", "fps", "cpu_ms", "track_ms", "encode_ms", "wait_ms", "gpu_ms", "up_mb", "down_mb", "copy_cmds", "faults"]


def sweep(preset, frames=60, warmup=10, wait='block'):
    if preset not in PRESETS:
        sys.exit(f"unknown preset '{preset}', choose from: {', '.join(PRESETS)}")
    RESULTS.mkdir(exist_ok=True)
    tag = '' if wait == 'block' else f'-wait-{wait}'
    path = RESULTS / f"{preset}{tag}-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    metadata(path, preset, frames, warmup, wait)
    rows = []
    for name, args in PRESETS[preset]:
        row = {"label": name, **run(args + ["--frames", str(frames), "--warmup", str(warmup), "--wait", wait])}
        rows.append(row)
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()), lineterminator="\n")
            if len(rows) == 1:
                writer.writeheader()
            writer.writerow(row)
        print(f"  {name:16} {' '.join(args)}  ->  {float(row['frame_ms_med']):.3f} ms", flush=True)
    # Retained performance: GPU-only frame time / variant frame time for the same workload.
    def key(r):
        # Every axis a preset varies, so that E is matched per row (gpureads varies gpu_reads).
        return tuple(r[k] for k in ("state_mb", "rounds", "work", "dirty", "span", "readback", "page", "dispatches", "frames",
                                    "inflight", "threads", "gpu_reads"))

    base = {key(r): float(r["frame_ms_med"]) for r in rows if r["variant"] == "gpu"}
    hdr = ["label", "state_mb", "rounds", "dispatches"] + COLUMNS + ["retained"]
    print("\n" + " | ".join(hdr))
    for r in rows:
        b = base.get(key(r))
        ret = f"{b / float(r['frame_ms_med']):.4f}" if b else "-"
        print(" | ".join([r[h] for h in hdr[:-1]] + [ret]))
    print(f"\nwritten {path.relative_to(ROOT)}")


def metadata(path, preset, frames, warmup, wait='block'):
    def command(args):
        if not shutil.which(args[0]):
            return None
        p = subprocess.run(args, capture_output=True, text=True)
        return (p.stdout + p.stderr).strip()
    cpu = platform.processor()
    if os.name == 'nt':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    # Host compiler of the CPU phase (cpu_phase.cpp), as reported by the binary itself.
    help_text = subprocess.run([str(BIN), '--help'], capture_output=True, text=True).stdout
    cpu_build = next((' '.join(line.split(':', 1)[1].split()) for line in help_text.splitlines()
                      if line.startswith('cpu phase build:')), None)
    # Device, shader model, driver and wave lanes: the first line of the binary's human summary.
    summary = subprocess.run([str(BIN), '--state-mb', '1', '--frames', '1', '--warmup', '0', '--variant', 'gpu'],
                             capture_output=True, text=True).stdout
    first = (summary.splitlines() or [''])[0].split('  variant=')[0]
    d3d12_device = first[len('HMAB d3d12-lab'):].strip() if first.startswith('HMAB d3d12-lab') else None
    data = {
        'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'preset': preset, 'frames': frames, 'warmup': warmup, 'wait': wait,
        'platform': platform.platform(), 'cpu': cpu,
        'python': platform.python_version(),
        'gpu': command(['nvidia-smi', '--query-gpu=name,driver_version,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.total', '--format=csv']),
        # The Windows SDK the shaders were compiled with (dxc) and the D3D12 headers came from (vcvars).
        'windows_sdk': os.environ.get('WindowsSDKVersion', '').strip('\\') or None,
        'd3d12_device': d3d12_device,
        'binary_sha256': digest(BIN),
        'source_sha256': digest(ROOT / 'src' / 'main.cpp'),
        'shaders_sha256': digest(ROOT / 'shaders' / 'hmab.hlsl'),
        'cpu_phase_sha256': digest(CUDA_SRC / 'cpu_phase.cpp'),
        'cpu_phase_build': cpu_build,
        'spec_sha256': digest(ROOT.parent / 'common' / 'hmab_spec.h'),
        # Every source hmab.exe is built from, by file name, as metal-lab's sources_sha256: the
        # shared headers in common/ carry the same hash in both labs' JSON when they match.
        'sources_sha256': {f.name: digest(f) for f in SOURCES},
        'timing': 'gpu_ms is the timestamp-query interval of each round\'s command list; encode_ms is recording and submission',
    }
    with path.with_suffix('.json').open('w', newline='\n') as f:
        f.write(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check')
    sweep_parser = commands.add_parser('sweep')
    sweep_parser.add_argument('preset', choices=list(PRESETS))
    sweep_parser.add_argument('--frames', type=int, default=60)
    sweep_parser.add_argument('--warmup', type=int, default=10)
    sweep_parser.add_argument('--wait', choices=['block', 'spin'], default='block')
    args = parser.parse_args()
    if not BIN.is_file():
        sys.exit(f'build the D3D12 binary first: {BIN}')
    if args.command == 'check':
        check()
    else:
        if args.frames < 1 or args.warmup < 0:
            parser.error('frames >= 1 and warmup >= 0 required')
        sweep(args.preset, args.frames, args.warmup, args.wait)
