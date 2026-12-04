#!/usr/bin/env python3
"""HMAB metal-lab driver (standard library only).

  hmab.py check            checksum invariant across all variants, copy policies and wait modes
  hmab.py sweep PRESET [--frames N] [--warmup N] [--wait block|spin]
                           run a preset grid, write results/<preset>[-wait-spin]-<stamp>.csv
                           with its .json metadata, print a table
  hmab.py profile --args "FLAGS"
                           record one run under Instruments (Metal System Trace) to
                           profiles/profile-<stamp>.trace with its .json metadata (git-ignored)
  hmab.py usecase NAME [--frames N] [--warmup N] [--wait block|spin]
                           one named workload on this machine's memory path;
                           results/usecase-<name>[-wait-spin]-<stamp>.csv
"""
import argparse
import csv
import io
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meta  # noqa: E402

sys.path.insert(0, str(meta.REPO / "tools"))
import usecases  # noqa: E402

ROOT = meta.ROOT
BIN = ROOT / "build" / "hmab"
METALLIB = ROOT / "build" / "hmab.metallib"
RESULTS = ROOT / "results"
# make profile recordings: git-ignored, they hold the host name, device UUID and process paths
PROFILES = ROOT / "profiles"
SOURCES = [ROOT / "src" / "main.mm", ROOT / "shaders" / "hmab.metal", meta.REPO / "common" / "hmab_spec.h",
           meta.REPO / "common" / "hmab_pool.h", meta.REPO / "common" / "hmab_ranges.h"]

# Every way of running one workload on this machine; all must agree bit for bit.
VARIANTS = {
    "A uma": ["--variant", "uma"],
    "B dual full": ["--variant", "dual", "--upload", "full", "--download", "full"],
    "B dual spans": ["--variant", "dual", "--upload", "spans", "--download", "readback"],
    "B dual pages": ["--variant", "dual", "--upload", "pages", "--download", "full"],
    "B dual mprotect": ["--variant", "dual", "--upload", "pages", "--download", "full", "--track", "mprotect"],
    "E gpu": ["--variant", "gpu"],
}
# The spans ranges copied by one gather kernel. Kept out of VARIANTS so the grids that run every
# variant (ab, recomp) stay equal across labs; make check includes it, preset "gather" runs it.
GATHER = ["--variant", "dual", "--upload", "gather", "--download", "readback"]
CHECKED = {**VARIANTS, "B dual gather": GATHER}
# --inflight N >= 1 (rounds in flight): every variant stages its writes; dual only with gather.
INFLIGHT_VARIANTS = {"A uma": VARIANTS["A uma"], "B dual gather": GATHER, "E gpu": VARIANTS["E gpu"]}

CHECK_CASES = [
    ["--dirty", "0.2", "--span", "256", "--readback", "1.0"],
    ["--dirty", "0.05", "--span", "4096", "--readback", "0.3", "--dispatches", "7"],
    ["--dirty", "0.0", "--span", "32", "--readback", "0.0"],
    ["--dirty", "1.0", "--span", "65536", "--readback", "0.5", "--rounds", "1"],
]


def run(args):
    out = subprocess.run([str(BIN), "--csv", "--csv-header", *args], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"hmab {' '.join(args)} failed:\n{out.stderr}")
    rows = list(csv.DictReader(io.StringIO(out.stdout)))
    if len(rows) != 1:
        sys.exit(f"invalid CSV from hmab {' '.join(args)} (exit {out.returncode}): stdout {out.stdout!r}, stderr {out.stderr!r}")
    return rows[0]


def check():
    base = ["--state-mb", "6", "--rounds", "3", "--frames", "4", "--warmup", "1"]
    seen = {}
    failed = False
    for case in CHECK_CASES:
        sums = {name: run(base + case + v)["checksum"] for name, v in CHECKED.items()}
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
    print(f"{'OK  ' if ok else 'FAIL'} --wait spin, {' '.join(case)}: {sorted(set(spin.values()))}")
    # The number of CPU writer threads must not change the state or the write-fault count.
    for threads in ("2", "4"):
        rows = {name: run(base + case + v + ["--threads", threads]) for name, v in CHECKED.items()}
        faults1 = run(base + case + VARIANTS["B dual mprotect"])["faults"]
        ok = {r["checksum"] for r in rows.values()} == {seen[" ".join(case)]} and rows["B dual mprotect"]["faults"] == faults1
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} --threads {threads}, {' '.join(case)}: "
              f"{sorted({r['checksum'] for r in rows.values()})}, mprotect faults {rows['B dual mprotect']['faults']} (1 thread: {faults1})")
    # Extra read-only GPU passes must not change the state.
    reads = {name: run(base + case + v + ["--gpu-reads", "3"])["checksum"] for name, v in CHECKED.items()}
    ok = set(reads.values()) == {seen[" ".join(case)]}
    failed |= not ok
    print(f"{'OK  ' if ok else 'FAIL'} --gpu-reads 3, {' '.join(case)}: {sorted(set(reads.values()))}", flush=True)
    # A state that ends inside a tracking page larger than the OS page: protection must stay
    # inside the host mapping (review of a6a2a56, item 1; it crashed with SIGBUS before).
    tail = ["--state-mb", "0.10", "--span", "96", "--dirty", "0.7", "--readback", "0.13", "--dispatches", "13", "--page", "65536"]
    sums = {name: run(base + tail + v)["checksum"] for name, v in CHECKED.items()}
    ok = len(set(sums.values())) == 1
    failed |= not ok
    print(f"{'OK  ' if ok else 'FAIL'} partial final tracking page, {' '.join(tail)}: {sorted(set(sums.values()))}", flush=True)
    # Rounds in flight: one state per N across variants, different states for different N
    # (the CPU decides on older GPU results), and the extra knobs must not change it.
    for case in CHECK_CASES[:2]:
        per_n = {}
        for n in ("1", "2", "4"):
            sums = {name: run(base + case + v + ["--inflight", n])["checksum"] for name, v in INFLIGHT_VARIANTS.items()}
            extra = run(base + case + GATHER + ["--inflight", n, "--threads", "2", "--wait", "spin", "--gpu-reads", "2"])["checksum"]
            ok = len(set(sums.values())) == 1 and extra in sums.values()
            failed |= not ok
            per_n[n] = next(iter(sums.values()))
            print(f"{'OK  ' if ok else 'FAIL'} --inflight {n}, {' '.join(case)}: {sorted(set(sums.values()) | {extra})}", flush=True)
        ok = len(set(per_n.values())) == len(per_n) and seen[" ".join(case)] not in per_n.values()
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} --inflight 0/1/2/4 give different states, {' '.join(case)}", flush=True)
    sys.exit(1 if failed else 0)


def grid(common, axis, values, variants):
    return [(name, common + [axis, str(val)] + VARIANTS[name]) for val in values for name in variants]


MAIN = ["A uma", "B dual full", "B dual spans", "E gpu"]
# Per-block fill (DirectDough's question 2): at what dirty fraction of a 64 KiB block does copying
# the whole block beat copying the exact ranges? Writes are spread uniformly, so --dirty is the fill
# of every block. Both copy policies download the full state, so they differ only in the upload.
BLOCKFILL_DIRTY = ["0.01", "0.02", "0.05", "0.1", "0.2", "0.35", "0.5", "0.75", "0.9"]
BLOCKFILL_COMMON = ["--state-mb", "32", "--rounds", "4", "--page", "65536", "--readback", "0"]

# DirectDough's question 3: dirty page tracking with 1 vs several CPU writer threads (64 KiB
# blocks as in his emulator; small scattered writes into a large buffer). soft = from the slot
# list, mprotect = write faults (Windows: VirtualProtect), writewatch = GetWriteWatch (PC only).
TRACKING_COMMON = ["--state-mb", "64", "--rounds", "4", "--page", "65536", "--readback", "0"]
TRACKING_GRID = [(span, d, t) for span in ["256", "4096"] for d in ["0.02", "0.2"] for t in ["1", "2", "4", "8"]]

# DirectDough's question 1: data the CPU rewrites every frame, read by the GPU N times per
# frame. Zero-copy (D) pays a PCIe pass per read; copy-to-VRAM (C) pays the copy once and
# reads VRAM. One round per frame, the whole state rewritten in 64 KiB spans, no readback.
GPUREADS_COMMON = ["--rounds", "1", "--span", "65536", "--dirty", "1.0", "--readback", "0"]
INFLIGHT_N = ["0", "1", "2", "4", "8", "16"]
GPUREADS_GRID = [(mb, n) for mb in ["1", "4", "16", "64"] for n in ["1", "2", "4", "8", "16", "32"]]

PRESETS = {
    # A vs B on one machine: the cost of keeping two copies, every policy.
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
    "dispatches": grid(["--state-mb", "32", "--rounds", "4"], "--dispatches", [1, 100, 1000, 4000, 16000], ["A uma", "E gpu"]),
    # How much of the state the CPU touches per round (dirty + readback); 64 KB spans keep
    # copy command overhead out, so this isolates bandwidth (findings H3).
    "crossover": [(n, ["--state-mb", "32", "--rounds", "8", "--span", "65536", "--dirty", d, "--readback", rb] + VARIANTS[n])
                  for rb in ["0.0", "0.25", "0.5", "1.0"] for d in ["0.05", "0.2", "0.5"]
                  for n in ["A uma", "B dual full", "B dual spans", "E gpu"]],
    # Round-trip floor: tiny data, many exchanges (findings H6).
    "latency": [(n, ["--state-mb", mb, "--rounds", "32", "--dirty", "0.05", "--readback", "0.05"] + VARIANTS[n])
                for mb in ["1", "4"] for n in ["A uma", "B dual spans", "E gpu"]],
    "blockfill": [(n, BLOCKFILL_COMMON + ["--span", span, "--dirty", d] + v)
                  for span in ["256", "4096"] for d in BLOCKFILL_DIRTY
                  for n, v in [("A uma", VARIANTS["A uma"]),
                               ("B spans dl-full", ["--variant", "dual", "--upload", "spans", "--download", "full"]),
                               ("B pages 64K", ["--variant", "dual", "--upload", "pages", "--download", "full"]),
                               ("E gpu", VARIANTS["E gpu"])]],
    "tracking": [(n, TRACKING_COMMON + ["--span", span, "--dirty", d, "--threads", t] + v)
                 for span, d, t in TRACKING_GRID
                 for n, v in [("B pages soft", VARIANTS["B dual pages"]), ("B pages mprotect", VARIANTS["B dual mprotect"])]],
    # The gather upload against one blit per range, on the blockfill and crossover grids; the same
    # grid as cuda-lab's preset "gather" (findings_0412_1205).
    "gather": [(n, BLOCKFILL_COMMON + ["--span", span, "--dirty", d] + v)
               for span in ["256", "4096"] for d in BLOCKFILL_DIRTY
               for n, v in [("B spans dl-full", ["--variant", "dual", "--upload", "spans", "--download", "full"]),
                            ("B gather dl-full", ["--variant", "dual", "--upload", "gather", "--download", "full"])]]
              + [(n, ["--state-mb", "32", "--rounds", "8", "--span", "65536", "--dirty", d, "--readback", rb] + v)
                 for rb in ["0.0", "0.25", "0.5", "1.0"] for d in ["0.05", "0.2", "0.5"]
                 for n, v in [("B dual spans", VARIANTS["B dual spans"]), ("B dual gather", GATHER)]],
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
                 for mb, n in GPUREADS_GRID for name in ["A uma", "B dual spans", "E gpu"]],
}

COLUMNS = ["frame_ms_med", "fps", "cpu_ms", "track_ms", "encode_ms", "wait_ms", "gpu_ms", "up_mb", "down_mb", "copy_cmds", "faults"]


def sweep(preset, frames=60, warmup=10, wait="block"):
    pw = meta.power()
    print(f"  power: {pw}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    tag = "" if wait == "block" else f"-wait-{wait}"
    path = RESULTS / f"{preset}{tag}-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    common = ["--frames", str(frames), "--warmup", str(warmup), "--wait", wait]
    rows = []
    for name, args in PRESETS[preset]:
        row = {"label": name, **run(args + common)}
        rows.append(row)
        print(f"  {name:16} {' '.join(args)}  ->  {float(row['frame_ms_med']):.3f} ms", flush=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    meta.write(path, preset, pw, [BIN, METALLIB], SOURCES, frames=frames, warmup=warmup, wait=wait)

    # Retained performance: GPU-only frame time / variant frame time for the same workload.
    def key(r):
        # Every axis a preset varies, so that E is matched per row (gpureads varies gpu_reads).
        return (r["state_mb"], r["rounds"], r["dirty"], r["span"], r["readback"], r["dispatches"], r["inflight"],
                r["threads"], r["gpu_reads"])

    base = {key(r): float(r["frame_ms_med"]) for r in rows if r["variant"] == "gpu"}
    hdr = ["label", "state_mb", "rounds", "dispatches"] + COLUMNS + ["retained"]
    print("\n" + " | ".join(hdr))
    for r in rows:
        b = base.get(key(r))
        ret = f"{b / float(r['frame_ms_med']):.2f}" if b else "-"
        print(" | ".join([r[h] for h in hdr[:-1]] + [ret]))
    print(f"\nwritten {path.relative_to(ROOT)}")


def usecase(name, frames=60, warmup=10, wait="block"):
    pw = meta.power()
    print(f"  power: {pw}", flush=True)
    path = usecases.execute(
        name, "metal", frames, warmup, wait, RESULTS, run,
        lambda csv_path: meta.write(csv_path, f"usecase-{name}", pw, [BIN, METALLIB], SOURCES,
                                    frames=frames, warmup=warmup, wait=wait, usecase=name),
    )
    print(f"\nwritten {path.relative_to(ROOT)}")


PROFILE_TEMPLATE = "Metal System Trace"


def profile(flags):
    """One run of the binary recorded by Instruments: a timeline of CPU threads, command buffers
    and GPU work for a report, next to the CSV numbers. Profiling adds overhead, so the run's
    own timings are not results."""
    pw = meta.power()
    print(f"  power: {pw}", flush=True)
    PROFILES.mkdir(exist_ok=True)
    out = PROFILES / f"profile-{time.strftime('%Y%m%d-%H%M%S')}.trace"
    cmd = ["xcrun", "xctrace", "record", "--template", PROFILE_TEMPLATE, "--output", str(out), "--launch", "--", str(BIN), *flags]
    if subprocess.run(cmd).returncode != 0 or not out.exists():
        sys.exit(f"xctrace failed: {' '.join(cmd)}")
    meta.write(out, "profile", pw, [BIN, METALLIB], SOURCES, args=" ".join(flags),
               profiler=f"xctrace, template {PROFILE_TEMPLATE}", xctrace=meta.tool(["xcrun", "xctrace", "version"]))
    print(f"written {out.relative_to(ROOT)} (open with: open {out.relative_to(ROOT)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    sweep_parser = commands.add_parser("sweep")
    sweep_parser.add_argument("preset", choices=list(PRESETS))
    sweep_parser.add_argument("--frames", type=int, default=60)
    sweep_parser.add_argument("--warmup", type=int, default=10)
    sweep_parser.add_argument("--wait", choices=["block", "spin"], default="block")
    usecase_parser = commands.add_parser("usecase")
    usecase_parser.add_argument("name", choices=list(usecases.USECASES))
    usecase_parser.add_argument("--frames", type=int, default=60)
    usecase_parser.add_argument("--warmup", type=int, default=10)
    usecase_parser.add_argument("--wait", choices=["block", "spin"], default="block")
    profile_parser = commands.add_parser("profile")
    profile_parser.add_argument("--args", default="", help="hmab flags, one string")
    args = parser.parse_args()
    if not BIN.is_file():
        sys.exit(f"build the binary first: {BIN}")
    if args.command == "check":
        check()
    elif args.command == "profile":
        profile(args.args.split())
    else:
        if args.frames < 1 or args.warmup < 0:
            parser.error("frames >= 1 and warmup >= 0 required")
        if args.command == "usecase":
            usecase(args.name, args.frames, args.warmup, args.wait)
        else:
            sweep(args.preset, args.frames, args.warmup, args.wait)
