#!/usr/bin/env python3
"""Step 0a diagnosis for metal-lab (standard library only).

  diag.py cpu   CPU phase alone: Apple clang build of ../cuda-lab/diag/cpu_bench.cpp,
                --impl ref|hoisted, default QoS vs background QoS (E-cores only)
                -> results/diag-cpu-<stamp>.csv + .json

The binary is built by `make diag` (build/diag/cpu_bench). The workloads are the
CPU_WORKLOADS of cuda-lab/scripts/diag.py, so rows join with the PC diag-cpu rows on
(workload, impl, core). Do not run it next to a sweep: both measure the same machine.
"""
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
RESULTS = ROOT / "results"
EXE = ROOT / "build" / "diag" / "cpu_bench"
SOURCES = [REPO / "cuda-lab" / "diag" / "cpu_bench.cpp", REPO / "common" / "hmab_spec.h"]
FRAMES, WARMUP = 30, 5

# Identical to CPU_WORKLOADS in cuda-lab/scripts/diag.py (and the PC checksums they must give).
CPU_WORKLOADS = {
    "crossover d0.5 rb0": ["--state-mb", "32", "--rounds", "8", "--span", "65536", "--dirty", "0.5", "--readback", "0"],
    "ab": ["--state-mb", "64", "--rounds", "8", "--span", "256", "--dirty", "0.2", "--readback", "1"],
}
PC_CHECKSUMS = {"crossover d0.5 rb0": "617fde62eadf40a7", "ab": "044677d1eac91d35"}

# macOS has no thread pinning; background QoS confines a process to the E-cores.
CORES = {"any": [], "E": ["taskpolicy", "-b"]}


def run(cmd):
    out = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"{' '.join(map(str, cmd))} failed:\n{out.stderr}")
    return out.stdout


def tool(cmd):
    return run(cmd).strip().splitlines()[0]


def metadata(path, note):
    """Environment next to the CSV: public release numbers only, no device identifiers."""
    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "preset": "diag-cpu",
        "frames": FRAMES,
        "warmup": WARMUP,
        "platform": f"macOS {platform.mac_ver()[0]} ({tool(['sw_vers', '-buildVersion'])})",
        "chip": tool(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cores": f"{tool(['sysctl', '-n', 'hw.perflevel0.physicalcpu'])} performance + "
                 f"{tool(['sysctl', '-n', 'hw.perflevel1.physicalcpu'])} efficiency",
        "xcode": " ".join(run(["xcodebuild", "-version"]).split()),
        "compiler": tool(["clang++", "--version"]),
        "python": platform.python_version(),
        "binary_sha256": hashlib.sha256(EXE.read_bytes()).hexdigest(),
        "sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
        "note": note,
    }
    with path.with_suffix(".json").open("w", newline="\n") as f:
        f.write(json.dumps(meta, indent=2) + "\n")


def cpu():
    if not EXE.is_file():
        sys.exit(f"{EXE} missing; run `make diag`")
    rows = []
    for wl, args in CPU_WORKLOADS.items():
        for impl in ("ref", "hoisted"):
            for core, prefix in CORES.items():
                cmd = prefix + [EXE, "--header", "--frames", FRAMES, "--warmup", WARMUP, "--impl", impl, *args]
                row = next(csv.DictReader(io.StringIO(run(cmd))))
                row = {"workload": wl, "build": "clang", "core": core, **row}
                rows.append(row)
                print(f"  {wl:20} {impl:8} {core:4} mutate {float(row['mutate_ms_med']):8.3f} ms  "
                      f"count {float(row['count_ms_med']):7.3f} ms  {row['checksum']}", flush=True)
    for wl, expected in PC_CHECKSUMS.items():
        sums = {r["checksum"] for r in rows if r["workload"] == wl}
        if sums != {expected}:
            sys.exit(f"checksum mismatch for {wl}: {sums}, PC gives {expected}")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"diag-cpu-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    metadata(path, "cpu_bench (cuda-lab/diag/cpu_bench.cpp) built by Apple clang -O2; core 'any' = default QoS, "
                   "'E' = taskpolicy -b (background QoS, efficiency cores only); mutate/count are per-frame sums "
                   "over rounds (medians). Checksums equal the PC diag-cpu rows.")
    print(f"written {path.relative_to(ROOT)}")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("cpu", "all"):
        cpu()
    else:
        sys.exit(f"unknown step '{step}' (metal-lab has: cpu, all)")
