#!/usr/bin/env python3
"""Step 0a diagnosis for metal-lab (standard library only).

  diag.py cpu    CPU phase alone: Apple clang build of ../cuda-lab/diag/cpu_bench.cpp,
                 --impl ref|hoisted, default QoS vs background QoS (E-cores only)
                 -> results/diag-cpu-<stamp>.csv + .json
  diag.py phase  step 0b: the same CPU code around idle gaps, shared buffers and GPU work
                 (diag/cpu_phase.mm, one variable per mode) -> results/diag-phase-<stamp>.csv + .json
  diag.py all    cpu + phase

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
PHASE_EXE = ROOT / "build" / "diag" / "cpu_phase"
HMAB = ROOT / "build" / "hmab"
METALLIB = ROOT / "build" / "hmab.metallib"
SOURCES = [REPO / "cuda-lab" / "diag" / "cpu_bench.cpp", ROOT / "diag" / "cpu_phase.mm",
           ROOT / "src" / "main.mm", REPO / "common" / "hmab_spec.h"]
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


def power():
    """Power source and Low Power Mode; Apple Silicon may clock differently on battery."""
    batt = run(["pmset", "-g", "batt"]).splitlines()
    source = batt[0].split("'")[1] if "'" in batt[0] else batt[0]
    charge = next((w.rstrip(";") for line in batt[1:] for w in line.split() if w.endswith("%;")), "")
    low = next((line.split()[1] for line in run(["pmset", "-g"]).splitlines() if line.split()[:1] == ["lowpowermode"]), "?")
    return {"source": source, "charge": charge, "lowpowermode": low}


def power_label(pw):
    return f"{'ac' if pw['source'].startswith('AC') else 'battery'}{'-lowpower' if pw['lowpowermode'] == '1' else ''}"


def metadata(path, preset, note, pw):
    """Environment next to the CSV: public release numbers only, no device identifiers."""
    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "preset": preset,
        "power": pw,
        "frames": FRAMES,
        "warmup": WARMUP,
        "platform": f"macOS {platform.mac_ver()[0]} ({tool(['sw_vers', '-buildVersion'])})",
        "chip": tool(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cores": f"{tool(['sysctl', '-n', 'hw.perflevel0.physicalcpu'])} performance + "
                 f"{tool(['sysctl', '-n', 'hw.perflevel1.physicalcpu'])} efficiency",
        "xcode": " ".join(run(["xcodebuild", "-version"]).split()),
        "compiler": tool(["clang++", "--version"]),
        "python": platform.python_version(),
        "binaries_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (EXE, PHASE_EXE, HMAB, METALLIB) if p.is_file()},
        "sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
        "note": note,
    }
    with path.with_suffix(".json").open("w", newline="\n") as f:
        f.write(json.dumps(meta, indent=2) + "\n")


def write(kind, rows, note, pw):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"diag-{kind}-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    metadata(path, f"diag-{kind}", note, pw)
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


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step not in ("cpu", "phase", "all"):
        sys.exit(f"unknown step '{step}' (metal-lab has: cpu, phase, all)")
    if step in ("cpu", "all"):
        cpu()
    if step in ("phase", "all"):
        phase()
