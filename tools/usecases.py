#!/usr/bin/env python3
"""Named workloads both labs run with one command: make usecase USECASE=<name>.

The workload flags are the same in both labs. Each lab runs the path its memory
model forces for that question, so the rows are not a preset grid and `make figures`
does not read them. A use case is one demonstration, not a new way to copy.
"""
import csv
import sys
import time
from pathlib import Path

# Headline row of the README, also the blockfill row at span 256 / dirty 0.9:
# 32 MB, 256-byte writes covering 90% of the slots, 4 exchanges, and on a discrete
# GPU the whole state comes back. Unified memory writes the one buffer in place.
# A discrete GPU that copies each dirty range pays one copy command per range
# (about 1.26e5 per frame). Preset "gather" batches those ranges into one kernel;
# that path is faster on the RTX 3090 than uma is on the M1, so it is not this
# use case. Numbers: metal-lab/results/blockfill-20261203-235928.csv (M1 uma 38 ms,
# 0 copies) and docs/work/findings_0412_1620.md (3090 spans 287 ms, then 259 ms).
SCATTERED_WORKLOAD = [
    "--state-mb", "32",
    "--rounds", "4",
    "--page", "65536",
    "--readback", "0",
    "--span", "256",
    "--dirty", "0.9",
]

USECASES = {
    "scattered": {
        "summary": (
            "32 MB, 256-byte writes covering 90% of the slots, 4 exchanges per frame. "
            "On UMA the CPU writes the buffer the GPU reads. "
            "Without UMA each dirty range is its own copy, and the whole state comes back."
        ),
        "workload": SCATTERED_WORKLOAD,
        "paths": {
            "metal": [("uma", ["--variant", "uma"])],
            "cuda": [("dual spans", ["--variant", "dual", "--upload", "spans", "--download", "full"])],
        },
        "note": {
            "metal": (
                "This machine shares one buffer, so the CPU write is already the GPU's input "
                "and copy_cmds stays 0.\n"
                "cuda-lab runs these same flags as one copy command per dirty range "
                "(--variant dual --upload spans --download full). "
                "On the RTX 3090 that path took 287 ms a frame, then 259 ms after the range list "
                "got cheaper, because the calls still dominate "
                "(docs/work/findings_0412_1620.md).\n"
                "Preset gather batches the same ranges into one kernel. That is a different "
                "question: there the 3090 is faster than this machine. This use case does not run it."
            ),
            "cuda": (
                "This machine has no shared buffer. Each dirty range is one cudaMemcpyAsync "
                "into VRAM, and the whole state is copied back.\n"
                "metal-lab runs these same flags on one shared buffer (--variant uma) and does "
                "not copy. The M1 measured 38.1 ms on that path "
                "(metal-lab/results/blockfill-20261203-235928.csv, label 'A uma', span 256, dirty 0.9).\n"
                "Preset gather batches these ranges into one kernel and is not this use case."
            ),
        },
    },
}


def execute(name, lab, frames, warmup, wait, results, run, write_meta, extra_tag=""):
    """Run one use case. `run` is the lab's hmab driver, `write_meta(csv_path)` its JSON writer.

    Returns the CSV path. `extra_tag` is appended to the file name (cuda-lab: '-cpu-msvc').
    """
    spec = USECASES.get(name)
    if spec is None:
        sys.exit(f"unknown usecase {name!r}, choose from: {', '.join(USECASES)}")
    paths = spec["paths"].get(lab)
    if not paths:
        sys.exit(f"usecase {name!r} has no path for lab {lab!r}")
    results = Path(results)
    results.mkdir(exist_ok=True)
    tag = "" if wait == "block" else f"-wait-{wait}"
    path = results / f"usecase-{name}{tag}{extra_tag}-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    common = ["--frames", str(frames), "--warmup", str(warmup), "--wait", wait]
    print(f"usecase {name}: {spec['summary']}", flush=True)
    rows = []
    for label, flags in paths:
        args = spec["workload"] + flags
        print(f"  {label}: {' '.join(args)}", flush=True)
        row = {"label": label, **run(args + common)}
        rows.append(row)
        print(
            f"  {label:16} {float(row['frame_ms_med']):8.3f} ms"
            f"   copy_cmds {float(row['copy_cmds']):.0f}"
            f"   up {float(row['up_mb']):.3f} MB   down {float(row['down_mb']):.3f} MB"
            f"   checksum {row['checksum']}",
            flush=True,
        )
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write_meta(path)
    print(spec["note"][lab], flush=True)
    return path
