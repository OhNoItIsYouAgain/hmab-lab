#!/usr/bin/env python3
"""Count the M1-against-PC comparisons behind the README's headline (standard library only).

  python3 tools/tally.py      (or: make tally)

For every Metal A (shared memory) row of crossover and rounds (blocking and spinning wait), ab,
recomp and dispatches, it finds the PC rows with the same workload and wait mode. Their final
checksums must match. It then compares A's median frame time with three PC choices:
  1. C full (a full copy both ways),
  2. the faster of C full and D (zero-copy): no knowledge of what changed,
  3. the fastest C or D row of any copy policy.
A win needs the slower frame to exceed 1.10 x the faster one; anything closer is a tie.
Files are chosen like tools/figures.py: the newest batch per lab, preset and wait mode, with
repeated runs of one batch merged by median.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import newest  # noqa: E402

PRESETS = [("crossover", "block"), ("crossover", "spin"), ("rounds", "block"), ("rounds", "spin"),
           ("ab", "block"), ("recomp", "block"), ("dispatches", "block")]
KEY = ("state_mb", "rounds", "work", "dirty", "span", "readback", "page", "dispatches", "frames")
CHOICES = ["C full", "faster of C full and D", "fastest C or D"]
TIE = 1.10


def score(m1, pc):
    if pc > TIE * m1:
        return 0  # M1 faster
    if m1 > TIE * pc:
        return 2  # PC faster
    return 1


def main():
    totals = {c: [0, 0, 0] for c in CHOICES}
    print("| preset | wait | rows | " + " | ".join(f"{c}: M1 / tie / PC" for c in CHOICES) + " |")
    print("|---|---|---:|" + "---|" * len(CHOICES))
    sources = []
    for preset, wait in PRESETS:
        fm, m1 = newest("metal-lab", preset, wait)
        fp, pc = newest("cuda-lab", preset, wait)
        if not m1 or not pc:
            print(f"| {preset} | {wait} | missing | " + " | ".join("-" for _ in CHOICES) + " |")
            continue
        sources.append(f"- {preset} ({wait}): M1 `{fm}`; PC `{fp}`")
        counts = {c: [0, 0, 0] for c in CHOICES}
        n = 0
        for a in (r for r in m1 if r["variant"] == "uma"):
            rows = [r for r in pc if all(float(r[k]) == float(a[k]) for k in KEY)]
            if not rows:
                continue
            bad = [r["label"] for r in rows if r["checksum"] != a["checksum"]]
            if bad:
                raise SystemExit(f"{preset} {wait}: checksum differs from the M1 for {bad} at {[a[k] for k in KEY]}")
            t = lambda r: float(r["frame_ms_med"])  # noqa: E731
            full = [t(r) for r in rows if r["variant"] == "dual" and r["upload"] == "full"]
            zero = [t(r) for r in rows if r["variant"] == "zerocopy"]
            every = [t(r) for r in rows if r["variant"] in ("dual", "zerocopy")]
            if not full:
                continue
            n += 1
            m = float(a["frame_ms_med"])
            for c, v in zip(CHOICES, (min(full), min(full + zero), min(every))):
                s = score(m, v)
                counts[c][s] += 1
                totals[c][s] += 1
        print(f"| {preset} | {wait} | {n} | " + " | ".join("{} / {} / {}".format(*counts[c]) for c in CHOICES) + " |")
    print(f"| **all** | | {sum(totals[CHOICES[0]])} | " + " | ".join("**{} / {} / {}**".format(*totals[c]) for c in CHOICES) + " |")
    print("\nSources:\n" + "\n".join(sources))


if __name__ == "__main__":
    main()
