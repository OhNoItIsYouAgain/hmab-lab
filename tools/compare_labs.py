#!/usr/bin/env python3
"""Compare two PC labs on the same presets (standard library only); default vulkan-lab against cuda-lab.

  python3 tools/compare_labs.py [PRESET ...] [--wait block|spin] [--lab LAB --against LAB]
  (or: make compare [COMPARE="crossover rounds"] [WAIT=spin] [COMPARE_LAB=d3d12-lab COMPARE_AGAINST=vulkan-lab])

The PC labs (cuda-lab, vulkan-lab, d3d12-lab) share the CPU phase, so a row differs only in the GPU API. For each
preset this takes the newest batch of each lab (tools/figures.py: newest, repeated runs merged by
median, excluded files skipped), joins the rows on the workload and the label, and prints:
  - per workload: the frame time of every label in both labs, lab / against, the fastest
    transfer strategy in each lab (E gpu left out: it moves the CPU work, not the data), the
    ratio of the two fastest, and whether all rows of the workload in both labs end in one checksum;
  - per label: the range and median of lab / against.
With no PRESET, every preset that both labs have results for.
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import newest, WORKLOAD  # noqa: E402

PRESETS = ["ab", "rounds", "state", "recomp", "dispatches", "crossover", "latency", "blockfill", "tracking",
           "gpureads", "gather", "inflight", "inflight-wide", "rebar", "rebar-threads"]
SHORT = {"vulkan-lab": ("vulkan", "vk"), "cuda-lab": ("cuda", "cu"), "d3d12-lab": ("d3d12", "dx")}


def compare(preset, wait, first="vulkan-lab", second="cuda-lab"):
    # vk / cu name the two sides (first / second) after the original pair.
    vk_label, vk = newest(first, preset, wait)
    cu_label, cu = newest(second, preset, wait)
    if not vk or not cu:
        return False
    (n1, a1), (n2, a2) = SHORT[first], SHORT[second]
    width = max(len(first), len(second)) + 1
    print(f"## {preset}, wait {wait}\n\n{first + ':':{width}} {vk_label}\n{second + ':':{width}} {cu_label}\n")
    # Only columns both files have: older cuda-lab files lack the columns added later (inflight, ...).
    cols = [k for k in WORKLOAD if k in vk[0] and k in cu[0]]

    def key(r):
        return tuple(r[k] for k in cols)

    cu_rows = {(key(r), r["label"]): r for r in cu}
    workloads = {}
    for r in vk:
        workloads.setdefault(key(r), []).append(r)
    labels = list(dict.fromkeys(r["label"] for r in vk))
    ratios = {lab: [] for lab in labels}
    varying = [k for k in cols if len({r[k] for r in vk}) > 1]
    print(" | ".join(varying + [f"{lab} {a1} / {a2}" for lab in labels] + [f"best {a1}", f"best {a2}", f"best {a1} / best {a2}", "one checksum"]))
    agree = same_best = n = 0
    best_ratios = []
    for w, rows in workloads.items():
        cells, sums, best = [], set(), {}
        for lab in labels:
            r = next((x for x in rows if x["label"] == lab), None)
            c = cu_rows.get((w, lab))
            if r is None:
                cells.append("-")
                continue
            sums.add(r["checksum"])
            if c is None:
                cells.append(f"{float(r['frame_ms_med']):.2f} / -")
                continue
            sums.add(c["checksum"])
            ratio = float(r["frame_ms_med"]) / float(c["frame_ms_med"])
            ratios[lab].append(ratio)
            cells.append(f"{float(r['frame_ms_med']):.2f} / {float(c['frame_ms_med']):.2f} ({ratio:.2f})")
            if r["variant"] != "gpu":
                best.setdefault("vk", []).append((float(r["frame_ms_med"]), lab))
                best.setdefault("cu", []).append((float(c["frame_ms_med"]), lab))
        bvk = min(best["vk"])[1] if best.get("vk") else "-"
        bcu = min(best["cu"])[1] if best.get("cu") else "-"
        bratio = "-"
        if best.get("vk") and best.get("cu"):
            best_ratios.append(min(best["vk"])[0] / min(best["cu"])[0])
            bratio = f"{best_ratios[-1]:.2f}"
        n += 1
        agree += len(sums) == 1
        same_best += bvk == bcu
        print(" | ".join([dict(zip(cols, w))[k] for k in varying] + cells + [bvk, bcu, bratio, "yes" if len(sums) == 1 else "NO"]))
    print(f"\none checksum in {agree} of {n} workloads; same fastest strategy in {same_best} of {n}")
    if best_ratios:
        print(f"  {'best of each lab':18} {n1} / {n2} {min(best_ratios):.2f}-{max(best_ratios):.2f}, "
              f"median {statistics.median(best_ratios):.2f} ({len(best_ratios)} workloads)")
    for lab, v in ratios.items():
        if v:
            print(f"  {lab:18} {n1} / {n2} {min(v):.2f}-{max(v):.2f}, median {statistics.median(v):.2f} ({len(v)} rows)")
    print()
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("presets", nargs="*", choices=PRESETS + [[]], metavar="PRESET")
    parser.add_argument("--wait", choices=["block", "spin"], default="block")
    parser.add_argument("--lab", choices=list(SHORT), default="vulkan-lab")
    parser.add_argument("--against", choices=list(SHORT), default="cuda-lab")
    args = parser.parse_args()
    if args.lab == args.against:
        parser.error("--lab and --against must differ")
    found = [p for p in (args.presets or PRESETS) if compare(p, args.wait, args.lab, args.against)]
    if not found:
        sys.exit("no preset with results in both labs")
