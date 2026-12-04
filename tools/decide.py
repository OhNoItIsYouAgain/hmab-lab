#!/usr/bin/env python3
"""Check a decision rule for the PC (discrete GPU) against every PC result (standard library only).

  python3 tools/decide.py      (or: make decide)

The presets were measured with different sets of strategies, so no single grid compares them all.
This script joins the newest batch of every cuda-lab preset (same selection as tools/figures.py)
on the workload, per wait mode: rows of different presets with the same workload columns are one
workload, and their checksums must match. A strategy measured in two files gets the median of
both. Each workload then holds every strategy measured for it anywhere.

It then applies the rule written down in docs/decision-map.md and reports, per scenario, how often
the rule's choice is within 10% of the fastest strategy measured for that workload (the tie rule of
tools/tally.py), how often it loses, and how often the choice was never measured.

Scenarios:
  known     the CPU knows the ranges it wrote; synchronous exchanges (inflight 0);
  inflight  the same, but the CPU may decide on results N rounds old (only workloads measured with N > 0);
  unknown   the CPU does not know what it wrote and does not track it: only C full and D zero-copy.
The rule is fitted to these same results, so a hit rate here is a summary, not a prediction.
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import newest  # noqa: E402

LAB = "cuda-lab"
PRESETS = ["ab", "rounds", "state", "recomp", "dispatches", "crossover", "latency", "blockfill", "tracking",
           "gpureads", "gather", "inflight", "inflight-wide"]
WORKLOAD = ("state_mb", "rounds", "work", "dirty", "span", "readback", "dispatches", "frames", "threads", "gpu_reads")
TIE = 1.10
DISPATCH_HEAVY = 4000   # unknown writes: from here on the GPU's passes favour VRAM over host memory


def strategy(r):
    v = r["variant"]
    if v == "gpu":
        return None  # E moves the CPU work to the GPU: a different schedule, not a transfer strategy
    if v == "zerocopy":
        return "D zero-copy"
    up, down = r["upload"], r["download"]
    if up == "pages":
        return f"C pages {r['track']}"
    if up == "full":
        return "C full"
    return f"C {up}/{down}"


def workload(r):
    def val(k):
        x = r.get(k, "")
        return float(x) if x not in ("", None) else 1.0  # threads and gpu_reads default to 1 in older files
    return tuple(val(k) for k in WORKLOAD)


def describe(w):
    d = dict(zip(WORKLOAD, w))
    s = f"{d['state_mb']:g} MB, {d['rounds']:g} rounds, dirty {d['dirty']:g}, span {d['span']:g}, readback {d['readback']:g}"
    if d["dispatches"] != 1:
        s += f", {d['dispatches']:g} dispatches"
    if d["gpu_reads"] != 1:
        s += f", {d['gpu_reads']:g} GPU reads"
    if d["threads"] != 1:
        s += f", {d['threads']:g} threads"
    return s


def load(wait):
    """workload -> {(strategy, inflight): [ms, ...]}, plus the source of every workload and the files used."""
    table, sources, files = {}, {}, []
    checks = {}
    for p in PRESETS:
        label, rows = newest(LAB, p, wait)
        if not rows:
            continue
        files.append(f"- {p}: `{label}`")
        for r in rows:
            w, n = workload(r), int(float(r.get("inflight") or 0))
            # Rounds in flight change the state (decisions use older results), so checksums are per N.
            checks.setdefault((w, n), set()).add(r["checksum"])
            s = strategy(r)
            if s is None:
                continue
            table.setdefault(w, {}).setdefault((s, n), []).append(float(r["frame_ms_med"]))
            sources.setdefault(w, set()).add(p)
    bad = [k for k, c in checks.items() if len(c) != 1]
    if bad:
        raise SystemExit(f"{wait}: checksums differ across presets for {len(bad)} workloads, e.g. {describe(bad[0][0])} N={bad[0][1]}")
    return {w: {k: statistics.median(v) for k, v in s.items()} for w, s in table.items()}, sources, files


def gather_choice(s, n):
    """The rule's copy path: exact ranges by one gather kernel; download only what the CPU reads if measured."""
    for name in ("C gather/readback", "C gather/full"):
        if (name, n) in s:
            return (name, n)
    return ("C gather/readback", n)


def rule(w, s, scenario):
    d = dict(zip(WORKLOAD, w))
    if scenario == "known":
        return gather_choice(s, 0)
    if scenario == "inflight":
        return gather_choice(s, 4)
    # unknown: no list of writes, so a full copy or reading host memory in place
    if d["gpu_reads"] == 1 and d["dispatches"] < DISPATCH_HEAVY:
        return ("D zero-copy", 0)
    return ("C full", 0)


def eligible(s, scenario):
    if scenario == "known":
        return {k: v for k, v in s.items() if k[1] == 0}
    if scenario == "inflight":
        return dict(s)
    return {k: v for k, v in s.items() if k[1] == 0 and k[0] in ("C full", "D zero-copy")}


def name(k):
    return k[0] + (f" N={k[1]}" if k[1] else "")


def evaluate(wait, table, sources):
    out = []
    for scenario in ("known", "inflight", "unknown"):
        hits, misses, unmeasured, solo = [], [], [], 0
        for w, s in sorted(table.items()):
            if scenario == "inflight" and not any(n for _, n in s):
                continue
            e = eligible(s, scenario)
            if len(e) < 2:
                solo += 1
                continue
            pick = rule(w, s, scenario)
            best = min(e, key=e.get)
            if pick not in e:
                unmeasured.append((w, best, e))
                continue
            ratio = e[pick] / e[best]
            (hits if ratio <= TIE else misses).append((w, pick, best, ratio, e))
        out.append(f"\n### {wait} wait, scenario `{scenario}`\n")
        n = len(hits) + len(misses)
        out.append(f"Rule's choice measured in {n} workloads: within 10% of the fastest in **{len(hits)}**, "
                   f"slower in **{len(misses)}**. Choice not measured: {len(unmeasured)} workloads. "
                   f"Fewer than two eligible strategies: {solo}.\n")
        if hits:
            worst = max(hits, key=lambda h: h[3])
            out.append(f"- Largest gap among the hits: {worst[3]:.2f}x ({describe(worst[0])}; fastest {name(worst[2])}).")
        for w, pick, best, ratio, e in misses:
            out.append(f"- Miss: {describe(w)}: {name(pick)} {e[pick]:.2f} ms, fastest {name(best)} {e[best]:.2f} ms "
                       f"({ratio:.2f}x); presets {', '.join(sorted(sources[w]))}.")
        if unmeasured:
            by = {}
            for w, best, e in unmeasured:
                key = ", ".join(sorted(sources[w]))
                by.setdefault(key, []).append(best)
            for key, bests in sorted(by.items()):
                counts = {}
                for b in bests:
                    counts[name(b)] = counts.get(name(b), 0) + 1
                out.append(f"- Not measured ({key}): {len(bests)} workloads; fastest measured there: "
                           + ", ".join(f"{k} in {v}" for k, v in sorted(counts.items())) + ".")
    return out


def coverage(wait, table, sources):
    out = [f"\n### {wait} wait: which strategies each preset's workloads were measured with (after the join)\n",
           "| presets of the workload | workloads | strategies measured |", "|---|---:|---|"]
    by = {}
    for w, s in table.items():
        key = ", ".join(sorted(sources[w]))
        by.setdefault(key, [0, set()])
        by[key][0] += 1
        by[key][1] |= {name(k) if k[1] == 0 else f"{k[0]} N>0" for k in s}
    for key, (n, strats) in sorted(by.items()):
        out.append(f"| {key} | {n} | {', '.join(sorted(strats))} |")
    return out


def trackers(table):
    """Finding the written pages when the CPU does not know them (tracking preset, block wait)."""
    ww, mp, soft = [], [], []
    for w, s in table.items():
        if ("C pages writewatch", 0) in s and ("C pages mprotect", 0) in s:
            ww.append(s[("C pages mprotect", 0)] / s[("C pages writewatch", 0)])
            soft.append(s[("C pages writewatch", 0)] / s[("C pages soft", 0)])
            mp.append(s[("C pages mprotect", 0)] / s[("C pages soft", 0)])
    if not ww:
        return []
    return ["\n### Tracking unknown writes (block wait)\n",
            f"In {len(ww)} workloads: `GetWriteWatch` faster than write faults in {sum(r > 1 for r in ww)} "
            f"(mprotect / writewatch {min(ww):.2f}-{max(ww):.2f}x). Against the known list (soft): "
            f"writewatch {min(soft):.2f}-{max(soft):.2f}x, mprotect {min(mp):.2f}-{max(mp):.2f}x of the frame."]


def main():
    lines = ["# Decision rule against the PC results", "",
             "Generated by `make decide` (tools/decide.py). Rule and reading: docs/decision-map.md."]
    files_all = []
    for wait in ("block", "spin"):
        table, sources, files = load(wait)
        files_all.append(f"\n{wait} wait:\n" + "\n".join(files))
        lines += evaluate(wait, table, sources)
        lines += coverage(wait, table, sources)
        if wait == "block":
            lines += trackers(table)
    lines.append("\n### Sources")
    lines += files_all
    print("\n".join(lines))


if __name__ == "__main__":
    main()
