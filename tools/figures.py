#!/usr/bin/env python3
"""Draw the README / docs figures from the raw results of both labs (standard library only).

  python3 tools/figures.py      (or: make figures)

Reads the newest CSV per (lab, preset, wait mode) from metal-lab/results and cuda-lab/results
(never the -cpu-msvc reference runs or results/archive). Repeated runs of that newest file's
batch (same binary, frames, warmup and GPU/driver line in the JSON) are merged row by row: the
median of every timing column, checksums required equal. Writes:

  docs/figures/crossover.svg   who wins, M1 vs RTX 3090, by how much of the state the CPU touches
  docs/figures/gpureads.svg    data rewritten every frame, read N times by the GPU: in place vs copy
  docs/figures/blockfill.svg   copy the whole 64 KiB block or only the exact ranges
  docs/figures/tracking.svg    cost of dirty-page tracking with 1-8 CPU writer threads
  docs/figures/data.md         the numbers behind every figure, with the source files

Colours: blue = Apple M1, orange = PC with RTX 3090; solid / dashed tell two variants of one
machine apart. Every series is also labelled in text, so colour never carries identity alone.
"""
import csv
import json
import math
import re
import statistics
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
STAMP = re.compile(r"-(\d{8}-\d{6})\.csv$")

# Reference palette (dataviz skill): categorical slots 1 and 2, light and dark steps.
STYLE = """
.bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.grid{stroke:#e4e3df}.axis{stroke:#b9b8b2}.tie{stroke:#52514e}.ink{stroke:#0b0b0b}.inkf{fill:#0b0b0b}
.m1{stroke:#2a78d6}.pc{stroke:#eb6834}.m1f{fill:#2a78d6}.pcf{fill:#eb6834}.m1r{fill:#2a78d6;opacity:.08}.pcr{fill:#eb6834;opacity:.08}
@media (prefers-color-scheme: dark){
.bg{fill:#1a1a19}.t1{fill:#ffffff}.t2{fill:#c3c2b7}.grid{stroke:#383835}.axis{stroke:#5d5c57}.tie{stroke:#c3c2b7}.ink{stroke:#ffffff}.inkf{fill:#ffffff}
.m1{stroke:#3987e5}.pc{stroke:#d95926}.m1f{fill:#3987e5}.pcf{fill:#d95926}.m1r{fill:#3987e5;opacity:.16}.pcr{fill:#d95926;opacity:.16}}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;font-size:12px}
.title{font-size:13px;font-weight:600}.small{font-size:11px}
"""


# Timing and count columns merged by median across repeated runs; all other columns must match.
NUMERIC = ("frame_ms_med", "frame_ms_p95", "fps", "cpu_ms", "track_ms", "encode_ms", "wait_ms", "gpu_ms",
           "up_mb", "down_mb", "copy_cmds", "faults")


# Raw files kept in the repository (never edited) but left out of every figure and tally, with why.
EXCLUDED = {
    "cuda-lab/results/crossover-20261204-183454.csv":
        "one row (C dual full, dirty 0.5, readback 0.25) ended in a wrong state; not reproduced in 60 reruns "
        "(docs/work/findings_0412_1855.md); replaced by crossover-20261204-185303",
    # d3d12-lab phase 2: the first ab, rounds and state ran while a game (idle, at its menu) held the GPU
    # (docs/work/findings_0712_1900.md); each was run again with the GPU idle.
    "d3d12-lab/results/ab-20261207-155238.csv": "a game held the GPU during the run; replaced by ab-20261207-172843",
    "d3d12-lab/results/rounds-20261207-155438.csv": "a game held the GPU during the run; replaced by rounds-20261207-181909",
    "d3d12-lab/results/state-20261207-160203.csv": "a game held the GPU during the run; replaced by state-20261207-173801",
    "d3d12-lab/results/rounds-20261207-173044.csv":
        "one row (D zerocopy, 32 MB, 8 rounds) ended in a wrong state; not reproduced in 60 reruns of that row "
        "(docs/work/findings_0712_1900.md, verdict 6); replaced by rounds-20261207-181909",
}


def gpu_identity(gpu):
    """The PC's GPU line is nvidia-smi CSV (header + values). Its *.current fields (the PCIe link
    generation, which drops to 1-2 while the card idles) change between runs of one batch, so only
    the fixed fields (name, driver, bus, memory) identify the setup."""
    if not isinstance(gpu, str) or "\n" not in gpu:
        return gpu
    header, values = gpu.strip().splitlines()[:2]
    return {h.strip(): v.strip() for h, v in zip(header.split(","), values.split(",")) if ".current" not in h}


def batch_id(csv_path):
    """Files measured by the same build under the same settings: binary hash, frames, warmup, the
    M1's power source and, on the PC, the GPU/driver line without its *.current fields. Files without a JSON never join a batch."""
    meta_path = csv_path.with_suffix(".json")
    if not meta_path.exists():
        return None
    m = json.loads(meta_path.read_text())
    # The M1's power source too: a battery run never joins an AC batch.
    power = (m.get("power") or {}).get("source")
    return json.dumps([m.get("binary_sha256") or m.get("binaries_sha256"), m.get("frames"), m.get("warmup"),
                       gpu_identity(m.get("gpu")), power], sort_keys=True)


def merge_runs(runs, names):
    """Row-by-row median of repeated runs of one preset (same rows in the same order)."""
    if len(runs) == 1:
        return runs[0]
    merged = []
    for rows in zip(*runs):
        first = rows[0]
        for r in rows[1:]:
            same = {k: v for k, v in r.items() if k not in NUMERIC}
            if same != {k: v for k, v in first.items() if k not in NUMERIC}:
                raise SystemExit(f"repeated runs differ outside the timing columns: {', '.join(names)}")
        out = dict(first)
        for k in NUMERIC:
            if k in first:
                out[k] = repr(statistics.median(float(r[k]) for r in rows))
        merged.append(out)
    if any(len(r) != len(runs[0]) for r in runs):
        raise SystemExit(f"repeated runs have different row counts: {', '.join(names)}")
    return merged


def newest(lab, preset, wait="block"):
    tag = f"{preset}-wait-spin-" if wait == "spin" else f"{preset}-"
    files = []
    for f in (ROOT / lab / "results").glob(f"{preset}-*.csv"):
        name = f.name
        if "-cpu-msvc" in name or not STAMP.search(name) or f.relative_to(ROOT).as_posix() in EXCLUDED:
            continue
        if wait == "spin" and not name.startswith(f"{preset}-wait-spin-"):
            continue
        if wait == "block" and (not name.startswith(tag) or "-wait-spin-" in name):
            continue
        rest = name[len(f"{preset}-"):]
        if wait == "block" and not re.match(r"\d{8}-\d{6}\.csv$", rest):
            continue
        files.append(f)
    if not files:
        return None, []
    files.sort(key=lambda p: STAMP.search(p.name).group(1))
    f = files[-1]
    bid = batch_id(f)
    batch = [g for g in files if bid is not None and batch_id(g) == bid] or [f]
    # POSIX form, so data.md does not depend on the OS that drew the figures.
    names = [PurePosixPath(g.relative_to(ROOT).as_posix()) for g in batch]
    rows = merge_runs([list(csv.DictReader(g.open())) for g in batch], [str(n) for n in names])
    label = str(names[0]) if len(names) == 1 else f"median of {len(names)} runs: " + ", ".join(f"{n}" for n in names)
    return label, rows


def num(r, k):
    return float(r[k])


# Columns that define a workload; rows of the two labs are compared only when all shared ones match.
WORKLOAD = ("state_mb", "rounds", "work", "dirty", "span", "readback", "page", "dispatches", "frames",
            "gpu_reads", "threads", "inflight")


def verify_join(m1, pc, what):
    """Before drawing M1 against PC: every workload both labs ran must end in the same state."""
    # Only columns both files have: an older file lacks the columns added later (gpu_reads,
    # threads, inflight), and a key built per file would then never match.
    cols = [c for c in WORKLOAD if m1 and pc and c in m1[0] and c in pc[0]]

    def by_workload(rows):
        out = {}
        for r in rows:
            k = tuple(float(r[c]) for c in cols if r[c] not in ("", None))
            out.setdefault(k, set()).add(r["checksum"])
        return out
    a, b = by_workload(m1), by_workload(pc)
    shared = [k for k in a if k in b]
    if not shared:
        raise SystemExit(f"{what}: no workload in common between the M1 and PC files")
    bad = [k for k in shared if len(a[k] | b[k]) != 1]
    if bad:
        raise SystemExit(f"{what}: checksums differ between labs (or within one) for {len(bad)} workloads, e.g. {bad[0]}")


# ---- SVG drawing -------------------------------------------------------------

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Scale:
    def __init__(self, lo, hi, a, b, log=False):
        self.lo, self.hi, self.a, self.b, self.log = lo, hi, a, b, log

    def __call__(self, v):
        f = (lambda x: math.log(x)) if self.log else (lambda x: x)
        return self.a + (f(v) - f(self.lo)) / (f(self.hi) - f(self.lo)) * (self.b - self.a)


def nice_ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def fmt(v):
    return f"{v:g}"


def panel(x0, y0, w, h, title, series, xs, ys, xlabel, ylabel, xticks, yticks, tie=None, notes=(), label_ends=True, ylabel_dx=44):
    """One plot area. series: [(label, cls, dashed, [(x, y), ...])]."""
    parts = [f'<text class="t1 title" x="{x0}" y="{y0 - 10}">{esc(title)}</text>']
    for t, lab in yticks:
        y = ys(t)
        parts.append(f'<line class="grid" x1="{x0}" x2="{x0 + w}" y1="{y:.1f}" y2="{y:.1f}" stroke-width="1"/>')
        parts.append(f'<text class="t2 small" x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end">{esc(lab)}</text>')
    for t, lab in xticks:
        x = xs(t)
        parts.append(f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{y0 + h}" y2="{y0 + h + 4}" stroke-width="1"/>')
        parts.append(f'<text class="t2 small" x="{x:.1f}" y="{y0 + h + 17}" text-anchor="middle">{esc(lab)}</text>')
    parts.append(f'<line class="axis" x1="{x0}" x2="{x0 + w}" y1="{y0 + h}" y2="{y0 + h}" stroke-width="1"/>')
    parts.append(f'<text class="t2 small" x="{x0 + w / 2}" y="{y0 + h + 34}" text-anchor="middle">{esc(xlabel)}</text>')
    parts.append(f'<text class="t2 small" transform="translate({x0 - ylabel_dx},{y0 + h / 2}) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>')
    if tie is not None:
        y = ys(tie[0])
        parts.append(f'<line class="tie" x1="{x0}" x2="{x0 + w}" y1="{y:.1f}" y2="{y:.1f}" stroke-width="1.5" stroke-dasharray="1 3"/>')
        parts.append(f'<text class="t2 small" x="{x0 + w - 4}" y="{y - 5:.1f}" text-anchor="end">{esc(tie[1])}</text>')
    for (x, y, text, anchor) in notes:
        parts.append(f'<text class="t2 small" x="{x}" y="{y}" text-anchor="{anchor}">{esc(text)}</text>')
    ends = []
    for label, cls, dashed, pts in series:
        if not pts:
            continue
        pts = sorted(pts)
        d = " ".join(f"{'M' if i == 0 else 'L'}{xs(x):.1f},{ys(y):.1f}" for i, (x, y) in enumerate(pts))
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        parts.append(f'<path class="{cls}" d="{d}" fill="none" stroke-width="2"{dash} stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y in pts:
            parts.append(f'<circle class="{cls}f" cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="4" stroke="none"><title>{esc(label)}: {fmt(round(y, 3))}</title></circle>')
        ends.append([ys(pts[-1][1]), xs(pts[-1][0]), label, cls])
    if label_ends:
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
        for y, x, label, cls in ends:
            parts.append(f'<text class="t1 small" x="{x + 8:.1f}" y="{y + 4:.1f}">{esc(label)}</text>')
    return "\n".join(parts)


def legend(x, y, items):
    parts, cx = [], x
    for label, cls, dashed in items:
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        parts.append(f'<line class="{cls}" x1="{cx}" x2="{cx + 26}" y1="{y - 4}" y2="{y - 4}" stroke-width="2"{dash}/>')
        parts.append(f'<text class="t1 small" x="{cx + 32}" y="{y}">{esc(label)}</text>')
        cx += 40 + 6.2 * len(label)
    return "\n".join(parts)


def svg(w, h, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-labelledby="t d"><title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>'
            f'<style>{STYLE}</style>\n<rect class="bg" width="{w}" height="{h}" rx="8"/>\n{body}\n</svg>\n')


# ---- figures -------------------------------------------------------------------

def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fig_crossover(md):
    """Speed ratio PC / M1 per crossover row: above 1 the M1 is faster, below 1 the PC."""
    panels, sources = [], []
    for wait, title in [("block", "CPU sleeps while it waits (like the emulator)"),
                        ("spin", "CPU spins while it waits (like a game's render thread)")]:
        fm, m1 = newest("metal-lab", "crossover", wait)
        fp, pc = newest("cuda-lab", "crossover", wait)
        verify_join(m1, pc, f"crossover {wait}")
        sources += [str(fm), str(fp)]
        def by(rows, label):
            return {(num(r, "dirty"), num(r, "readback")): num(r, "frame_ms_med") for r in rows if r["label"] == label}
        a, cs, cf = by(m1, "A uma"), by(pc, "C dual spans"), by(pc, "C dual full")
        keys = sorted(a, key=lambda k: (k[0] + k[1], k[0]))
        panels.append((title, [(k[0] + k[1], cf[k] / a[k]) for k in keys if k in cf],
                       [(k[0] + k[1], cs[k] / a[k]) for k in keys if k in cs]))
        md.append(f"### Crossover, `--wait {wait}`\n\nSources: `{fm}`, `{fp}`. Frame time, ms (32 MB state, 8 CPU-GPU "
                  "exchanges per frame); ratio = PC / M1, above 1 the M1 is faster.\n")
        md.append(table(["dirty", "readback", "M1 shared", "PC mirrors all", "ratio", "PC copies changes", "ratio"],
                        [(k[0], k[1], a[k], cf.get(k, "-"), round(cf[k] / a[k], 2) if k in cf else "-",
                          cs.get(k, "-"), round(cs[k] / a[k], 2) if k in cs else "-") for k in keys]) + "\n")
    W, H, pw, ph = 1080, 420, 400, 290
    ys = Scale(0.18, 5.0, 70 + ph, 70, log=True)
    yt = [(0.25, "PC 4x faster"), (0.5, "PC 2x faster"), (1, "same speed"), (2, "M1 2x faster"), (4, "M1 4x faster")]
    xt = [(t, f"{int(t * 100)}%") for t in (0, 0.5, 1.0, 1.5)]
    body = ['<circle class="inkf" cx="76" cy="26" r="4"/><text class="t1 small" x="86" y="30">PC copies the whole state both ways</text>',
            '<circle class="ink" cx="406" cy="26" r="4" fill="none" stroke-width="1.5"/><text class="t1 small" x="416" y="30">PC copies only the changed ranges</text>']
    for i, (title, mirror, changed) in enumerate(panels):
        x0 = 100 + i * 520
        xs = Scale(0, 1.6, x0, x0 + pw)
        y1 = ys(1)
        body.append(f'<rect class="m1r" x="{x0}" y="70" width="{pw}" height="{y1 - 70:.1f}"/>')
        body.append(f'<rect class="pcr" x="{x0}" y="{y1:.1f}" width="{pw}" height="{70 + ph - y1:.1f}"/>')
        body.append(f'<text class="t2 small" x="{x0 + 8}" y="86">M1 faster</text>')
        body.append(f'<text class="t2 small" x="{x0 + pw - 8}" y="{70 + ph - 8}" text-anchor="end">PC faster</text>')
        body.append(panel(x0, 70, pw, ph, title, [], xs, ys, "share of the state the CPU writes + reads per exchange",
                          "", xt, yt, tie=(1, ""), label_ends=False))
        for x, y in mirror:
            body.append(f'<circle class="inkf" cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="4.5"><title>mirrors: PC / M1 = {y:.2f}</title></circle>')
        for x, y in changed:
            body.append(f'<circle class="ink" cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="4.5" fill="none" stroke-width="1.5"><title>copies changes: PC / M1 = {y:.2f}</title></circle>')
    return svg(W, H, "Who wins: Apple M1 vs RTX 3090",
               "PC frame time divided by M1 frame time against the share of the state the CPU touches per exchange. "
               "When the PC copies the whole state both ways, the M1 is faster or level in every row; when it copies "
               "only the changed ranges, the PC is faster while the CPU touches little.",
               "\n".join(body)), sources


def fig_gpureads(md):
    fm, m1 = newest("metal-lab", "gpureads")
    fp, pc = newest("cuda-lab", "gpureads")
    if m1 and pc:
        verify_join(m1, pc, "gpureads")
    sizes = sorted({num(r, "state_mb") for r in m1})
    W, H, pw, ph = 980, 390, 190, 240
    body = [legend(70, 30, [("M1, GPU reads the CPU's memory in place", "m1", False), ("M1, copy first", "m1", True)]
                   + ([("PC, zero-copy over PCIe", "pc", False), ("PC, copy to VRAM first", "pc", True)] if pc else []))]
    md.append(f"### GPU reads per frame\n\nSources: `{fm}`" + (f", `{fp}`" if pc else " (PC run pending)") +
              ". Frame time, ms; one CPU-GPU exchange per frame, the whole state rewritten by the CPU.\n")
    rows_md = []
    for i, mb in enumerate(sizes):
        def by(rows, label):
            return {int(r["gpu_reads"]): num(r, "frame_ms_med") for r in rows if r["label"] == label and num(r, "state_mb") == mb}
        a, b = by(m1, "A uma"), by(m1, "B dual spans")
        d, c = (by(pc, "D zerocopy"), by(pc, "C dual spans")) if pc else ({}, {})
        series = [("M1 in place", "m1", False, list(a.items())), ("M1 copy", "m1", True, list(b.items()))]
        if pc:
            series += [("PC zero-copy", "pc", False, list(d.items())), ("PC copy", "pc", True, list(c.items()))]
        ymax = max(y for *_, pts in series for _, y in pts)
        x0 = 70 + i * 232
        xs = Scale(1, 32, x0, x0 + pw, log=True)
        ys = Scale(0, ymax * 1.08, 70 + ph, 70)
        panel_body = panel(x0, 70, pw, ph, f"{mb:g} MB state", series, xs, ys, "GPU reads per frame",
                           "frame time, ms" if i == 0 else "", [(n, str(n)) for n in (1, 2, 4, 8, 16, 32)],
                           [(t, fmt(t)) for t in nice_ticks(0, ymax * 1.08, 4)], label_ends=False)
        body.append(panel_body)
        for n in sorted(a):
            rows_md.append((f"{mb:g}", n, a[n], b.get(n, "-"), d.get(n, "-") if pc else "-", c.get(n, "-") if pc else "-"))
    if not pc:
        body.append(f'<text class="t2 small" x="70" y="{H - 12}">PC panels follow when the RTX 3090 run of this preset is in cuda-lab/results.</text>')
    md.append(table(["state MB", "GPU reads", "M1 in place", "M1 copy", "PC zero-copy", "PC copy"], rows_md) + "\n")
    return svg(W, H, "Read in place or copy first",
               "Frame time against the number of GPU reads per frame of data the CPU rewrites every frame. Reading in place "
               "wins at one read; copying first wins after a few reads, even on the M1's unified memory.",
               "\n".join(body)), [str(fm)] + ([str(fp)] if pc else [])


def fig_blockfill(md):
    fm, m1 = newest("metal-lab", "blockfill")
    fp, pc = newest("cuda-lab", "blockfill")
    if m1 and pc:
        verify_join(m1, pc, "blockfill")
    def ratio(rows, spans_label, pages_label, span):
        s = {num(r, "dirty"): num(r, "frame_ms_med") for r in rows if r["label"] == spans_label and r["span"] == span}
        p = {num(r, "dirty"): num(r, "frame_ms_med") for r in rows if r["label"] == pages_label and r["span"] == span}
        return {k: p[k] / s[k] for k in s if k in p}
    series, md_rows = [], {}
    for lab, rows, sl, pl, cls, name in [("M1", m1, "B spans dl-full", "B pages 64K", "m1", "M1"),
                                         ("PC", pc, "C spans dl-full", "C pages 64K", "pc", "PC")]:
        if not rows:
            continue
        for span, dashed, sname in [("256", False, "256 B writes"), ("4096", True, "4 KiB writes")]:
            r = ratio(rows, sl, pl, span)
            series.append((f"{name}, {sname}", cls, dashed, list(r.items())))
            for k, v in r.items():
                md_rows.setdefault((span, k), {})[name] = round(v, 2)
    W, H, pw, ph = 980, 400, 640, 280
    xs = Scale(0.01, 0.9, 120, 120 + pw, log=True)
    ys = Scale(0.06, 2.0, 70 + ph, 70, log=True)
    yt = [(t, l) for t, l in [(0.1, "10x faster"), (0.25, "4x faster"), (0.5, "2x faster"), (1, "same"), (2, "2x slower")]]
    xt = [(t, f"{t * 100:g}%") for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.9)]
    body = [legend(120, 30, [("M1", "m1", False), ("PC", "pc", False), ("256 B writes", "ink", False), ("4 KiB writes", "ink", True)])]
    body.append(panel(120, 70, pw, ph, "Whole 64 KiB blocks vs one copy call per changed range", series, xs, ys,
                      "CPU writes per exchange, share of the state (repeats included)", "whole-block copy vs exact ranges", xt, yt,
                      tie=(1, "break-even"),
                      notes=[(120 + pw - 4, 70 + ph - 8, "below the line: copy the whole block", "end"),
                             (120 + pw - 4, 86, "above: copy only the changed ranges", "end")], ylabel_dx=84))
    md.append(f"### Whole block vs exact ranges\n\nSources: `{fm}`" + (f", `{fp}`" if pc else "") +
              ". Frame time of whole-block copies divided by exact-range copies with one copy call per range "
              "(< 1: whole block wins). Writes land on random slots with repeats, so the share of bytes that change "
              "is about 1 - e^-x of the nominal share x: 59% at 0.9.\n")
    md.append(table(["write size", "writes, share of state", "M1", "PC"],
                    [("256 B" if s == "256" else "4 KiB", f"{k * 100:g}%", v.get("M1", "-"), v.get("PC", "-"))
                     for (s, k), v in sorted(md_rows.items(), key=lambda x: (int(x[0][0]), x[0][1]))]) + "\n")
    return svg(W, H, "Copy the whole block or only what changed",
               "Ratio of whole-block to exact-range copy time against the CPU's writes per exchange, with one copy call "
               "per range. With small writes the whole block wins at any fill; with 4 KiB writes the break-even is "
               "around 5-10%, on both machines. One gather kernel per exchange instead reverses this (docs/summary.md).",
               "\n".join(body)), [str(fm)] + ([str(fp)] if pc else [])


def fig_tracking(md):
    fm, m1 = newest("metal-lab", "tracking")
    fp, pc = newest("cuda-lab", "tracking")
    if m1 and pc:
        verify_join(m1, pc, "tracking")
    def overhead(rows, tracked, soft, span, dirty):
        cpu = {}
        for r in rows:
            if r["span"] == span and abs(num(r, "dirty") - dirty) < 1e-9:
                cpu[(r["label"], int(r["threads"]))] = num(r, "cpu_ms")
        return {t: cpu[(tracked, t)] - cpu[(soft, t)] for (l, t) in cpu if l == tracked and (soft, t) in cpu}
    W, H, pw, ph = 1080, 400, 360, 270
    body = [legend(70, 30, [("M1, write faults (mprotect)", "m1", False), ("PC, write faults (VirtualProtect)", "pc", False),
                            ("PC, GetWriteWatch", "pc", True)])]
    md.append(f"### Dirty-page tracking with N writer threads\n\nSources: `{fm}`" + (f", `{fp}`" if pc else "") +
              ". Extra CPU time per frame for finding the written pages (tracked minus untracked), ms; 64 MB state, 64 KiB blocks.\n")
    rows_md = []
    for i, (span, dirty, title) in enumerate([("256", 0.02, "small scattered writes (256 B, 2% of the state)"),
                                              ("4096", 0.2, "larger writes (4 KiB, 20% of the state)")]):
        m = overhead(m1, "B pages mprotect", "B pages soft", span, dirty)
        v = overhead(pc, "C pages mprotect", "C pages soft", span, dirty) if pc else {}
        w = overhead(pc, "C pages writewatch", "C pages soft", span, dirty) if pc else {}
        series = [("M1 faults", "m1", False, list(m.items())), ("PC faults", "pc", False, list(v.items())),
                  ("PC write watch", "pc", True, list(w.items()))]
        ymax = max(y for *_, pts in series for _, y in pts)
        x0 = 70 + i * 490
        xs = Scale(1, 8, x0, x0 + pw, log=True)
        ys = Scale(0, ymax * 1.08, 70 + ph, 70)
        body.append(panel(x0, 70, pw, ph, title, series, xs, ys, "CPU writer threads", "tracking cost, ms per frame",
                          [(t, str(t)) for t in (1, 2, 4, 8)], [(t, fmt(t)) for t in nice_ticks(0, ymax * 1.08)],
                          label_ends=True))
        for t in sorted(m):
            rows_md.append((f"{span} B", f"{dirty * 100:g}%", t, round(m[t], 2), round(v[t], 2) if t in v else "-",
                            round(w[t], 2) if t in w else "-"))
    md.append(table(["writes", "dirty", "threads", "M1 faults", "PC faults", "PC write watch"], rows_md) + "\n")
    return svg(W, H, "Finding what the CPU wrote, with several writer threads",
               "Tracking cost against writer threads. Write-fault tracking stops scaling at 2-4 threads on both machines "
               "and gets worse at 8; Windows GetWriteWatch keeps scaling and is the cheapest.",
               "\n".join(body)), [str(fm)] + ([str(fp)] if pc else [])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Figure data", "",
          "Generated by `tools/figures.py` (`make figures`) from the newest result file of each lab, preset and wait mode. "
          "Do not edit by hand.", ""]
    for name, fn in [("crossover", fig_crossover), ("gpureads", fig_gpureads), ("blockfill", fig_blockfill), ("tracking", fig_tracking)]:
        text, sources = fn(md)
        (OUT / f"{name}.svg").write_text(text, newline="\n")
        print(f"written docs/figures/{name}.svg  <- {', '.join(sources)}")
    (OUT / "data.md").write_text("\n".join(md) + "\n", newline="\n")
    print("written docs/figures/data.md")


if __name__ == "__main__":
    main()
