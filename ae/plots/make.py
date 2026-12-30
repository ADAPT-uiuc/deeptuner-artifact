"""Draw the paper's four data plots and write its two result tables, from files.

usage: python ae/plots/make.py --numbers NUMBERS.tsv [--figure-data DIR] [--out OUTDIR] [--systems a,b] [--strict]

NUMBERS.tsv  what ae/compare.py writes (ae/out/MODE/numbers.tsv) or ae/expected/numbers.tsv
DIR          values.tsv and tpugraphs_sweep.tsv, which the figures need beyond NUMBERS.tsv (default
             ae/expected/figures; columns in ae/plots/README.md)
OUTDIR       gets <figure>.pdf and .png, tables.md and figures.json (default ae/out/figures)

A figure, panel or table cell whose inputs are missing is left out and named in figures.json; the exit status
is 0, or 1 with --strict. A file that does not follow its schema stops the run with status 2.
"""
import argparse
import csv
import json
import math
import os
import sys
import zlib

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator  # noqa: E402

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(AE, "lib"))
import halide_rows  # noqa: E402

SYSTEMS = {"waco-spmm": ("WACO", "SpMM"), "waco-sddmm": ("WACO", "SDDMM"),
           "sparsetir-spmm": ("SparseTIR", "SpMM"), "sparsetir-sddmm": ("SparseTIR", "SDDMM"),
           "tpugraphs": ("TPUGraphs", "Tile"), "halide": ("Halide", "Image Pipelines")}
ARMS = ("DT-I", "DT-U")
KS = (1, 5, 10)
EVIDENCE = ("measured", "modelled", "replay", "estimated", "paper")
SOLID = ("measured", "replay")
RQ3_HOLLOW = {("baseline", "collect_h"), ("waco-sddmm", "DT-U", "collect_h")}
RQ3_ITALIC = {("baseline", "collect_h")}
NUMBERS_EVIDENCE = {"WACO": "measured", "Halide": "measured", "TPUGraphs": "replay"}

WIDTH = 235.2       # points: the paper's column
PNG_DPI = 200
INK, AXIS, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"
BLUE, GREEN, ORANGE = "#2a78d6", "#1baf7a", "#eb6834"
ARM_COLOUR = {"DT-I": BLUE, "DT-U": GREEN, "baseline": ORANGE}
DASH = (0, (4, 3))

RC = {"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavusans", "text.usetex": False,
      "pdf.fonttype": 42, "font.size": 6.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": AXIS,
      "axes.linewidth": 0.7, "axes.titlesize": 7.0, "axes.labelsize": 7.0, "axes.axisbelow": True,
      "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
      "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
      "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.size": 2.0, "xtick.minor.width": 0.6,
      "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 6.0}

VALUES_COLS = ["id", "value", "evidence", "source"]
SWEEP_COLS = ["selector", "k_explore", "k_exploit", "mini_epochs", "top10_err", "top10_speedup", "reading",
              "reference", "evidence", "source"]
SWEEP_PARAMS = (("k_explore", "Exploration $k_r$"), ("k_exploit", "Exploitation $k_e$"),
                ("mini_epochs", "Mini-epochs $m$"))


class BadInput(Exception):
    """A file that does not follow its schema."""


def read_tsv(path, columns):
    with open(path, newline="") as f:
        reader = csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t")
        rows = list(reader)
    missing = [c for c in columns if c not in (reader.fieldnames or [])]
    if missing:
        raise BadInput(f"{path}: no column {', '.join(missing)}")
    return rows


def number(text, what):
    try:
        v = float(text)
    except (TypeError, ValueError):
        raise BadInput(f"{what}: {text!r} is not a number") from None
    if not math.isfinite(v):
        raise BadInput(f"{what}: {text!r} is not finite")
    return v


def known_evidence(text, what):
    if text not in EVIDENCE:
        raise BadInput(f"{what}: evidence {text!r} is not one of {', '.join(EVIDENCE)}")
    return text


def read_values(numbers, figure_data):
    """id -> row. A value NUMBERS.tsv holds is taken from it; values.tsv gives the rest, each with its evidence."""
    values = {}
    path = os.path.join(figure_data, "values.tsv")
    if os.path.isfile(path):
        for r in read_tsv(path, VALUES_COLS):
            if r["id"] in values:
                raise BadInput(f"{path}: {r['id']} is given twice")
            values[r["id"]] = {"id": r["id"], "value": number(r["value"], f"{path}: {r['id']}"),
                               "evidence": known_evidence(r["evidence"], f"{path}: {r['id']}"),
                               "source": r["source"], "file": path}
    seen = set()
    for r in read_tsv(numbers, ["id", "value"]):
        if r["id"] in seen:
            raise BadInput(f"{numbers}: {r['id']} is given twice")
        seen.add(r["id"])
        row = {"id": r["id"], "value": number(r["value"], f"{numbers}: {r['id']}"), "file": numbers}
        kind = SYSTEMS.get(r["id"].split(".")[0], ("",))[0]
        if kind in NUMBERS_EVIDENCE:
            row["evidence"] = NUMBERS_EVIDENCE[kind]
        for col in ("n", "ci95_lo", "ci95_hi", "filled"):
            if r.get(col) not in (None, ""):
                row[col] = number(r[col], f"{numbers}: {r['id']} {col}")
        values[r["id"]] = row
    return values


def read_sweep(figure_data):
    """tpugraphs_sweep.tsv: one row per sweep setting and selector, and the reference's row. None: no such file."""
    path = os.path.join(figure_data, "tpugraphs_sweep.tsv")
    if not os.path.isfile(path):
        return None
    settings, reference = [], []
    for i, r in enumerate(read_tsv(path, SWEEP_COLS)):
        what = f"{path}: row {i + 1}"
        row = {"selector": r["selector"], "reading": r["reading"], "reference": r["reference"],
               "evidence": known_evidence(r["evidence"], what), "source": r["source"], "file": path,
               "top10_err": number(r["top10_err"], f"{what} top10_err"),
               "top10_speedup": number(r["top10_speedup"], f"{what} top10_speedup") if r["top10_speedup"] else None}
        if r["selector"] == "reference":
            reference.append(row)
            continue
        if r["selector"] not in ("hnsw", "greedy"):
            raise BadInput(f"{what}: selector {r['selector']!r} is not hnsw, greedy or reference")
        for p, _ in SWEEP_PARAMS:
            if not r[p].isdigit():
                raise BadInput(f"{what}: {p} {r[p]!r} is not a whole number")
            row[p] = int(r[p])
        settings.append(row)
    keys = [(r["selector"],) + tuple(r[p] for p, _ in SWEEP_PARAMS) for r in settings]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        raise BadInput(f"{path}: more than one row for {twice[0]}; a file holds one reading of the sweep")
    for col, rows in (("reading", settings), ("reference", settings + reference)):
        found = sorted({r[col] for r in rows})
        if len(found) > 1:
            raise BadInput(f"{path}: {len(found)} values of {col} ({', '.join(found)}); a file holds one")
    if len(reference) > 1:
        raise BadInput(f"{path}: {len(reference)} rows with selector reference")
    return {"path": path, "settings": settings, "reference": reference[0] if reference else None}


class Reader:
    """One figure's view of the values: what it read, what it did not find, what it left out."""

    def __init__(self, values):
        self.values, self.used, self.absent, self.why = values, [], [], []

    def get(self, qid, optional=False):
        row = self.values.get(qid)
        if row is None:
            if optional:
                self.absent.append(qid)
            return None
        if row not in self.used:
            self.used.append(row)
        return row

    def need(self, system, ids):
        """The rows of `ids`, or None with the system named as left out."""
        rows = {i: self.get(i) for i in ids}
        missing = [i for i in ids if rows[i] is None]
        if missing:
            self.why.append(f"{system} left out: no {', '.join(missing)}")
            return None
        return rows

    def report(self, drawn, complete):
        status = "skipped" if not drawn else "drawn" if complete and not self.why else "partial"
        doc = {"status": status, "why": self.why, "inputs": self.used}
        if self.absent:
            doc["optional_inputs_absent"] = self.absent
        return doc


def new_figure(height):
    fig = Figure(figsize=(WIDTH / 72, height / 72))
    FigureCanvasAgg(fig)
    return fig


def axes_at(fig, left, top, width, height, grid):
    """Axes placed in points from the figure's top-left corner, with the paper's left and bottom spines."""
    w, h = fig.get_figwidth() * 72, fig.get_figheight() * 72
    ax = fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=grid)
    ax.tick_params(which="minor", color="black")
    return ax


def ylabel_at(ax, text, right, **kw):
    """The y label with its right edge `right` points from the figure's left edge, whatever the tick labels' width."""
    box = ax.get_position()
    ax.set_ylabel(text, **kw)
    ax.yaxis.set_label_coords((right / WIDTH - box.x0) / box.width, 0.5)


def log_x(ax):
    """A log x axis with a tick at every decade, however narrow the axes."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(numticks=12))
    ax.xaxis.set_minor_locator(LogLocator(subs=range(2, 10), numticks=12))


def mark(ax, x, y, shape, colour, filled=True, size=5.0, **kw):
    ax.plot([x], [y], shape, ms=size, mew=1.4, mec=colour, mfc=colour if filled else "white",
            ls="none", clip_on=False, **kw)


def label(ax, text, xy, offset, ha, va="center", size=6.0, **kw):
    return ax.annotate(text, xy, xytext=offset, textcoords="offset points", ha=ha, va=va, fontsize=size,
                       annotation_clip=False, **kw)


def bottom_legend(fig, handles, **kw):
    h = fig.get_figheight() * 72
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.72 / h), ncol=len(handles),
               borderaxespad=0, **kw)


def marker_handle(text, shape, colour, filled=True, size=5.0, width=1.3, **kw):
    return Line2D([], [], marker=shape, ms=size, mew=width, mec=colour, mfc=colour if filled else "white",
                  label=text, **{"ls": "none", **kw})


def fit_log_x(fig, ax, lo, hi):
    """Limits of a log axis, widened until every label on it lies between the left spine and the figure's edge."""
    for _ in range(4):
        ax.set_xlim(lo, hi)
        fig.canvas.draw()
        boxes = [t.get_window_extent() for t in ax.texts]
        left = ax.bbox.x0 + 2 * fig.dpi / 72 - min(b.x0 for b in boxes)
        right = max(b.x1 for b in boxes) - (fig.bbox.x1 - fig.dpi / 72)
        if left <= 0 and right <= 0:
            break
        decade = ax.bbox.width / math.log10(hi / lo)
        lo, hi = lo / 10 ** (1.2 * max(left, 0) / decade), hi * 10 ** (1.2 * max(right, 0) / decade)


def hide_cut_tick_labels(fig):
    """A tick label that would run off the figure is not printed; its tick stays."""
    fig.canvas.draw()
    for ax in fig.axes:
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            box = t.get_window_extent()
            if t.get_text() and (box.x0 < fig.bbox.x0 or box.x1 > fig.bbox.x1):
                t.set_visible(False)


def padded(values, below, above, least):
    """Axis limits around `values`, padded by shares of their range."""
    lo, hi = min(values), max(values)
    span = max(hi - lo, least)
    return lo - below * span, hi + above * span


def step_formatter(axis):
    """Tick labels with the decimals of the tick step, so 0.02 and 1.005 both print in full."""
    def fmt(v, _):
        ticks = axis.get_majorticklocs()
        step = ticks[1] - ticks[0] if len(ticks) > 1 else 1.0
        return f"{v:.{max(0, int(math.ceil(-math.log10(step) - 1e-9)))}f}"
    return FuncFormatter(fmt)


def hours_text(v):
    """Hours as the cost figure prints them: 3,816, 96, 18.7, 0.25."""
    if v >= 99.95:
        return f"{v:,.0f}"
    if v >= 0.995:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.2f}"


def joined(texts, sep):
    """The distinct texts in order, joined."""
    return sep.join(dict.fromkeys(texts))


def waco_rq1(values, systems):
    """Top-10 speedup over the baseline against labels collected, a panel per WACO kernel."""
    rd = Reader(values)
    panels = {}
    for s in ("waco-spmm", "waco-sddmm"):
        if s in systems:
            ids = [f"{s}.{arm}.{q}" for arm in ARMS for q in ("labels", "over_baseline.top10")]
            rows = rd.need(s, ids + [f"{s}.baseline.labels"])
            if rows:
                panels[s] = rows
    if not panels:
        return None, rd.report(False, False)
    points = {s: {arm: (r[f"{s}.{arm}.labels"]["value"], r[f"{s}.{arm}.over_baseline.top10"]["value"])
                  for arm in ARMS} for s, r in panels.items()}
    for s, r in panels.items():
        # the baseline over itself
        points[s]["baseline"] = (r[f"{s}.baseline.labels"]["value"], 1.0)
    xs = [x for p in points.values() for x, _ in p.values()]
    ys = [y for p in points.values() for _, y in p.values()]
    fig = new_figure(162.08)
    shapes = {"DT-I": "o", "DT-U": "^", "baseline": "s"}
    for s, left in zip(panels, (32.0, 137.5)):
        ax = axes_at(fig, left, 8.4, 84.93, 108.13, "y")
        log_x(ax)
        ax.set_xlim(min(xs) / 13, max(xs) * 3)
        ax.set_ylim(*padded(ys, 0.18, 0.14, 0.05))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        ax.set_title(SYSTEMS[s][1], fontsize=7.5, pad=2.0)
        if left > 100:
            ax.tick_params(labelleft=False)
        else:
            ylabel_at(ax, "Top-10 Geomean Speedup", 7.5)
        for arm, (x, y) in points[s].items():
            mark(ax, x, y, shapes[arm], ARM_COLOUR[arm], size=5.5, zorder=3)
        text = {arm: f"{y:.2f}$\\times$" for arm, (_, y) in points[s].items()}
        label(ax, text["DT-I"], points[s]["DT-I"], (-7, 0), "right")
        label(ax, text["baseline"], points[s]["baseline"], (7, 0), "left")
        (ux, uy), (ix, iy) = (ax.transData.transform(points[s][arm]) * 72 / fig.dpi for arm in ("DT-U", "DT-I"))
        if abs(ix - ux) < 13 and 0 < iy - uy < 17:
            label(ax, text["DT-U"], points[s]["DT-U"], (0, -7), "center", "top")
        else:
            label(ax, text["DT-U"], points[s]["DT-U"], (0, 7), "center", "bottom")
    fig.text(0.5, 1 - 140.85 / 162.08, "Data Collected", ha="center", va="baseline", fontsize=7.0)
    line = dict(ls="-", lw=1.4, size=4.5, width=1.2)
    bottom_legend(fig, [marker_handle("DeepTuner-I", "o", BLUE, color=BLUE, **line),
                        marker_handle("DeepTuner-U", "^", GREEN, color=GREEN, **line),
                        marker_handle("WACO", "s", ORANGE, color=ORANGE, **line)],
                  fontsize=6.3, handlelength=1.6, handletextpad=0.5, columnspacing=1.1)
    return fig, rd.report(True, set(panels) == {"waco-spmm", "waco-sddmm"} & set(systems))


def waco_rq3(values, systems):
    """Hours per stage on a log axis: DeepTuner's arms against the baseline, a marker shape per kernel."""
    rd = Reader(values)
    stages = (("Collection", "collect_h"), ("Training", "train_h"), ("Tuning", "tune_h"))
    shapes = {"waco-spmm": "o", "waco-sddmm": "D"}
    got = {}
    for s in shapes:
        if s in systems:
            rows = rd.need(s, [f"{s}.{arm}.{q}" for _, q in stages for arm in ("DT-I", "baseline")])
            if rows:
                got[s] = rows
                for _, q in stages:
                    got[s][f"{s}.DT-U.{q}"] = rd.get(f"{s}.DT-U.{q}", optional=True)
    if not got:
        return None, rd.report(False, False)
    every = [r["value"] for rows in got.values() for r in rows.values() if r]
    fig = new_figure(158.01)
    ax = axes_at(fig, 40.0, 0.7, 194.43, 114.23, "x")
    log_x(ax)
    ax.set_ylim(-0.6, len(stages) - 0.4)
    ax.set_yticks(list(range(len(stages) - 1, -1, -1)), [name for name, _ in stages])
    ax.set_xlabel("Development Cost (hours)")
    for y, (_, q) in zip(range(len(stages) - 1, -1, -1), stages):
        dt = [(s, arm, got[s][f"{s}.{arm}.{q}"]) for s in got for arm in ARMS if got[s][f"{s}.{arm}.{q}"]]
        base = [(s, got[s][f"{s}.baseline.{q}"]) for s in got]
        first = {s: hours_text(got[s][f"{s}.DT-I.{q}"]["value"]) for s in got}
        same = all(hours_text(r["value"]) == first[s] for s, r in base)
        if not same:
            ends = [r["value"] for _, _, r in dt] + [r["value"] for _, r in base]
            ax.plot([min(ends), max(ends)], [y, y], color=GRID, lw=2.4, solid_capstyle="butt", zorder=1)
            ratios = sorted(r["value"] / got[s][f"{s}.DT-I.{q}"]["value"] for s, r in base)
            ratio = joined([f"{v:.0f}" if v >= 9.95 else f"{v:.1f}" for v in ratios], "\N{EN DASH}")
            label(ax, ratio + "$\\times$", (math.sqrt(min(ends) * max(ends)), y), (0, 4.8), "center", "bottom",
                  5.8, color=AXIS)
        for v in dict.fromkeys(r["value"] for _, r in base):
            mark(ax, v, y, "s", ORANGE, ("baseline", q) not in RQ3_HOLLOW, 5.5, zorder=2)
        for s, arm, r in dt:
            mark(ax, r["value"], y, shapes[s], ARM_COLOUR[arm], (s, arm, q) not in RQ3_HOLLOW, zorder=3)
        dt_xs = sorted((r["value"], shapes[s]) for s, _, r in dt)
        base_xs = sorted(r["value"] for _, r in base)
        right = base_xs[-1] >= dt_xs[-1][0]
        italic = "italic" if ("baseline", q) in RQ3_ITALIC else "normal"
        base_text = joined([hours_text(r["value"]) for _, r in base], " / ")
        if same:
            x, shape = dt_xs[-1]
            label(ax, base_text + ", both", (x, y), (8 if shape == "D" else 6, 0), "left", fontstyle=italic)
            continue
        dt_text = joined([hours_text(r["value"]) for _, _, r in dt], " / ") if len(dt) <= 2 else \
            joined([hours_text(dt_xs[0][0]), hours_text(dt_xs[-1][0])], "\N{EN DASH}")
        x, shape = dt_xs[0] if right else dt_xs[-1]
        gap = (8 if shape == "D" else 6) * (-1 if right else 1)
        label(ax, dt_text, (x, y), (gap, 0), "right" if right else "left")
        label(ax, base_text, (base_xs[-1] if right else base_xs[0], y), (6 if right else -6, 0),
              "left" if right else "right", fontstyle=italic)
    fit_log_x(fig, ax, min(every) / 5.5, max(every) * 4.5)
    drawn_arms = [arm for arm in ARMS if any(got[s][f"{s}.{arm}.{q}"] for s in got for _, q in stages)]
    names = {"DT-I": "DeepTuner-I", "DT-U": "DeepTuner-U"}
    handles = [marker_handle(names[arm], "o", ARM_COLOUR[arm]) for arm in drawn_arms]
    handles.append(marker_handle("WACO", "s", ORANGE, False))
    handles += [marker_handle(SYSTEMS[s][1], shapes[s], AXIS) for s in got]
    bottom_legend(fig, handles, fontsize=6.3, handlelength=1.0, handletextpad=0.4, columnspacing=1.0)
    return fig, rd.report(True, set(got) == set(shapes) & set(systems))


def sweep_rows(sweep, rd):
    """The sweep's rows for a TPUGraphs figure, or None with the reason noted."""
    if sweep is None:
        rd.why.append("no tpugraphs_sweep.tsv in the figure data")
    elif sweep["reference"] is None:
        rd.why.append(f"{sweep['path']}: no row with selector reference")
    elif not sweep["settings"]:
        rd.why.append(f"{sweep['path']}: no setting rows")
    else:
        rd.used.extend([sweep["reference"]] + sweep["settings"])
        return sweep["settings"], sweep["reference"]
    return None


def dots(ax, xs, ys, colour, size, alpha):
    """Sweep settings: small filled dots."""
    ax.scatter(xs, ys, s=size ** 2, alpha=alpha, zorder=3, facecolors=colour, edgecolors="none", linewidths=0)


def tpugraphs_ablation(sweep, systems):
    """HNSW against greedy for the same sweep setting: Top-10 error, and Top-10 speedup over the reference."""
    rd = Reader({})
    rows = sweep_rows(sweep, rd) if "tpugraphs" in systems else None
    if rows is None:
        return None, rd.report(False, False)
    settings, reference = rows
    by = {s: {tuple(r[p] for p, _ in SWEEP_PARAMS): r for r in settings if r["selector"] == s}
          for s in ("hnsw", "greedy")}
    pairs = [(by["greedy"][k], by["hnsw"][k]) for k in sorted(set(by["hnsw"]) & set(by["greedy"]))]
    alone = sorted(set(by["hnsw"]) ^ set(by["greedy"]))
    if alone:
        rd.why.append(f"{len(alone)} settings left out: they have one selector's row only (first: {alone[0]})")
    if not pairs:
        return None, rd.report(False, False)
    fig = new_figure(134.71)
    panels = (("top10_err", "Top-10 Error", 29.5), ("top10_speedup", "Top-10 Speedup (rel.)", 148.2))
    drawn = 0
    for col, title, left in panels:
        if reference[col] is None or any(g[col] is None or h[col] is None for g, h in pairs):
            rd.why.append(f"panel {title!r} left out: {sweep['path']} has rows without {col}")
            continue
        drawn += 1
        ax = axes_at(fig, left, 9.0, 84.62, 84.62, "both")
        lim = padded([r[col] for pair in pairs for r in pair] + [reference[col]], 0.1, 0.1, 1e-9)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
            axis.set_major_formatter(step_formatter(axis))
        ax.tick_params(labelsize=5.6)
        ax.plot(lim, lim, color=AXIS, lw=0.7, ls=DASH, zorder=2)
        dots(ax, [g[col] for g, _ in pairs], [h[col] for _, h in pairs], BLUE, 3.0, 0.85)
        ax.plot([reference[col]], [reference[col]], "s", ms=5.0, mew=1.3, mec=ORANGE, mfc="white", zorder=4)
        ax.set_title(title, pad=3.0)
        ax.set_xlabel("Greedy Top-$k$", fontsize=6.5)
        if left < 100:
            ylabel_at(ax, "HNSW", 7.0, fontsize=6.5)
    if not drawn:
        return None, rd.report(False, False)
    bottom_legend(fig, [marker_handle("Parameter Setting", "o", BLUE, size=3.4, width=0),
                        marker_handle("Full Dataset", "s", ORANGE, False, 4.2, 1.2),
                        Line2D([], [], color=AXIS, lw=0.7, ls=DASH, label="Equal")],
                  handlelength=1.4, handletextpad=0.4, columnspacing=1.0)
    return fig, rd.report(True, drawn == len(panels))


def tpugraphs_sensitivity(sweep, systems):
    """Top-10 error of every sweep setting, grouped by one parameter's value a panel, a selector a column."""
    rd = Reader({})
    rows = sweep_rows(sweep, rd) if "tpugraphs" in systems else None
    if rows is None:
        return None, rd.report(False, False)
    settings, reference = rows
    fig = new_figure(137.82)
    ylim = padded([r["top10_err"] for r in settings] + [reference["top10_err"]], 0.1, 0.1, 1e-9)
    side = {"hnsw": (-0.17, BLUE), "greedy": (0.17, GREEN)}
    for (param, title), left in zip(SWEEP_PARAMS, (36.1, 105.1, 174.0)):
        ax = axes_at(fig, left, 9.7, 60.46, 98.7, "y")
        levels = sorted({r[param] for r in settings})
        ax.set_xlim(-0.55, len(levels) - 0.45)
        ax.set_xticks(list(range(len(levels))), [str(v) for v in levels])
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(step_formatter(ax.yaxis))
        ax.set_title(title, pad=3.0)
        if left > 100:
            ax.tick_params(labelleft=False)
        else:
            ylabel_at(ax, "Top-10 Error", 7.5)
        ax.axhline(reference["top10_err"], color=ORANGE, lw=0.8, ls=DASH, zorder=2)
        for i, level in enumerate(levels):
            for selector, (shift, colour) in side.items():
                group = [r for r in settings if r[param] == level and r["selector"] == selector]
                if not group:
                    continue
                spread = [zlib.crc32("{}:{}:{k_explore}:{k_exploit}:{mini_epochs}".format(param, selector, **r)
                                     .encode()) / 2 ** 32 for r in group]
                dots(ax, [i + shift + 0.17 * (u - 0.5) for u in spread], [r["top10_err"] for r in group], colour,
                     2.2, 0.8)
                mean = sum(r["top10_err"] for r in group) / len(group)
                ax.plot([i + shift - 0.14, i + shift + 0.14], [mean, mean], color=INK, lw=1.0, zorder=4)
    bottom_legend(fig, [marker_handle("HNSW", "o", BLUE, size=3.0, width=0),
                        marker_handle("Greedy Top-$k$", "o", GREEN, size=3.0, width=0),
                        Line2D([], [], color=INK, lw=1.0, label="Mean"),
                        Line2D([], [], color=ORANGE, lw=0.8, ls=DASH, label="Full Dataset")],
                  handlelength=1.4, handletextpad=0.4, columnspacing=0.9)
    return fig, rd.report(True, True)


def digits3(v):
    """Three significant digits, as the paper's tables print shares and hours."""
    return f"{v:.0f}" if abs(v) >= 99.95 else f"{v:.1f}" if abs(v) >= 9.995 else f"{v:.2f}"


def interval(row):
    return f"[{row['ci95_lo']:.2f}, {row['ci95_hi']:.2f}]" if "ci95_lo" in row and "ci95_hi" in row else ""


def count(row, key="n"):
    return f"{row[key]:.0f}" if row and key in row else ""


def hours_cell(rd, name, arm):
    """Development hours with their share: e2e_h, else total_h, else collection plus training."""
    total = rd.get(f"{name}.{arm}.e2e_h", optional=True) or rd.get(f"{name}.{arm}.total_h", optional=True)
    parts = [rd.get(f"{name}.{arm}.{q}", optional=True) for q in ("collect_h", "train_h")]
    rows = [total] if total else parts if all(parts) else []
    if not rows:
        return None
    cell = digits3(sum(r["value"] for r in rows)) + " h"
    share = rd.get(f"{name}.{arm}.hours_share_pct", optional=True)
    if share:
        cell += f" ({digits3(share['value'])}%)"
    other = sorted({r["evidence"] for r in rows + ([share] if share else []) if r.get("evidence") not in SOLID
                    and r.get("evidence")})
    return cell + (f" *{', '.join(other)}*" if other else "")


NOTES = {
    "WACO": "WACO: timed on a CPU. An input where no pick ran counts 1.0. Hours are collection, training and the "
            "test pass's tuning, as the paper's table counts them; a share marked *estimated* is of WACO's hours "
            "for the kernel's full dataset, collection as the paper estimates it plus WACO's stated training.",
    "SparseTIR": "SparseTIR: its runtimes are lookups in a recorded sweep (modelled), unless the run that wrote the "
                 "numbers timed its picks on a GPU. Hours marked *modelled* are not measured. An input where no "
                 "pick ran counts 1.0.",
    "TPUGraphs": "TPUGraphs: replay. Every runtime is read from the released dataset and nothing is measured; "
                 "its hours are training time; a share marked *estimated* is of the machine time the paper "
                 "estimates for collecting the tile dataset.",
    "Halide": "Halide: speedups are over the retrained Adams 2019 baseline; the last table gives them over Halide's "
              "shipped weights too. Data counts distinct training programs. Hours are collection, training and "
              "tuning the 15 apps where the numbers hold them, else collection and training; a share marked "
              "*estimated* is of the 30 days the paper gives for developing the cost model on the full dataset. An "
              "app without a timing is left out of N.",
    "Halide, shipped": "Halide: speedups are over Halide's shipped Adams2019 weights, since the numbers hold none "
                       "over the retrained baseline. Data counts distinct training programs. An app without a timing "
                       "is left out of N.",
}


def halide_main(values, name, arm):
    """Halide's reference in the two tables as (reference, note): the retrained baseline when the numbers hold it."""
    if f"{name}.{arm}.over_retrained.top10" in values:
        return "over_retrained", "Halide"
    return "over_baseline", "Halide, shipped"


def halide_table(values):
    """Halide's rows over both references; a cell without a recorded value says so."""
    lines = []
    for title, arm, over, cells, n in halide_rows.rows("halide", values.get):
        cells = ["" if c == "-" else c + ("\N{MULTIPLICATION SIGN}" if c[0].isdigit() else "") for c in cells]
        lines.append([halide_rows.TITLES[title], arm, over] + (cells if len(cells) == 3 else cells + [""] * 2) + [n])
    return lines


def tables(values, systems, numbers, figure_data):
    """The paper's two result tables as Markdown, for the systems NUMBERS.tsv holds."""
    rd = Reader(values)
    summary, topk, kinds = [], [], []
    for name, (system, program) in SYSTEMS.items():
        if name not in systems:
            continue
        if not any(i.startswith(name + ".") for i in values):
            rd.why.append(f"{name} left out: no value for it")
            continue
        for arm in ARMS:
            missing = []
            over, note = ("over_baseline", system) if system != "Halide" else halide_main(values, name, arm)
            kinds.append(note)
            top = {k: rd.get(f"{name}.{arm}.{over}.top{k}") for k in KS}
            share = rd.get(f"{name}.{arm}.share_pct")
            hours = hours_cell(rd, name, arm)
            missing += [f"{over}.top{k}" for k in KS if not top[k]]
            missing += ["share_pct"] * (not share) + ["total_h (or collect_h and train_h)"] * (not hours)
            if missing:
                rd.why.append(f"{name} {arm}: no {', '.join(missing)}")
            ten = top[10] or {}
            summary.append([system, program, arm, f"{ten['value']:.2f}\N{MULTIPLICATION SIGN}" if ten else "",
                            f"{digits3(share['value'])}%" if share else "", hours or "", count(ten),
                            interval(ten), count(ten, "filled")])
            ns = joined([count(top[k]) for k in KS if top[k]], " / ")
            topk.append([system, program, arm]
                        + [f"{top[k]['value']:.2f}\N{MULTIPLICATION SIGN} {interval(top[k])}".strip() if top[k]
                           else "" for k in KS] + [ns])
    if not summary:
        return None, rd.report(False, False)

    def table(head, rows):
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        return lines + ["| " + " | ".join(c or "\N{EM DASH}" for c in r) + " |" for r in rows]

    notes = ["- " + NOTES[k] for k in dict.fromkeys(kinds)]
    text = ["# Result tables", "",
            f"Written by `ae/plots/make.py` from `{numbers}` and `{figure_data}`.",
            "Speedups are geometric means over the test inputs, relative to the baseline trained on the full "
            "dataset, printed to two decimals as in the paper.", "",
            "## Speedup, data collected and development hours", "",
            "Speedup is Top-10. Data is the arm's share of the full dataset. E2E is development hours, with "
            "their share of the baseline's where the numbers hold it. N counts test inputs; the interval is a 95% "
            "bootstrap over them; Filled counts inputs without a value.", ""]
    text += table(["System", "Program", "Arm", "Speedup", "Data", "E2E", "N", "95% interval", "Filled"], summary)
    text += ["", *notes, "", "## Top-k speedups over the baseline", "",
             "Each cell is the speedup with its 95% bootstrap interval. N is given per k where it differs.", ""]
    text += table(["System", "Program", "Arm", "Top-1", "Top-5", "Top-10", "N"], topk)
    text += ["", *notes, ""]
    both = halide_table(values) if "halide" in systems else []
    if both:
        text += ["## Halide over both references", "",
                 "Speedups over the retrained Adams 2019 baseline and over Halide's shipped Adams2019 weights, each "
                 "inside one benchmark session; printed is the paper's value.", ""]
        text += table(["Models", "Model", "Over", "Top-1", "Top-5", "Top-10", "N"], both)
        text += [""]
    return "\n".join(text), rd.report(True, True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--figure-data", default=os.path.join(AE, "expected", "figures"))
    ap.add_argument("--out", default=os.path.join(AE, "out", "figures"))
    ap.add_argument("--systems", default="all")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)
    systems = list(SYSTEMS) if a.systems == "all" else a.systems.split(",")
    unknown = [s for s in systems if s not in SYSTEMS]
    if unknown:
        ap.error(f"unknown system {', '.join(unknown)}; the systems are {', '.join(SYSTEMS)}")
    try:
        if not os.path.isfile(a.numbers):
            raise BadInput(f"no numbers file {a.numbers}")
        values = read_values(a.numbers, a.figure_data)
        sweep = read_sweep(a.figure_data)
    except BadInput as e:
        print(f"make.py: {e}", file=sys.stderr)
        return 2
    figures = {"waco_rq1": (waco_rq1, values, ("waco-spmm", "waco-sddmm")),
               "waco_rq3": (waco_rq3, values, ("waco-spmm", "waco-sddmm")),
               "tpugraphs_ablation": (tpugraphs_ablation, sweep, ("tpugraphs",)),
               "tpugraphs_sensitivity": (tpugraphs_sensitivity, sweep, ("tpugraphs",))}
    os.makedirs(a.out, exist_ok=True)
    items = {}
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update(RC)
        for name, (draw, data, of) in figures.items():
            if not set(of) & set(systems):
                continue
            fig, items[name] = draw(data, systems)
            if fig is not None:
                hide_cut_tick_labels(fig)
                items[name]["files"] = [f"{name}.pdf", f"{name}.png"]
                fig.savefig(os.path.join(a.out, f"{name}.pdf"), metadata={"CreationDate": None})
                fig.savefig(os.path.join(a.out, f"{name}.png"), dpi=PNG_DPI, metadata={"Software": None})
    text, items["tables"] = tables(values, systems, a.numbers, a.figure_data)
    if text is not None:
        items["tables"]["files"] = ["tables.md"]
        with open(os.path.join(a.out, "tables.md"), "w") as f:
            f.write(text)
    for name, item in items.items():
        for stale in {f"{name}.pdf", f"{name}.png", f"{name}.md"} - set(item.get("files", [])):
            if os.path.isfile(os.path.join(a.out, stale)):
                os.remove(os.path.join(a.out, stale))
    with open(os.path.join(a.out, "figures.json"), "w") as f:
        json.dump({"numbers": a.numbers, "figure_data": a.figure_data, "systems": systems, "strict": a.strict,
                   "matplotlib": matplotlib.__version__, "items": items}, f, indent=1)
    for name, item in items.items():
        files = ", ".join(os.path.join(a.out, x) for x in item.get("files", []))
        print(f"{name}: {item['status']}" + (f" -> {files}" if files else "")
              + "".join(f"\n  {w}" for w in item["why"]))
    print(f"record: {os.path.join(a.out, 'figures.json')}")
    return 1 if a.strict and any(i["status"] != "drawn" for i in items.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
