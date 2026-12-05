#!/usr/bin/env python3
"""Redraw the manuscript figures listed below, from the released data.

Sources: data/field-study/summary_*.csv for the field figures,
ml/results/revision/per_class_*.csv for the per-class ones. The ensemble is
scored on its own top-1 prediction throughout, not on the majority-vote flag
the application stored; see field_analysis.py.

    Fig. 3    V3 training curves, from the logged history
    Fig. 4    Model comparison on AUTSL, Run1 removed             R1.4
    Fig. 5    Per-class accuracy of V3, as a sorted profile       R1.2, R2.5
    Fig. 6    V3 against V4 over both target lists                R1.5
    Fig. 8    AUTSL against field accuracy, per model             R1.7
              (a slope chart of the same five pairs was a second
               Figure 13 in the submitted version; it is removed)
    Fig. 9a   Accuracy by confidence bin, recomputed              R1.13
    Fig. 9b   Reliability diagram of the ensemble                 R1.15, R3.6
    Fig. 10   Model consensus against accuracy                    R1.15
    Fig. 11   Landmark miss rate against accuracy                 R1.15
    Fig. 12   Field confusion pairs, by occurrence                R1.13
    Fig. 13   Per-sign field accuracy, best and worst ten         R1.13

Nine other figures are already in the document, so these follow their style:
DejaVu Serif, full black frame, horizontal grid only, saturated fills with
black edges, bold value labels, framed legend inside the axes. None carries a
title of its own; the caption says what the figure is, and an in-image title
repeats it at a size the page layout cannot control.

Usage:
    python ml/scripts/revision/make_figures.py
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[3]
FIELD_DIR = REPO_DIR / "data" / "field-study"
RESULTS_DIR = REPO_DIR / "ml" / "results" / "revision"
OUT_DIR = REPO_DIR / "docs" / "figures" / "revision"

# One drawing width for all of them. The document places every figure at
# 5.0 in, so a wider drawing gets its type scaled down further and the set
# stops matching.
WIDTH = 7.4

# The text block of the MDPI two-margin layout, for the one figure that is
# placed across it: three panels at 5.0 in leave each of them 1.5 in wide.
FULL_WIDTH = 7.27

# AUTSL test Top-1 and Top-5, from the released checkpoints
# (autsl_analysis.py) and Table 1. No Run1: its checkpoint does not match the
# architecture it was reported under, so it is out of Tables 1 and 2.
AUTSL_TOP1 = {
    "autsl_v3_augmented": 86.50,
    "autsl_t50_optimized": 86.45,
    "autsl_augmented_v2": 86.05,
    "autsl_t50_full_run2": 82.82,
}
AUTSL_TOP5 = {
    "autsl_v3_augmented": 98.10,
    "autsl_t50_optimized": 97.33,
    "autsl_augmented_v2": 97.54,
    "autsl_t50_full_run2": 97.62,
    "autsl_v4": 97.57,
}
V4_TOP1 = 85.57

# The AUTSL signer-independent test split, for the confidence intervals.
TEST_N = 3742

PRETTY = {
    "autsl_v3_augmented": "V3 Augmented",
    "autsl_t50_optimized": "Optimized",
    "autsl_augmented_v2": "V2 Augmented",
    "autsl_t50_full_run2": "Run2",
    "ensemble": "Ensemble",
}

BLACK = "black"

# Palette. The first attempt put an orange next to a gold whose separation
# under normal vision was 13.5 (OKLab x100), under the 15 floor, and those two
# bars were adjacent in two figures. Replaced with values that pass:
#
#   validate_palette.py "#257de0,#f47230" --mode light
#   validate_palette.py "#84b9f3,#338ced,#2370cd,#0f4a96" --ordinal
#
# Two categorical slots are enough; no figure here has more than two series.
# Ordered quantities use the single-hue ramp.
SERIES_1 = "#257de0"  # blue, categorical slot 1
SERIES_2 = "#f47230"  # orange, categorical slot 2
NEUTRAL = "#9c9c9c"  # de-emphasis grey
CRITICAL = "#dc3c3d"  # status: below a stated threshold, never used alone
RAMP_4 = ["#84b9f3", "#338ced", "#2370cd", "#0f4a96"]  # ordinal, light -> dark
RAMP_3 = ["#84b9f3", "#257de0", "#0f4a96"]

NEWLINE = "\n"
EN_DASH = "–"
EM_DASH = "—"
MINUS = "−"


def style() -> None:
    """Match the nine figures already in the manuscript."""
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.edgecolor": BLACK,
            "axes.linewidth": 1.0,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#d9d9d9",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "text.color": BLACK,
            "axes.labelcolor": BLACK,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.edgecolor": BLACK,
            "legend.fontsize": 10,
        }
    )


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval, in percent. Same form as autsl_analysis.wilson."""
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) * z / denom
    return ((centre - half) * 100, (centre + half) * 100)


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def save(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{suffix}")
    plt.close(fig)
    print(f"  {name}.png / .pdf")


def label_above(ax, x: float, y: float, value: str, size: float = 10) -> None:
    ax.annotate(
        value,
        (x, y),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        fontsize=size,
        fontweight="bold",
        # White backing: the grid and the reference lines run behind the digits.
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.9},
    )


def field_rows() -> list[tuple[str, float, float]]:
    """(model, AUTSL Top-1, field accuracy), members first then the ensemble."""
    field = {
        r["model_name"]: float(r["accuracy_percent"])
        for r in read(FIELD_DIR / "summary_model_accuracy.csv")
    }
    members = sorted(AUTSL_TOP1, key=lambda m: -AUTSL_TOP1[m])
    rows = [(m, AUTSL_TOP1[m], field[m]) for m in members]
    rows.append(("ensemble", float("nan"), field["ensemble"]))
    return rows


# --------------------------------------------------------------------------


def figure3() -> None:
    """V3 training curves, from ml/results/autsl_v3_augmented/.

    The submitted version was an 1100 px image with a bold title above the
    panels, visibly softer than the rest at the width the page gives it.
    """
    rows = read(REPO_DIR / "ml" / "results" / "autsl_v3_augmented" / "training_history.csv")
    epoch = [int(r["epoch"]) for r in rows]

    def series(key: str, scale: float = 1.0) -> list[float]:
        return [float(r[key]) * scale for r in rows]

    panels = (
        ("(a) Loss", series("train_loss"), series("val_loss"), None, None),
        (
            "(b) Top-1 accuracy (%)",
            series("train_acc", 100),
            series("val_acc", 100),
            AUTSL_TOP1["autsl_v3_augmented"],
            "Test 86.50",
        ),
        (
            "(c) Top-5 accuracy (%)",
            series("train_top5", 100),
            series("val_top5", 100),
            AUTSL_TOP5["autsl_v3_augmented"],
            "Test 98.10",
        ),
    )

    # The layout of the submitted version, which reads better than rotated
    # y-labels on three narrow panels: the quantity sits above its panel and
    # only the first carries a y-label. Three panels side by side, so this one
    # is drawn at the full text width (FULL_WIDTH, not WIDTH) and placed there
    # too; at 5.0 in like the single-panel figures its type would be 7 pt.
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.35), gridspec_kw={"wspace": 0.22})
    for ax, (title, train, val, reference, note) in zip(axes, panels, strict=True):
        ax.plot(epoch, train, color=SERIES_1, lw=1.4, label="Train")
        ax.plot(epoch, val, color=SERIES_2, lw=1.4, label="Validation")
        if reference is not None:
            ax.axhline(reference, color=NEUTRAL, lw=1.1, ls="--", label=note)
        ax.set_title(title, fontsize=9.5, pad=5)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.tick_params(labelsize=8.5)
        ax.set_xlim(0, max(epoch) + 1)
        ax.grid(True, axis="both", color="#dedede", lw=0.6)
        ax.legend(
            loc="lower right" if reference is not None else "upper right",
            fontsize=7.5,
            handlelength=1.4,
            borderpad=0.3,
            labelspacing=0.3,
        )
    axes[0].set_ylabel("Loss", fontsize=9)
    # Floors below the lowest point of each panel: at 50 the Top-5 training
    # curve, which starts at 29.5%, left the axes at epochs 1 and 2.
    axes[0].set_ylim(0, None)
    axes[1].set_ylim(0, 105)
    axes[2].set_ylim(20, 105)
    save(fig, "fig03_training_curves")


def figure4() -> None:
    """Model comparison on AUTSL.

    Run1 is out, since it is out of Tables 1 and 2. V2 Top-1 is 86.05 as
    recovered from the checkpoint, not the 86.4 the original figure showed.
    """
    names = [
        "Run2 (Base)",
        "Optimized",
        "V2 Augmented",
        "V3 Augmented",
        "V4 Class-adaptive",
    ]
    keys = [
        "autsl_t50_full_run2",
        "autsl_t50_optimized",
        "autsl_augmented_v2",
        "autsl_v3_augmented",
        "autsl_v4",
    ]
    top1 = [AUTSL_TOP1.get(k, V4_TOP1) for k in keys]
    top5 = [AUTSL_TOP5[k] for k in keys]
    # Emphasis on the deployed configuration; the others have no order.
    colours = [SERIES_1 if k == "autsl_v3_augmented" else NEUTRAL for k in keys]

    # Bars from zero put every model between 82.8% and 86.5% on a 0-100 axis,
    # where the whole spread is 4% of the height and Optimized and V3 are one
    # pixel apart. Dots on a zoomed axis, with the Wilson interval of a single
    # evaluation on n = 3,742, show both the ordering and how little of it is
    # resolved. Top-5 gets its own panel: on the Top-1 scale the five values
    # sat on top of one another against the frame.
    panels = (
        ("(a) Top-1 accuracy (%)", top1),
        ("(b) Top-5 accuracy (%)", top5),
    )
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_WIDTH, 2.5), gridspec_kw={"wspace": 0.08}, sharey=True
    )
    for ax, (title, values) in zip(axes, panels, strict=True):
        lo, hi = zip(*(wilson(round(v / 100 * TEST_N), TEST_N) for v in values), strict=True)
        ax.errorbar(
            values,
            y,
            xerr=[
                [v - low for v, low in zip(values, lo, strict=True)],
                [high - v for v, high in zip(values, hi, strict=True)],
            ],
            fmt="none",
            ecolor="#707070",
            elinewidth=1.0,
            capsize=2.5,
            capthick=1.0,
            zorder=2,
        )
        ax.scatter(values, y, s=52, c=colours, edgecolors=BLACK, linewidths=0.7, zorder=3)
        for value, yi in zip(values, y, strict=True):
            ax.annotate(
                f"{value:.2f}",
                (value, yi),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )
        span = max(hi) - min(lo)
        ax.set_xlim(min(lo) - 0.30 * span, max(hi) + 0.30 * span)
        ax.set_title(title, fontsize=9.5, pad=5)
        ax.tick_params(labelsize=8.5)
        ax.grid(True, axis="y", color="#e4e4e4", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, names)
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    axes[0].tick_params(axis="y", labelsize=9)
    # The deployed model is bold as well as blue, so it is not marked by
    # colour alone.
    for label, key in zip(axes[0].get_yticklabels(), keys, strict=True):
        if key == "autsl_v3_augmented":
            label.set_fontweight("bold")
    save(fig, "fig04_model_comparison")


def figure5() -> None:
    """Per-class accuracy of V3, sorted into a profile.

    Reviewer 2 found 226 unordered bars too busy to read. Only the values
    Table 1 reports are annotated.
    """
    rows = read(RESULTS_DIR / "per_class_v3_augmented.csv")
    acc = np.array([float(r["acc"]) * 100 for r in rows if r["acc"] != ""])
    order = np.sort(acc)[::-1]
    macro = acc.mean()
    below60 = int((acc < 60).sum())
    below80 = int((acc < 80).sum())

    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    colours = [CRITICAL if v < 60 else (RAMP_4[0] if v < 80 else SERIES_1) for v in order]
    ax.bar(np.arange(len(order)), order, width=1.0, color=colours, linewidth=0)

    # Every reference line and label crosses the saturated fill for most of
    # its length. A white halo under the lines and a white box under the text
    # keep both readable over the fill and over the background.
    halo = [patheffects.withStroke(linewidth=2.6, foreground="white")]
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1.4, "alpha": 0.9}

    ax.axhline(macro, color=BLACK, lw=1.2, ls="--", path_effects=halo)
    ax.axhline(80, color="#3d3d3d", lw=1.1, ls=":", path_effects=halo)
    ax.axhline(60, color=CRITICAL, lw=1.1, ls=":", path_effects=halo)

    # The macro mean and the 80% threshold are six points apart, so their
    # labels go to opposite ends rather than on top of each other.
    for text, x, y, colour in (
        (f"macro mean {macro:.2f}%", len(order) - 4, macro, BLACK),
        (f"{below80} classes below 80%", 4, 80, "#3d3d3d"),
        (f"{below60} classes below 60%", 4, 60, CRITICAL),
    ):
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(0, 5),
            textcoords="offset points",
            ha="right" if x > 100 else "left",
            va="bottom",
            fontsize=9.5,
            color=colour,
            bbox=box,
            zorder=5,
        )

    ax.set_xlim(-1, len(order))
    ax.set_ylim(0, 106)
    ax.set_xlabel("AUTSL classes, ordered by accuracy")
    ax.set_ylabel("Per-class Top-1 (%)")
    save(fig, "fig05_per_class_v3")


def figure6() -> None:
    """V3 against V4 over the union of both target lists, 28 classes.

    The submitted figure showed 20 classes under a selection rule that can no
    longer be reconstructed, and labelled V3 "global augmentation", which
    Comment 1.5 corrected: V3 is class-adaptive too. Fixing the set to the 18
    V3 targets plus V4's 16 and its 7 collateral classes keeps the selection
    independent of the results.
    """
    import sys  # noqa: PLC0415  (the package lives under ml/src)

    sys.path.insert(0, str(REPO_DIR / "ml" / "src"))
    from tsl.augment import (  # noqa: PLC0415
        V3_WEAK_CLASSES,
        V4_COLLATERAL_CLASSES,
        V4_WEAK_CLASSES,
    )

    def per_class(name: str) -> dict[int, float]:
        return {
            int(r["class"]): float(r["acc"]) * 100
            for r in read(RESULTS_DIR / f"per_class_{name}.csv")
        }

    v3, v4 = per_class("v3_augmented"), per_class("v4_class_adaptive")
    classes = sorted(set(V3_WEAK_CLASSES) | set(V4_WEAK_CLASSES) | set(V4_COLLATERAL_CLASSES))
    others = sorted(set(v3) - set(classes))

    # Restricted to the targeted classes, panel (a) showed only where V4 gains
    # and read as "V4 is the better policy". The cost falls on the classes it
    # does not target, so the panel now ranks all 226 by their change and
    # colours the targeted ones: the losses are then as visible as the gains.
    ranked = sorted(v3, key=lambda c: v4[c] - v3[c])
    deltas_all = [v4[c] - v3[c] for c in ranked]
    # Both groups carry the argument, so neither is greyed out: the two
    # categorical slots separate by 26.6 (OKLab x100) under deuteranopia
    # against 13.6 for orange against the de-emphasis grey, and grey is
    # under the chroma floor, which left the thin targeted bars hard to find.
    targeted = set(classes)
    colours = [SERIES_2 if c in targeted else SERIES_1 for c in ranked]
    fell = sum(d < 0 for d in deltas_all)
    rose = sum(d > 0 for d in deltas_all)

    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_WIDTH, 3.0), gridspec_kw={"width_ratios": [3.1, 1], "wspace": 0.28}
    )

    ax = axes[0]
    ax.bar(np.arange(len(ranked)), deltas_all, 1.0, color=colours, linewidth=0)
    ax.axhline(0, color=BLACK, lw=1.0)
    ax.set_xlim(-1, len(ranked))
    ax.set_ylim(-48, 38)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_xlabel(f"The {len(ranked)} AUTSL classes, ranked by change")
    ax.set_ylabel("Change in Top-1, V4 − V3 (pp)")
    ax.set_title("(a) every class, ranked by change", fontsize=9.5, loc="left", pad=5)
    for text, xpos, ypos, align in (
        (f"{fell} classes fall", 4, -43, "left"),
        (f"{rose} rise", len(ranked) - 4, 33, "right"),
    ):
        ax.annotate(text, (xpos, ypos), ha=align, va="center", fontsize=9)
    handles = [
        Patch(facecolor=SERIES_2, label=f"Targeted ({len(classes)})"),
        Patch(facecolor=SERIES_1, label=f"Not targeted ({len(others)})"),
    ]
    # The ranked curve leaves the upper left empty, which is where the legend
    # goes: above the frame it would have run into the panel title, and there
    # is no room for it beside the second panel.
    ax.legend(
        handles=handles,
        loc="upper left",
        fontsize=8.5,
        borderpad=0.3,
        labelspacing=0.4,
        handlelength=1.4,
        frameon=False,
    )

    ax = axes[1]
    groups = (
        (f"Targeted\n{len(classes)} classes", sum(v4[c] - v3[c] for c in classes) / len(classes)),
        (f"Not targeted\n{len(others)} classes", sum(v4[c] - v3[c] for c in others) / len(others)),
    )
    labels = [g[0] for g in groups]
    deltas = [g[1] for g in groups]
    ax.bar(labels, deltas, 0.55, color=[SERIES_2, SERIES_1], edgecolor=BLACK, linewidth=0.7)
    for i, value in enumerate(deltas):
        ax.annotate(
            f"{value:+.1f} pp".replace("-", MINUS),
            (i, value),
            xytext=(0, 5 if value > 0 else -14),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.axhline(0, color=BLACK, lw=1.0)
    ax.set_ylim(-3.6, 8.8)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_ylabel("Mean change, V4 − V3 (pp)", fontsize=9)
    ax.set_title("(b) mean change by group", fontsize=9.5, pad=5)
    save(fig, "fig06_v3_vs_v4")


def figure8() -> None:
    """Benchmark against field accuracy, one pair of bars per model.

    The drop goes under the model name; at this scale nothing else fits
    between the bars and the axis.
    """
    rows = field_rows()
    labels = []
    for model, autsl, web in rows:
        if np.isnan(autsl):
            labels.append(PRETTY[model])
        else:
            drop = f"{web - autsl:+.1f}".replace("-", MINUS)
            labels.append(PRETTY[model] + NEWLINE + f"({drop} pp)")

    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.bar(x - 0.19, [a for _, a, _ in rows], 0.34, label="AUTSL test split", color=SERIES_1)
    ax.bar(
        x + 0.19,
        [w for _, _, w in rows],
        0.34,
        label="Field (user-validated)",
        color=SERIES_2,
    )

    for i, (_, autsl, web) in enumerate(rows):
        if not np.isnan(autsl):
            label_above(ax, i - 0.19, autsl, f"{autsl:.2f}", size=9)
        label_above(ax, i + 0.19, web, f"{web:.2f}", size=9)

    ax.set_xticks(x, labels)
    ax.set_ylim(70, 95)
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.legend(loc="upper center", ncol=2)
    save(fig, "fig08_autsl_vs_field")


def figure9a() -> None:
    """Accuracy by ensemble confidence bin, panel (a) of Figure 9.

    The submitted panel used the pre-correction bins and the stored
    majority-vote verdict, so its counts and accuracies no longer match the
    data. It also had two y-axes, counts left and accuracy right, where the
    alignment of the two scales is arbitrary. One axis here, with the bin
    sizes printed beside the bin names so they still carry their weight.
    """
    rows = read(FIELD_DIR / "summary_confidence_bins.csv")
    acc = [float(r["accuracy_percent"]) for r in rows]
    labels = [r["confidence_bin"].replace("-", EN_DASH) + NEWLINE + f"n = {r['n']}" for r in rows]

    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.bar(labels, acc, color=SERIES_1, width=0.6)
    for i, value in enumerate(acc):
        label_above(ax, i, value, f"{value:.1f}%")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Ensemble confidence bin")
    ax.set_ylabel("User-validated accuracy (%)")
    # Figure 9 is two images in the document, so each carries its letter.
    ax.set_title("(a)", fontsize=10, loc="left", pad=5)
    save(fig, "fig09a_confidence_bins")


def figure9b() -> None:
    """Reliability diagram: confidence against observed accuracy."""
    rows = [r for r in read(FIELD_DIR / "summary_confidence_bins.csv") if r["n"] != "0"]
    conf = np.array([float(r["mean_confidence"]) for r in rows]) * 100
    acc = np.array([float(r["accuracy_percent"]) for r in rows])
    counts = np.array([int(r["n"]) for r in rows])

    fig, (ax, bx) = plt.subplots(
        2,
        1,
        figsize=(WIDTH, 4.6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.10},
    )
    ax.plot([0, 100], [0, 100], ls="--", lw=1.1, color=NEUTRAL, label="perfect calibration")
    ax.plot(conf, acc, "-o", color=SERIES_1, ms=7, lw=1.8, label="ensemble")
    for c, a in zip(conf, acc, strict=True):
        ax.annotate(
            f"{a:.0f}%",
            (c, a),
            xytext=(8, -11),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            # Top bins sit on the diagonal, which would cross the digits.
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.9},
        )
    ax.annotate("under-confident", (15, 92), fontsize=10, color="#555555", style="italic")
    ax.set_ylim(0, 106)
    ax.set_ylabel("Observed accuracy (%)")
    ax.legend(loc="lower right")
    ax.set_title("(b)", fontsize=10, loc="left", pad=5)

    bx.bar(conf, counts, width=11, color=NEUTRAL)
    bx.set_xlabel("Mean predicted confidence in bin (%)")
    bx.set_ylabel("Count")
    bx.set_xlim(0, 112)
    save(fig, "fig09b_reliability")


def figure10() -> None:
    """Agreement among the four models against accuracy.

    Counts under the tick labels; they do not fit inside the bars.
    """
    rows = read(FIELD_DIR / "summary_consensus.csv")
    acc = [float(r["accuracy_percent"]) for r in rows]
    labels = [
        f"{r['models_agreeing']} of 4"
        + NEWLINE
        + f"n = {r['n']}  ({float(r['share_percent']):.1f}%)"
        for r in rows
    ]

    fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
    ax.bar(labels, acc, color=RAMP_4, width=0.58)
    ax.tick_params(axis="x", labelsize=9.5)
    for i, value in enumerate(acc):
        label_above(ax, i, value, f"{value:.1f}%")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Models agreeing on the top-1 label")
    ax.set_ylabel("Ensemble accuracy (%)")
    save(fig, "fig10_consensus")


def figure11() -> None:
    """Landmark miss rate against accuracy, with the thin bins made visible."""
    rows = read(FIELD_DIR / "summary_frame_quality.csv")
    acc = [float(r["accuracy_percent"]) for r in rows]
    counts = [int(r["n"]) for r in rows]
    labels = [
        EN_DASH.join(part.lstrip("0") or "0" for part in r["miss_percent_bin"].split("-"))
        + "%"
        + NEWLINE
        + f"n = {c}"
        for r, c in zip(rows, counts, strict=True)
    ]

    fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
    colours = [SERIES_1 if c >= 100 else NEUTRAL for c in counts]
    ax.bar(labels, acc, color=colours, width=0.6)
    for i, value in enumerate(acc):
        label_above(ax, i, value, f"{value:.1f}%")
    ax.tick_params(axis="x", labelsize=9.5)
    ax.set_ylim(0, 106)
    ax.set_xlabel("Share of landmarks MediaPipe could not localise")
    ax.set_ylabel("Ensemble accuracy (%)")
    save(fig, "fig11_frame_quality")


def figure7() -> None:
    """V3 confusion matrix, from the saved test probabilities.

    The submitted version had a second title line reading the diagonal as
    "overall model success". That is an interpretation, so it is out.
    """
    prob = np.load(RESULTS_DIR / "_prob_test_v3_augmented.npy")
    truth = np.load(RESULTS_DIR / "_labels_test.npy")
    pred = prob.argmax(1)
    n = int(max(truth.max(), pred.max())) + 1

    matrix = np.zeros((n, n))
    for t, q in zip(truth, pred, strict=True):
        matrix[int(t), int(q)] += 1
    rows = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, rows, out=np.zeros_like(matrix), where=rows > 0)

    fig, ax = plt.subplots(figsize=(WIDTH, 6.4))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xlabel(f"Predicted class (0{EN_DASH}{n - 1})")
    ax.set_ylabel(f"True class (0{EN_DASH}{n - 1})")
    ax.grid(visible=False)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label("Row-normalised frequency")
    save(fig, "fig07_confusion_matrix")


def figure12() -> None:
    """Confusion pairs in the field, from the released summary.

    The submitted figure counted "independent sessions". The database has no
    session identifier, only a per-request row and a coarse browser-client id
    (Section 5.1), and the arrows ran opposite to the stored pairs. This
    plots occurrences of a (true sign -> predicted sign) pair.
    """
    rows = read(FIELD_DIR / "summary_confusion_pairs.csv")
    rows.sort(key=lambda r: (-int(r["occurrences"]), r["true_en"]))
    top = rows[:15][::-1]
    # Released glosses use underscores where the English has spaces.
    pretty = lambda name: name.replace("_", " ")  # noqa: E731
    labels = [f"{pretty(r['true_en'])} → {pretty(r['predicted_en'])}" for r in top]
    counts = [int(r["occurrences"]) for r in top]
    colours = [RAMP_3[2] if c >= 5 else (RAMP_3[1] if c >= 3 else RAMP_3[0]) for c in counts]

    fig, ax = plt.subplots(figsize=(WIDTH, 4.0))
    ax.barh(labels, counts, color=colours, height=0.68)
    for i, c in enumerate(counts):
        ax.annotate(
            str(c),
            (c, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_xlim(0, max(counts) + 1.2)
    ax.set_xlabel("Occurrences among the 1,233 user-validated predictions")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.tick_params(axis="y", labelsize=8.5)
    save(fig, "fig12_confusion_pairs")


def figure13() -> None:
    """Per-sign field accuracy: the ten best and ten worst signs."""
    rows = [r for r in read(FIELD_DIR / "summary_per_sign_accuracy.csv") if int(r["n"]) >= 5]
    rows.sort(key=lambda r: (-float(r["accuracy_percent"]), -int(r["n"]), r["sign_en"]))
    best, worst = rows[:10][::-1], rows[-10:]

    # The y labels carry the sample size, so the panels need the gap.
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.2), gridspec_kw={"wspace": 0.62})
    # Two facets of one measure, so one colour in both panels.
    for ax, group, title in (
        (axes[0], best, "(a) ten highest"),
        (axes[1], worst, "(b) ten lowest"),
    ):
        labels = [f"{r['sign_en'].replace('_', ' ')}  (n = {r['n']})" for r in group]
        values = [float(r["accuracy_percent"]) for r in group]
        ax.barh(labels, values, color=SERIES_1, height=0.66)
        for i, v in enumerate(values):
            ax.annotate(
                f"{v:.0f}%",
                (v, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        # Headroom for the value label: at 100% it would otherwise meet the spine.
        # Room for the "100%" label, and no tick past 100.
        ax.set_xlim(0, 128)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Field accuracy (%)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8.5)
        ax.set_title(title, fontsize=9.5, pad=5)
    save(fig, "fig13_per_sign")


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    style()
    print("writing figures to", OUT_DIR)
    figure3()
    figure4()
    figure5()
    figure6()
    figure7()
    figure8()
    figure9a()
    figure9b()
    figure10()
    figure11()
    figure12()
    figure13()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
