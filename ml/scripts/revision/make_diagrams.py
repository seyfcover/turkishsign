#!/usr/bin/env python3
"""Figures 1 and 2: the pipeline diagram and the architecture diagram.

One file so the two keep the same drawing vocabulary. A box is rounded,
tinted and outlined in its own colour, with a letter-spaced tag inside the
top-left corner naming the pipeline stage (Fig. 1) or the layer group
(Fig. 2). No text outside a box, same grey arrows in both, tensor shapes
stated in the box that produces them.

Layer parameters come from serve/app/ml/architecture.py. The dropout rate is
the V3 training setting (train_v3_augmented.py --dropout 0.5), not the module
default.

Usage:
    python ml/scripts/revision/make_diagrams.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_DIR / "docs" / "figures" / "revision"

INK = "black"

# tag -> (fill, edge). The tag is drawn inside the box, in the edge colour.
PALETTE = {
    "INPUT": ("#f3f4f6", "#6b7280"),
    "OUTPUT": ("#f3f4f6", "#6b7280"),
    "CNN": ("#e0e7ff", "#4338ca"),
    "FPM": ("#d1fae5", "#047857"),
    "REGULARIZATION": ("#f3f4f6", "#6b7280"),
    "RECURRENT": ("#ede9fe", "#6d28d9"),
    "ATTENTION": ("#ffedd5", "#c2410c"),
    "CLASSIFIER": ("#fee2e2", "#b91c1c"),
    "SOURCE": ("#f3f4f6", "#6b7280"),
    "PRE-PROCESSING": ("#eef2ff", "#4338ca"),
    "MODEL": ("#ecfdf5", "#047857"),
    "DEPLOYMENT": ("#fff7ed", "#c2410c"),
}

# (tag, title, detail lines). Column one: CNN front end. Column two: BiLSTM.
LEFT = [
    ("INPUT", "Input sequence", ["(B, T = 50, D = 300)", "225 coordinates + 75 detection flags"]),
    (
        "CNN",
        "CNN block 1",
        ["Conv1d(300 $\\rightarrow$ 128, k = 5) · BN · ReLU", "output (B, 128, 50)"],
    ),
    (
        "FPM",
        "Feature Pyramid Module",
        [
            "4 × DilatedConv1d, d $\\in$ {1, 2, 4, 8}, k = 3",
            "concat (B, 512, 50) $\\rightarrow$ 1×1 proj $\\rightarrow$ (B, 128, 50)",
        ],
    ),
    (
        "CNN",
        "CNN block 2",
        ["Conv1d(128 $\\rightarrow$ 128, k = 3) · BN · ReLU", "output (B, 128, 50)"],
    ),
    ("REGULARIZATION", "Dropout ($p$ = 0.5)", ["training mode only", "output (B, 128, 50)"]),
]

RIGHT = [
    (
        "RECURRENT",
        "BiLSTM",
        [
            "input (B, 50, 128) after transpose",
            "hidden 128, 1 layer, bidirectional $\\rightarrow$ (B, 50, 256)",
        ],
    ),
    (
        "ATTENTION",
        "Temporal attention (additive)",
        [
            "$e_t = v^{\\top}\\tanh(W h_t)$,   $\\alpha = \\mathrm{softmax}(e)$",
            # \Sigma, not \sum. mathtext has no \nolimits, and \sum puts its
            # subscript underneath, where the glyph hits the line above.
            "$c = \\Sigma_t\\, \\alpha_t h_t$   (B, 256)",
        ],
    ),
    (
        "CLASSIFIER",
        "Classifier",
        ["Linear(256 $\\rightarrow$ 256) · ReLU · Dropout(0.5)", "Linear(256 $\\rightarrow$ 226)"],
    ),
    ("OUTPUT", "Output", ["logits (B, 226)", "cross-entropy / Top-5 softmax"]),
]

BOX_H = 0.165
GAP = 0.043
COLUMNS = {"left": (0.015, 0.465), "right": (0.535, 0.985)}
GUTTER_X = 0.500


def draw_box(ax, x0, x1, top, tag, title, details) -> None:
    fill, edge = PALETTE[tag]
    bottom = top - BOX_H
    ax.add_patch(
        FancyBboxPatch(
            (x0, bottom),
            x1 - x0,
            BOX_H,
            boxstyle="round,pad=0,rounding_size=0.012",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.4,
        )
    )
    mid = (x0 + x1) / 2

    # Stage tag, inside the box at the top left.
    ax.text(
        x0 + 0.014,
        top - 0.028,
        " ".join(tag),  # letter-spaced by hand; Text has no letterspacing
        ha="left",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=edge,
    )
    ax.text(
        mid, top - 0.064, title, ha="center", va="center", fontsize=10, fontweight="bold", color=INK
    )
    for i, line in enumerate(details):
        ax.text(
            mid,
            top - 0.100 - i * 0.034,
            line,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#1a1a1a",
            style="italic",
        )


def arrow(ax, start, end, connectionstyle="arc3,rad=0") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.1,
            color="#555555",
            connectionstyle=connectionstyle,
            shrinkA=0,
            shrinkB=0,
            zorder=0,
        )
    )


def tops(count: int) -> list[float]:
    return [1.0 - i * (BOX_H + GAP) for i in range(count)]


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            # Serif, to match the nine figures already in the manuscript.
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
        }
    )


def save(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{suffix}")
    plt.close(fig)
    print(f"  {name}.png / .pdf")


def figure2() -> None:
    """The layer diagram of CNN-FPM-BiLSTM-Attention."""
    fig = plt.figure(figsize=(7.2, 4.5))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")

    left_tops = tops(len(LEFT))
    right_tops = tops(len(RIGHT))

    lx0, lx1 = COLUMNS["left"]
    rx0, rx1 = COLUMNS["right"]

    for top, (tag, title, details) in zip(left_tops, LEFT, strict=True):
        draw_box(ax, lx0, lx1, top, tag, title, details)
    for top, (tag, title, details) in zip(right_tops, RIGHT, strict=True):
        draw_box(ax, rx0, rx1, top, tag, title, details)

    # Straight arrows down each column.
    lmid, rmid = (lx0 + lx1) / 2, (rx0 + rx1) / 2
    for top in left_tops[:-1]:
        arrow(ax, (lmid, top - BOX_H), (lmid, top - BOX_H - GAP))
    for top in right_tops[:-1]:
        arrow(ax, (rmid, top - BOX_H), (rmid, top - BOX_H - GAP))

    # Column one to column two, routed through the gutter so it crosses nothing.
    last_left_mid = left_tops[-1] - BOX_H / 2
    first_right_mid = right_tops[0] - BOX_H / 2
    ax.plot(
        [lx1, GUTTER_X], [last_left_mid, last_left_mid], color="#555555", linewidth=1.1, zorder=0
    )
    ax.plot(
        [GUTTER_X, GUTTER_X],
        [last_left_mid, first_right_mid],
        color="#6b7280",
        linewidth=1.1,
        zorder=0,
    )
    arrow(ax, (GUTTER_X, first_right_mid), (rx0, first_right_mid))

    save(fig, "fig02_architecture")


def figure1() -> None:
    """Figure 1: the end-to-end pipeline.

    One tagged box per stage. The pre-processing steps sit inside their stage
    box as plain white boxes, so the grouping needs no second container.
    """
    stage_h = {"SOURCE": 0.120, "PRE-PROCESSING": 0.215, "MODEL": 0.185, "DEPLOYMENT": 0.200}
    gap = 0.047
    x0, x1 = 0.015, 0.985

    content = sum(stage_h.values()) + 3 * gap
    # Hold the vertical scale the layout was tuned at (3.9 in per 1.04 range)
    # and let the canvas height follow the number of stages.
    fig = plt.figure(figsize=(7.2, 3.9 * (content + 0.04) / 1.04))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(1.0 - content - 0.02, 1.02)
    ax.axis("off")

    def band(tag: str, top: float) -> float:
        fill, edge = PALETTE[tag]
        height = stage_h[tag]
        ax.add_patch(
            FancyBboxPatch(
                (x0, top - height),
                x1 - x0,
                height,
                boxstyle="round,pad=0,rounding_size=0.012",
                facecolor=fill,
                edgecolor=edge,
                linewidth=1.4,
            )
        )
        ax.text(
            x0 + 0.014,
            top - 0.030,
            " ".join(tag),
            ha="left",
            va="center",
            fontsize=6.4,
            fontweight="bold",
            color=edge,
        )
        return top - height

    def step(
        left: float,
        right: float,
        top: float,
        height: float,
        title: str,
        lines,
        size: float = 9.0,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (left, top - height),
                right - left,
                height,
                boxstyle="round,pad=0,rounding_size=0.010",
                facecolor="white",
                edgecolor=INK,
                linewidth=1.0,
            )
        )
        mid = (left + right) / 2
        # Centre the text block; boxes differ in height.
        spacing = 0.031
        block = 0.030 + len(lines) * spacing
        first = top - (height - block) / 2 - 0.015
        ax.text(
            mid,
            first,
            title,
            ha="center",
            va="center",
            fontsize=size,
            fontweight="bold",
            color=INK,
        )
        for i, line in enumerate(lines):
            ax.text(
                mid,
                first - 0.030 - i * spacing,
                line,
                ha="center",
                va="center",
                fontsize=size - 1.2,
                color="#1a1a1a",
                style="italic",
            )

    top = 1.0
    bottom = band("SOURCE", top)
    step(0.330, 0.670, top - 0.026, 0.074, "Raw video (MP4)", [])
    centre = (x0 + x1) / 2
    arrow(ax, (centre, bottom), (centre, bottom - gap))

    top = bottom - gap
    bottom = band("PRE-PROCESSING", top)
    steps = [
        ("MediaPipe Holistic", [r"75 landmarks $\times$ 3 D"]),
        ("Shoulder-based", ["normalization"]),
        ("Temporal resampling", ["T = 50"]),
        ("Detection mask", [r"NaN $\rightarrow$ 0", r"x $\in$ R$^{50 \times 300}$"]),
    ]
    width = (x1 - x0 - 0.05 * 5) / 4
    for i, (title, lines) in enumerate(steps):
        left = x0 + 0.05 + i * (width + 0.05)
        step(left, left + width, top - 0.050, 0.145, title, lines, size=7.6)
    arrow(ax, (centre, bottom), (centre, bottom - gap))

    top = bottom - gap
    bottom = band("MODEL", top)
    step(
        0.215,
        0.785,
        top - 0.046,
        0.115,
        "CNN-FPM-BiLSTM-Attention",
        [r"input (50 $\times$ 300) $\rightarrow$ logits (226)"],
    )
    arrow(ax, (centre, bottom), (centre, bottom - gap))

    top = bottom - gap
    band("DEPLOYMENT", top)
    step(
        0.215,
        0.785,
        top - 0.046,
        0.130,
        "FastAPI service",
        ["four-model softmax ensemble", r"$\rightarrow$ Top-5 prediction"],
    )

    save(fig, "fig01_pipeline")


def main() -> None:
    style()
    print("writing diagrams to", OUT_DIR)
    figure1()
    figure2()


if __name__ == "__main__":
    main()
