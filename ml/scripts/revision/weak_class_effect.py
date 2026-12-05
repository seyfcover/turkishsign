#!/usr/bin/env python3
"""Ablation accuracy split into the classes the V3 policy targets and the rest.

Table 4 reports overall Top-1 only, where the class-adaptive rows look flat.
18 of 226 classes are 7.9% of the test split, so they can only move the
overall mean by a few tenths of a point either way. This re-reads the saved
per-sample test predictions of every run and scores the two groups apart.

Usage:
    python ml/scripts/revision/weak_class_effect.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "ml" / "results" / "revision"
SEEDS = (1, 2, 3, 4, 5, 6)

# Classes the V3 policy targets; see autsl_analysis.py.
V3_WEAK = [6, 8, 47, 51, 68, 81, 97, 100, 111, 122, 144, 147, 150, 172, 175, 205, 216, 217]

CONFIGS = {
    "full": "V3 policy (augmentation + weighted loss)",
    "no_adaptive_aug": "without class-adaptive augmentation",
    "no_wloss": "without the weighted loss",
    "no_class_adaptive": "without the policy entirely",
    "v4": "V4 class-adaptive policy",
}


def load(config: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    run = RESULTS / f"{config}_seed{seed}"
    return np.load(run / "test_pred.npy"), np.load(run / "test_y.npy")


def split_accuracy(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Accuracy on the targeted classes, accuracy on the other 208."""
    targeted = np.isin(truth, V3_WEAK)
    return (
        100.0 * (pred[targeted] == truth[targeted]).mean(),
        100.0 * (pred[~targeted] == truth[~targeted]).mean(),
    )


def mean_sd(values: list[float]) -> str:
    return f"{statistics.fmean(values):.2f} ± {statistics.stdev(values):.2f}"


def welch(a: list[float], b: list[float]) -> tuple[float, float]:
    """Welch t-test p-value and Cohen's d for a against b."""
    from scipy import stats  # noqa: PLC0415

    result = stats.ttest_ind(a, b, equal_var=False)
    va, vb = statistics.variance(a), statistics.variance(b)
    pooled = (((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)) ** 0.5
    d = (statistics.fmean(a) - statistics.fmean(b)) / pooled if pooled else 0.0
    return float(result.pvalue), d


def main() -> None:
    truth_reference = None
    summary: dict[str, dict[str, object]] = {}

    for config in CONFIGS:
        weak, rest = [], []
        for seed in SEEDS:
            pred, truth = load(config, seed)
            if truth_reference is None:
                truth_reference = truth
            elif not np.array_equal(truth, truth_reference):
                raise SystemExit(f"{config} seed {seed} has a different test order")
            w, r = split_accuracy(pred, truth)
            weak.append(w)
            rest.append(r)
        summary[config] = {
            "weak_mean": statistics.fmean(weak),
            "weak_sd": statistics.stdev(weak),
            "rest_mean": statistics.fmean(rest),
            "rest_sd": statistics.stdev(rest),
            "weak_per_seed": weak,
            "rest_per_seed": rest,
        }

    n_weak = int(np.isin(truth_reference, V3_WEAK).sum())
    n_rest = int(truth_reference.size - n_weak)
    print(
        f"{len(V3_WEAK)} targeted classes, {n_weak} test videos "
        f"({100 * n_weak / truth_reference.size:.1f}% of the split); "
        f"{n_rest} videos in the other 208 classes\n"
    )

    width = max(len(label) for label in CONFIGS.values())
    print(f"{'':{width}}  targeted (18)      other (208)")
    for config, label in CONFIGS.items():
        s = summary[config]
        print(
            f"{label:{width}}  {mean_sd(s['weak_per_seed']):>14}   "
            f"{mean_sd(s['rest_per_seed']):>14}"
        )

    base = summary["full"]
    print()
    for config, label in CONFIGS.items():
        if config == "full":
            continue
        s = summary[config]
        weak_p, weak_d = welch(s["weak_per_seed"], base["weak_per_seed"])
        rest_p, _ = welch(s["rest_per_seed"], base["rest_per_seed"])
        s["weak_delta"] = s["weak_mean"] - base["weak_mean"]
        s["weak_p"] = weak_p
        s["weak_cohens_d"] = weak_d
        s["rest_delta"] = s["rest_mean"] - base["rest_mean"]
        s["rest_p"] = rest_p
        print(
            f"{label:{width}}  targeted {s['weak_delta']:+.2f} pp "
            f"(p = {weak_p:.3f}, d = {weak_d:+.2f}), "
            f"other {s['rest_delta']:+.2f} pp (p = {rest_p:.3f})"
        )

    out = RESULTS / "weak_class_effect.json"
    out.write_text(
        json.dumps(
            {
                "targeted_classes": V3_WEAK,
                "targeted_test_videos": n_weak,
                "other_test_videos": n_rest,
                "seeds": list(SEEDS),
                "configurations": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
