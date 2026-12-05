#!/usr/bin/env python3
"""AUTSL-side statistics for the revision: intervals, calibration, leakage.

Runs the released checkpoints over the cached AUTSL splits. Inference only,
so it is fast and runs on CPU.

Writes:
  * per-model and ensemble Top-1/Top-5 with 95% Wilson intervals, against the
    claim that Optimized, V2 and V3 are indistinguishable (R1.3, R2.6, R4.4);
  * AUTSL calibration: ECE, Brier, reliability curve (R1.15, R3.6);
  * McNemar: ensemble against its best member, V3 against V4 (R2.6, R4.4);
  * validation overlap: how much the weak-class list would have changed had
    it been picked on validation instead of test (R3.4, R4.5).

Usage:
    python ml/scripts/revision/autsl_analysis.py
    python ml/scripts/revision/autsl_analysis.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_DIR / "data"
OUT_DIR = REPO_DIR / "ml" / "results" / "revision"
sys.path.insert(0, str(REPO_DIR / "ml" / "src"))

from tsl.ablation import AblatableRecognizer  # noqa: E402
from tsl.augment import V3_WEAK_CLASSES, V4_WEAK_CLASSES  # noqa: E402
from tsl.dataset import AUTSLHolisticCacheDataset  # noqa: E402

NUM_CLASSES = 226

# The four deployed models, plus V4 and Run1 for context.
CHECKPOINTS: dict[str, Path] = {
    "run1_baseline": REPO_DIR / "ml/checkpoints/autsl_t50_full_run1/best_autsl_model.pt",
    "run2": REPO_DIR / "ml/checkpoints/autsl_t50_full_run2/best_autsl_model.pt",
    "optimized": REPO_DIR / "ml/checkpoints/autsl_t50_optimized/best_autsl_model.pt",
    "augmented_v2": REPO_DIR / "ml/checkpoints/autsl_augmented_v2/best_model.pt",
    "v3_augmented": REPO_DIR / "ml/checkpoints/autsl_v3_augmented/best_model_v3.pt",
    "v4_class_adaptive": REPO_DIR / "ml/checkpoints/autsl_v4/best_model_v4.pt",
}

# The deployed ensemble, in the order the service loads them.
ENSEMBLE = ["augmented_v2", "run2", "optimized", "v3_augmented"]

# The list V2/V3 used, and the bottom-k size it is compared against.
WEAK_LIST_SIZE = len(V3_WEAK_CLASSES)


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return ((centre - half) * 100, (centre + half) * 100)


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired comparison of two correctness vectors over the same samples."""
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(b & ~a))
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "chi2": 0.0, "p_value": 1.0}
    chi2 = (abs(a_only - b_only) - 1) ** 2 / n
    return {
        "a_only": a_only,
        "b_only": b_only,
        "chi2": round(chi2, 2),
        "p_value": math.erfc(math.sqrt(chi2 / 2)),
    }


def calibration(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """ECE and Brier of the top-label probability."""
    conf = prob.max(axis=1)
    pred = prob.argmax(axis=1)
    correct = (pred == y).astype(float)

    ece, rows = 0.0, []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        mask = (conf >= lo) & (conf < hi if b < bins - 1 else conf <= hi)
        if not mask.any():
            continue
        acc, mean_conf = correct[mask].mean(), conf[mask].mean()
        ece += mask.mean() * abs(acc - mean_conf)
        rows.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "n": int(mask.sum()),
                "mean_confidence": round(float(mean_conf), 4),
                "accuracy": round(float(acc), 4),
            }
        )
    return {
        "ece": round(float(ece), 4),
        "brier_top_label": round(float(np.mean((conf - correct) ** 2)), 4),
        "mean_confidence": round(float(conf.mean()), 4),
        "accuracy": round(float(correct.mean()), 4),
        "confidence_minus_accuracy_pp": round(float((conf.mean() - correct.mean()) * 100), 2),
        "bins": rows,
    }


@torch.no_grad()
def predict(
    path: Path, split: str, device: torch.device, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Softmax probabilities and labels for one checkpoint on one split."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("model_state", ckpt))
    include_mask = bool(ckpt.get("include_mask", True))
    input_dim = int(ckpt.get("input_dim", 300))

    model = AblatableRecognizer(input_dim=input_dim, num_classes=NUM_CLASSES, dropout=0.0).to(
        device
    )
    model.load_state_dict(state, strict=True)
    model.eval()

    ds = AUTSLHolisticCacheDataset(
        str(DATA_DIR / "holistic_cache_T50"),
        split=split,
        target_len=int(ckpt.get("target_len", 50)),
        include_mask=include_mask,
        preload=True,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    probs, labels = [], []
    for xb, yb in loader:
        logits, _ = model(xb.to(device))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def per_class_accuracy(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Accuracy for every class id, NaN where the class is absent."""
    out = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        mask = y == c
        if mask.any():
            out[c] = (pred[mask] == c).mean()
    return out


def weakest(acc: np.ndarray, k: int) -> set[int]:
    """The k lowest-accuracy classes, ties broken by class id for determinism."""
    order = sorted(
        (c for c in range(NUM_CLASSES) if not np.isnan(acc[c])),
        key=lambda c: (acc[c], c),
    )
    return set(order[:k])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()
    device = torch.device(args.device)

    cache = DATA_DIR / "holistic_cache_T50"
    if not cache.is_dir():
        sys.exit(f"landmark cache missing: {cache}")

    available = {n: p for n, p in CHECKPOINTS.items() if p.exists()}
    missing = sorted(set(CHECKPOINTS) - set(available))
    if missing:
        print(f"note: checkpoints not found, skipping: {', '.join(missing)}")

    report: dict = {"device": device.type, "models": {}}
    prob: dict[str, dict[str, np.ndarray]] = {}
    y_ref: dict[str, np.ndarray] = {}

    for split in ("val", "test"):
        for name, path in available.items():
            p, y = predict(path, split, device, args.batch_size)
            prob.setdefault(split, {})[name] = p
            if split in y_ref:
                assert np.array_equal(y_ref[split], y), "split order changed between models"
            else:
                y_ref[split] = y
            print(f"  {name:20s} {split:4s} Top-1 {100 * (p.argmax(1) == y).mean():.2f}%")

    y_test = y_ref["test"]

    # --- per-model accuracy with intervals --------------------------------
    for name in available:
        entry = {}
        for split in ("val", "test"):
            p, y = prob[split][name], y_ref[split]
            pred = p.argmax(1)
            top5 = np.argsort(-p, axis=1)[:, :5]
            correct = int((pred == y).sum())
            lo, hi = wilson(correct, len(y))
            entry[split] = {
                "n": len(y),
                "top1_percent": round(100 * correct / len(y), 2),
                "top1_ci95": [round(lo, 2), round(hi, 2)],
                "top5_percent": round(
                    100 * float(np.mean([y[i] in top5[i] for i in range(len(y))])), 2
                ),
            }
        entry["test_calibration"] = calibration(prob["test"][name], y_test, args.bins)
        report["models"][name] = entry

    # --- ensemble ---------------------------------------------------------
    members = [m for m in ENSEMBLE if m in available]
    if len(members) == len(ENSEMBLE):
        ens_prob = np.mean([prob["test"][m] for m in members], axis=0)
        pred = ens_prob.argmax(1)
        top5 = np.argsort(-ens_prob, axis=1)[:, :5]
        correct = int((pred == y_test).sum())
        lo, hi = wilson(correct, len(y_test))
        report["ensemble"] = {
            "members": members,
            "top1_percent": round(100 * correct / len(y_test), 2),
            "top1_ci95": [round(lo, 2), round(hi, 2)],
            "top5_percent": round(
                100 * float(np.mean([y_test[i] in top5[i] for i in range(len(y_test))])), 2
            ),
            "calibration": calibration(ens_prob, y_test, args.bins),
        }

        best = max(members, key=lambda m: report["models"][m]["test"]["top1_percent"])
        report["mcnemar_ensemble_vs_best_member_autsl"] = {
            "best_member": best,
            **mcnemar(pred == y_test, prob["test"][best].argmax(1) == y_test),
        }

    # --- V3 vs V4 ---------------------------------------------------------
    if "v3_augmented" in available and "v4_class_adaptive" in available:
        report["mcnemar_v3_vs_v4_autsl"] = mcnemar(
            prob["test"]["v3_augmented"].argmax(1) == y_test,
            prob["test"]["v4_class_adaptive"].argmax(1) == y_test,
        )

    # --- validation overlap (Comments 3.4, 4.5) ---------------------------
    #
    # The V2/V3 weak-class list came from per-class test accuracy of earlier
    # models. This recomputes it on validation instead; the overlap bounds
    # what the leak could have changed.
    overlap: dict = {"list_size": WEAK_LIST_SIZE, "actual_v3_list": sorted(V3_WEAK_CLASSES)}
    for source in ("run2", "optimized"):
        if source not in available:
            continue
        acc_val = per_class_accuracy(prob["val"][source].argmax(1), y_ref["val"])
        acc_test = per_class_accuracy(prob["test"][source].argmax(1), y_test)
        from_val, from_test = weakest(acc_val, WEAK_LIST_SIZE), weakest(acc_test, WEAK_LIST_SIZE)
        overlap[source] = {
            "weakest_on_val": sorted(from_val),
            "weakest_on_test": sorted(from_test),
            "val_test_overlap": len(from_val & from_test),
            "val_test_overlap_percent": round(100 * len(from_val & from_test) / WEAK_LIST_SIZE, 1),
            "overlap_with_actual_list_from_val": len(from_val & V3_WEAK_CLASSES),
            "overlap_with_actual_list_from_test": len(from_test & V3_WEAK_CLASSES),
            "spearman_val_vs_test_per_class": round(
                float(
                    np.corrcoef(
                        np.argsort(np.argsort(np.nan_to_num(acc_val, nan=1.0))),
                        np.argsort(np.argsort(np.nan_to_num(acc_test, nan=1.0))),
                    )[0, 1]
                ),
                4,
            ),
        }
    overlap["v3_vs_v4_list_overlap"] = len(V3_WEAK_CLASSES & V4_WEAK_CLASSES)
    report["weak_class_selection"] = overlap

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Per-class accuracy from the released checkpoints, so the result files
    # in the repository can be checked against the weights it ships.
    import csv as _csv

    for name in available:
        pred = prob["test"][name].argmax(1)
        acc = per_class_accuracy(pred, y_test)
        with (OUT_DIR / f"per_class_{name}.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = _csv.writer(fh)
            writer.writerow(["class", "acc", "support", "correct"])
            for c in range(NUM_CLASSES):
                support = int((y_test == c).sum())
                writer.writerow(
                    [
                        c,
                        "" if np.isnan(acc[c]) else round(float(acc[c]), 6),
                        support,
                        int((pred[y_test == c] == c).sum()),
                    ]
                )

    (OUT_DIR / "autsl_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for split in ("val", "test"):
        np.save(OUT_DIR / f"_labels_{split}.npy", y_ref[split])
        for name, p in prob[split].items():
            np.save(OUT_DIR / f"_prob_{split}_{name}.npy", p.astype(np.float32))

    print(f"\nwrote {OUT_DIR / 'autsl_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
