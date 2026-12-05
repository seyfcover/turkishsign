#!/usr/bin/env python3
"""Controlled ablation for Table 4: nine configurations over several seeds.

One component removed at a time under otherwise identical training, reported
as mean +/- SD. Every configuration shares V3's data, augmentation policy,
optimiser, schedule and epoch budget and differs in a single factor.

    full               V3 as published: FPM, attention, detection mask,
                       weighted loss, class-adaptive augmentation
    no_fpm             Feature Pyramid Module removed
    fpm_single         pyramid replaced by a single-scale block of the same
                       parameter count, to separate scale from capacity
    no_attn            attention replaced by the final BiLSTM hidden state
    no_mask            detection mask dropped from the input (300 -> 225)
    no_wloss           uniform cross-entropy weights instead of 2.5 / 1.0
    no_adaptive_aug    all classes augmented at p = 0.20
    no_class_adaptive  no_adaptive_aug and no_wloss together
    v4                 V3 with the V4 weak-class list

Usage:
    python ml/scripts/revision/run_all.py --configs full no_fpm --seeds 1
    python ml/scripts/revision/run_all.py --seeds 1 2 3 4 5 6
    python ml/scripts/revision/run_all.py --summary-only

Each run writes ml/results/revision/<config>_seed<n>/ with the metrics, the
training history and the per-sample test predictions and probabilities.
autsl_analysis.py and weak_class_effect.py read those arrays, so nothing has
to be retrained for them. Completed runs are skipped on a re-run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# Progress bars are noise in a log file.
_TTY = sys.stderr.isatty()

# --- repository layout ------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = _SCRIPT_DIR.parents[2]
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = REPO_DIR / "ml" / "results" / "revision"
sys.path.insert(0, str(REPO_DIR / "ml" / "src"))

from tsl.ablation import (  # noqa: E402
    AblatableRecognizer,
    check_parity_with_released_model,
    count_parameters,
)
from tsl.augment import (  # noqa: E402
    V3_WEAK_CLASSES,
    V4_COLLATERAL_CLASSES,
    V4_WEAK_CLASSES,
    ClassAdaptiveAUTSLDataset,
    build_class_weights,
)
from tsl.dataset import AUTSLHolisticCacheDataset  # noqa: E402

NUM_CLASSES = 226
TARGET_LEN = 50
# Log the epoch each of these validation accuracies is first reached, for
# the convergence-speed comparison in Section 4.3.
CONVERGENCE_THRESHOLD = 0.70


@dataclass(frozen=True)
class Config:
    """One ablation row. Only the named factor differs from ``full``."""

    name: str
    label: str
    fpm: str = "pyramid"  # pyramid | single | none
    use_attention: bool = True
    include_mask: bool = True
    weighted_loss: bool = True
    weak_classes: frozenset = field(default=V3_WEAK_CLASSES)
    collateral_classes: frozenset = field(default=frozenset())
    p_weak: float = 0.80
    p_collateral: float = 0.40
    p_normal: float = 0.20
    collateral_weight: float = 1.8

    @property
    def input_dim(self) -> int:
        return 300 if self.include_mask else 225


CONFIGS: dict[str, Config] = {
    c.name: c
    for c in [
        Config("full", "Full model (V3)"),
        Config("no_fpm", "w/o FPM", fpm="none"),
        # One dilation instead of four, same parameter count.
        Config("fpm_single", "FPM -> single-scale (capacity-matched)", fpm="single"),
        Config("no_attn", "w/o attention", use_attention=False),
        Config("no_mask", "w/o detection mask", include_mask=False),
        Config("no_wloss", "w/o weighted loss", weighted_loss=False),
        # Augmentation half of the policy. Other rows use p = 0.80 on the 18
        # targeted classes and 0.20 elsewhere; here every class gets 0.20.
        Config("no_adaptive_aug", "w/o class-adaptive augmentation", p_weak=0.20),
        # Both halves removed, so the weak-class list touches nothing. That
        # list came from test results, so this bounds the leak as well.
        Config(
            "no_class_adaptive",
            "w/o class-adaptive policy (augmentation + loss)",
            weighted_loss=False,
            p_weak=0.20,
        ),
        # The second iteration of the policy, as the released V4 checkpoint was
        # trained: 16 classes at p = 0.80 with the strong augmentor, 7
        # collateral classes at p = 0.40 with a milder one, 0.15 elsewhere, and
        # loss weights 2.5 / 1.8 / 1.0.
        Config(
            "v4",
            "V4 class-adaptive policy",
            weak_classes=V4_WEAK_CLASSES,
            collateral_classes=V4_COLLATERAL_CLASSES,
            p_normal=0.15,
        ),
    ]
}


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(worker_id: int) -> None:
    """Give every DataLoader worker its own NumPy stream.

    The augmentation draws from NumPy; without this the workers inherit the
    parent seed and repeat each other's perturbations.
    """
    seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(seed)
    random.seed(seed)


# --------------------------------------------------------------------------
# Train / evaluate
# --------------------------------------------------------------------------


def topk_correct(logits: torch.Tensor, y: torch.Tensor, k: int) -> int:
    k = min(k, logits.size(1))
    pred = logits.topk(k, dim=1).indices
    return int((pred == y.unsqueeze(1)).any(dim=1).sum().item())


def train_one_epoch(model, loader, criterion, optimizer, device, scaler) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in tqdm(loader, desc="train", leave=False, disable=not _TTY):
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=(scaler is not None)):
            logits, _ = model(xb)
            loss = criterion(logits, yb)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        correct += topk_correct(logits, yb, 1)
        total += bs
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, collect: bool = False):
    """Return loss, top-1, top-5 and, with ``collect``, per-sample outputs."""
    model.eval()
    total_loss, top1, top5, total = 0.0, 0, 0, 0
    probs_all, y_all = [], []

    for xb, yb in tqdm(loader, desc="eval", leave=False, disable=not _TTY):
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        logits, _ = model(xb)
        loss = criterion(logits, yb)

        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        top1 += topk_correct(logits, yb, 1)
        top5 += topk_correct(logits, yb, 5)
        total += bs

        if collect:
            probs_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            y_all.append(yb.cpu().numpy())

    metrics = (total_loss / total, top1 / total, top5 / total)
    if not collect:
        return metrics
    return metrics, np.concatenate(probs_all), np.concatenate(y_all)


def build_loaders(
    config: Config, batch_size: int, num_workers: int, seed: int, preload: bool = True
):
    """Build the three loaders.

    preload holds the whole split in memory, about 1.4 GB for train. Without
    it, shuffled access re-reads a 25 MB shard per sample and an epoch takes
    some fifteen minutes. With it, keep num_workers=0 or every worker process
    copies the array.
    """
    cache_root = str(DATA_DIR / "holistic_cache_T50")
    common = dict(target_len=TARGET_LEN, include_mask=config.include_mask, preload=preload)

    train_ds = ClassAdaptiveAUTSLDataset(
        cache_root,
        split="train",
        weak_classes=config.weak_classes,
        collateral_classes=config.collateral_classes,
        p_weak=config.p_weak,
        p_collateral=config.p_collateral,
        p_normal=config.p_normal,
        **common,
    )
    val_ds = AUTSLHolisticCacheDataset(cache_root, split="val", **common)
    test_ds = AUTSLHolisticCacheDataset(cache_root, split="test", **common)

    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=worker_init,
    )
    return (
        DataLoader(train_ds, shuffle=True, generator=generator, **kwargs),
        DataLoader(val_ds, shuffle=False, **kwargs),
        DataLoader(test_ds, shuffle=False, **kwargs),
    )


def run_one(config: Config, seed: int, args) -> dict:
    """Train one configuration with one seed and evaluate it on the test split."""
    out_dir = RESULTS_DIR / f"{config.name}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = device.type == "cuda"

    set_seed(seed)
    train_loader, val_loader, test_loader = build_loaders(
        config, args.batch_size, args.num_workers, seed, preload=not args.no_preload
    )

    model = AblatableRecognizer(
        input_dim=config.input_dim,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
        fpm=config.fpm,
        use_attention=config.use_attention,
    ).to(device)
    n_params = count_parameters(model)

    weights = (
        build_class_weights(
            NUM_CLASSES,
            config.weak_classes,
            args.weak_weight,
            device,
            collateral_classes=config.collateral_classes,
            collateral_weight=config.collateral_weight,
        )
        if config.weighted_loss
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    plain_criterion = nn.CrossEntropyLoss()  # unweighted, for comparable eval loss

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    print(
        f"\n=== {config.name} (seed {seed}) ===\n"
        f"    {config.label}\n"
        f"    device={device.type}  amp={use_amp}  params={n_params:,}  "
        f"input_dim={config.input_dim}\n"
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_top5": []}
    best_val, best_epoch, best_state = -1.0, -1, None
    epochs_to_threshold = None
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        va_loss, va_acc, va_top5 = evaluate(model, val_loader, plain_criterion, device)
        scheduler.step(va_acc)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_top5"].append(va_top5)

        if epochs_to_threshold is None and va_acc >= CONVERGENCE_THRESHOLD:
            epochs_to_threshold = epoch

        if va_acc > best_val:
            best_val, best_epoch = va_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"  epoch {epoch:2d}/{args.epochs}  "
            f"train {tr_loss:.4f}/{tr_acc * 100:5.2f}%  "
            f"val {va_loss:.4f}/{va_acc * 100:5.2f}%  "
            f"best {best_val * 100:5.2f}% (ep {best_epoch})"
        )

    # Test with the checkpoint selected on validation, as in the paper.
    model.load_state_dict(best_state)
    (te_loss, te_top1, te_top5), probs, y_true = evaluate(
        model, test_loader, plain_criterion, device, collect=True
    )

    np.save(out_dir / "test_prob.npy", probs.astype(np.float32))
    np.save(out_dir / "test_pred.npy", probs.argmax(axis=1).astype(np.int64))
    np.save(out_dir / "test_y.npy", y_true.astype(np.int64))
    if args.save_checkpoints:
        torch.save(
            {"model_state_dict": best_state, "config": config.name, "seed": seed},
            out_dir / "best_model.pt",
        )

    result = {
        "config": config.name,
        "label": config.label,
        "seed": seed,
        "params": n_params,
        "input_dim": config.input_dim,
        "test_top1": te_top1,
        "test_top5": te_top5,
        "test_loss": te_loss,
        "best_val_acc": best_val,
        "best_epoch": best_epoch,
        f"epochs_to_{int(CONVERGENCE_THRESHOLD * 100)}pct_val": epochs_to_threshold,
        "epochs": args.epochs,
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "device": device.type,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(
        f"  -> test Top-1 {te_top1 * 100:.2f}%  Top-5 {te_top5 * 100:.2f}%  "
        f"({result['minutes']} min)"
    )
    return result


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def collect_results() -> list[dict]:
    results = []
    for path in sorted(RESULTS_DIR.glob("*/metrics.json")):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    return results


def write_summary(results: list[dict]) -> Path:
    """Write SUMMARY.md: one row per configuration, mean ± SD over seeds."""
    by_config: dict[str, list[dict]] = {}
    for r in results:
        by_config.setdefault(r["config"], []).append(r)

    order = [name for name in CONFIGS if name in by_config]
    baseline = by_config.get("full")
    baseline_mean = statistics.fmean(r["test_top1"] for r in baseline) if baseline else None

    def welch(a: list[float], b: list[float]) -> tuple[float, float]:
        """Welch t-test and Cohen's d for two independent sets of seeds."""
        if len(a) < 2 or len(b) < 2:
            return float("nan"), float("nan")
        try:
            from scipy import stats
        except ImportError:
            return float("nan"), float("nan")
        res = stats.ttest_ind(a, b, equal_var=False)
        pooled = math.sqrt((statistics.variance(a) + statistics.variance(b)) / 2)
        d = (statistics.fmean(a) - statistics.fmean(b)) / pooled if pooled else float("nan")
        return float(res.pvalue), d

    lines = [
        "# Controlled ablation (Table 4)",
        "",
        "One component removed at a time from the V3 configuration; all other "
        "training settings identical.",
        "Checkpoint selected on the validation split, evaluated on the 3,742-video "
        "AUTSL test split.",
        "",
        "`Δ` is the change in mean Top-1 against the full model, `p` a Welch "
        "t-test against it over seeds, and `d` Cohen's d. The published V3 "
        "checkpoint scores 86.50% on the same split; it is a single run, and "
        "Section 3.1 of the manuscript records that it was selected with test "
        "information, so it is not directly comparable to these means.",
        "",
        "| Configuration | Params | Top-1 (%) | Top-5 (%) | Δ | p | d | Val (%) | "
        "Epochs to 70% val | Seeds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(values: list[float], scale: float = 100.0, digits: int = 2) -> str:
        scaled = [v * scale for v in values]
        if len(scaled) == 1:
            return f"{scaled[0]:.{digits}f}"
        return f"{statistics.fmean(scaled):.{digits}f} ± {statistics.stdev(scaled):.{digits}f}"

    for name in order:
        runs = sorted(by_config[name], key=lambda r: r["seed"])
        top1 = [r["test_top1"] for r in runs]
        mean_top1 = statistics.fmean(top1)
        delta = (
            "—"
            if baseline_mean is None or name == "full"
            else f"{(mean_top1 - baseline_mean) * 100:+.2f}"
        )
        thresholds = [
            r[f"epochs_to_{int(CONVERGENCE_THRESHOLD * 100)}pct_val"]
            for r in runs
            if r.get(f"epochs_to_{int(CONVERGENCE_THRESHOLD * 100)}pct_val")
        ]
        reached = f"{statistics.fmean(thresholds):.1f}" if thresholds else "not reached"
        if name == "full" or baseline is None:
            p_txt, d_txt = "—", "—"
        else:
            p_val, d_val = welch(top1, [r["test_top1"] for r in baseline])
            p_txt = "—" if p_val != p_val else (f"{p_val:.3f}" if p_val >= 0.001 else "<0.001")
            d_txt = "—" if d_val != d_val else f"{d_val:+.2f}"
        lines.append(
            f"| {runs[0]['label']} | {runs[0]['params']:,} | "
            f"{fmt(top1)} | {fmt([r['test_top5'] for r in runs])} | {delta} | "
            f"{p_txt} | {d_txt} | "
            f"{fmt([r['best_val_acc'] for r in runs])} | {reached} | {len(runs)} |"
        )

    lines += [
        "",
        "## Per-run detail",
        "",
        "| Configuration | Seed | Top-1 (%) | Top-5 (%) | Best val (%) | Best epoch | Minutes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in order:
        for r in sorted(by_config[name], key=lambda r: r["seed"]):
            lines.append(
                f"| {r['config']} | {r['seed']} | {r['test_top1'] * 100:.2f} | "
                f"{r['test_top5'] * 100:.2f} | {r['best_val_acc'] * 100:.2f} | "
                f"{r['best_epoch']} | {r['minutes']} |"
            )

    lines += [
        "",
        "Generated by `ml/scripts/revision/run_all.py`. Per-sample test "
        "probabilities for every run are in the same directories, so the "
        "calibration and McNemar analyses need no retraining.",
        "",
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "SUMMARY.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--weak_weight", type=float, default=2.5)
    # With --preload the data is already in memory, so 0 workers.
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="stream from shards instead of RAM (much slower under shuffle)",
    )
    parser.add_argument("--cpu", action="store_true", help="force CPU training")
    parser.add_argument("--force", action="store_true", help="re-run completed runs")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--summary-only", action="store_true", help="only re-aggregate")
    args = parser.parse_args()

    if args.summary_only:
        print("wrote", write_summary(collect_results()))
        return 0

    check_parity_with_released_model()
    print("ablation 'full' matches the released architecture (960,098 parameters)")

    if not (DATA_DIR / "holistic_cache_T50").is_dir():
        print(
            f"landmark cache not found at {DATA_DIR / 'holistic_cache_T50'}.\n"
            "Build it first: python ml/scripts/build_holistic_cache.py",
            file=sys.stderr,
        )
        return 1

    if not torch.cuda.is_available() and not args.cpu:
        print(
            "CUDA is not available. Training on CPU takes many hours per run; "
            "pass --cpu to proceed anyway.",
            file=sys.stderr,
        )
        return 1

    planned = [(CONFIGS[name], seed) for name in args.configs for seed in args.seeds]
    print(f"{len(planned)} run(s) planned: {args.configs} x seeds {args.seeds}\n")

    for config, seed in planned:
        done = RESULTS_DIR / f"{config.name}_seed{seed}" / "metrics.json"
        if done.exists() and not args.force:
            print(f"skipping {config.name} seed {seed} (already done)")
            continue
        run_one(config, seed, args)

    path = write_summary(collect_results())
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    raise SystemExit(main())
