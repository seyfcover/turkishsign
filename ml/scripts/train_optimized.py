import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

# Visualization imports
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

matplotlib.use("Agg")  # Set non-interactive backend
import matplotlib.pyplot as plt

try:
    import seaborn as sns

    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


# --- repository layout ------------------------------------------------------
# Run from anywhere: paths are resolved against the repository, not the CWD.
_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = _SCRIPT_DIR.parents[1]
DATA_DIR = REPO_DIR / "data"
CHECKPOINT_DIR = REPO_DIR / "ml" / "checkpoints"
sys.path.insert(0, str(REPO_DIR / "ml" / "src"))

from tsl.dataset import AUTSLHolisticCacheDataset
from tsl.model import CNN_FPM_BiLSTM_Att


def _topk_correct(logits: torch.Tensor, y: torch.Tensor, k: int) -> int:
    k = int(k)
    if k <= 1:
        return int((logits.argmax(dim=1) == y).sum().item())
    _, pred = torch.topk(logits, k=min(k, logits.shape[1]), dim=1)
    return int(pred.eq(y.view(-1, 1)).any(dim=1).sum().item())


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, amp: bool = True):
    model.train()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total = 0

    for xb, yb in tqdm(loader, desc="train", leave=False):
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None and amp and device.type == "cuda":
            try:
                autocast_ctx = torch.amp.autocast("cuda")
            except Exception:
                autocast_ctx = torch.cuda.amp.autocast()
            with autocast_ctx:
                logits, _ = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        bs = int(xb.size(0))
        total_loss += float(loss.item()) * bs
        total_top1 += _topk_correct(logits, yb, k=1)
        total_top5 += _topk_correct(logits, yb, k=5)
        total += bs

    return total_loss / max(1, total), total_top1 / max(1, total), total_top5 / max(1, total)


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    y_all = []
    p1_all = []
    p5_all = []
    for xb, yb in tqdm(loader, desc="predict", leave=False):
        xb = xb.to(device)
        logits, _ = model(xb)
        p1 = logits.argmax(dim=1)
        p5 = torch.topk(logits, k=min(5, int(logits.shape[1])), dim=1).indices
        y_all.append(yb.cpu().numpy())
        p1_all.append(p1.cpu().numpy())
        p5_all.append(p5.cpu().numpy())

    y = np.concatenate(y_all, axis=0).astype(np.int64)
    p1 = np.concatenate(p1_all, axis=0).astype(np.int64)
    p5 = np.concatenate(p5_all, axis=0).astype(np.int64)
    return y, p1, p5


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total = 0

    for xb, yb in tqdm(loader, desc="eval", leave=False):
        xb = xb.to(device)
        yb = yb.to(device)
        logits, _ = model(xb)
        loss = criterion(logits, yb)

        bs = int(xb.size(0))
        total_loss += float(loss.item()) * bs
        total_top1 += _topk_correct(logits, yb, k=1)
        total_top5 += _topk_correct(logits, yb, k=5)
        total += bs

    return total_loss / max(1, total), total_top1 / max(1, total), total_top5 / max(1, total)


def _make_class_weights(train_ds: AUTSLHolisticCacheDataset, num_classes: int) -> torch.Tensor:
    if isinstance(train_ds, Subset):
        base = train_ds.dataset
        idxs = train_ds.indices
        counts = Counter()
        for i in idxs:
            # base[i] -> (x, y)
            y = int(base[int(i)][1])
            counts[y] += 1
    else:
        counts = Counter(train_ds.iter_all_labels())

    class_counts = np.zeros((int(num_classes),), dtype=np.float32)
    for c in range(int(num_classes)):
        class_counts[c] = float(counts.get(int(c), 0))
    class_counts = np.clip(class_counts, 1.0, None)
    w = float(class_counts.max()) / class_counts
    return torch.tensor(w, dtype=torch.float32)


def plot_training_history(history, output_dir):
    epochs = range(1, len(history["train_loss"]) + 1)

    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_loss"], label="Training Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "training_loss.png"))
    plt.close()

    # Plot Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_acc"], label="Training Accuracy")
    plt.plot(epochs, history["val_acc"], label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "training_accuracy.png"))
    plt.close()
    print(f"Training history plots saved to {output_dir}")


def plot_confusion_matrix(cm, output_dir):
    plt.figure(figsize=(20, 20))  # Large figure for many classes
    if HAS_SEABORN:
        sns.heatmap(
            cm, annot=False, fmt="d", cmap="Blues", cbar=True
        )  # annot=False because densely populated
    else:
        plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        plt.colorbar()

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()
    print(f"Confusion matrix plot saved to {output_dir}")


def main():
    ap = argparse.ArgumentParser()
    # Resolved against the repository, so the CWD does not matter.
    default_cache = os.path.join(DATA_DIR, "holistic_cache_T50")
    default_model_dir = os.path.join(CHECKPOINT_DIR, "autsl_t50_optimized")

    ap.add_argument("--cache_root", default=default_cache)
    ap.add_argument("--target_len", type=int, default=50)
    ap.add_argument("--model_dir", default=default_model_dir)
    # Optimized defaults: more epochs, logic handled by early stopping
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--no_mask", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_class_weights", action="store_true")
    ap.add_argument("--val_on_train", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export_test", action="store_true")
    ap.add_argument("--export_dir", default=None)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--ckpt_path", default=None)
    # Increased patience for scheduler to have time to work
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--limit_train", type=int, default=None)
    ap.add_argument("--limit_val", type=int, default=None)
    ap.add_argument("--limit_test", type=int, default=None)
    # New argument for label smoothing
    ap.add_argument("--label_smoothing", type=float, default=0.1)

    args = ap.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)

    include_mask = not bool(args.no_mask)
    train_ds = AUTSLHolisticCacheDataset(
        args.cache_root, split="train", target_len=int(args.target_len), include_mask=include_mask
    )
    val_ds = AUTSLHolisticCacheDataset(
        args.cache_root, split="val", target_len=int(args.target_len), include_mask=include_mask
    )
    test_ds = AUTSLHolisticCacheDataset(
        args.cache_root, split="test", target_len=int(args.target_len), include_mask=include_mask
    )

    if args.limit_train is not None:
        n = min(int(args.limit_train), len(train_ds))
        rng = np.random.default_rng(int(args.seed))
        idxs = rng.permutation(len(train_ds))[:n].tolist()
        train_ds = Subset(train_ds, idxs)
    if args.limit_val is not None:
        n = min(int(args.limit_val), len(val_ds))
        rng = np.random.default_rng(int(args.seed) + 1)
        idxs = rng.permutation(len(val_ds))[:n].tolist()
        val_ds = Subset(val_ds, idxs)
    if args.limit_test is not None:
        n = min(int(args.limit_test), len(test_ds))
        rng = np.random.default_rng(int(args.seed) + 2)
        idxs = rng.permutation(len(test_ds))[:n].tolist()
        test_ds = Subset(test_ds, idxs)

    if bool(args.val_on_train):
        val_ds = train_ds

    if isinstance(train_ds, Subset):
        base_train = train_ds.dataset
    else:
        base_train = train_ds
    num_classes = base_train.get_num_classes()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=pin_memory,
    )

    sample_x, _ = train_ds[0]
    input_dim = int(sample_x.shape[1])

    print(
        f"cache_root={args.cache_root} T={int(args.target_len)} include_mask={include_mask} | "
        f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} | input_dim={input_dim} num_classes={num_classes}",
        flush=True,
    )
    print(
        f"device={device} cuda_available={torch.cuda.is_available()} cuda_device_count={torch.cuda.device_count()}",
        flush=True,
    )

    model = CNN_FPM_BiLSTM_Att(
        input_dim=input_dim, num_classes=int(num_classes), dropout=float(args.dropout)
    ).to(device)

    # Use Label Smoothing if possible
    if bool(args.no_class_weights):
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    else:
        class_weights = _make_class_weights(train_ds, num_classes=num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    # Use AdamW instead of Adam for better weight decay handling
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-2)

    # Add Learning Rate Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",  # We want to maximize validation accuracy
        factor=0.5,  # Reduce LR by half
        patience=3,  # If not improved for 3 epochs
        verbose=True,
        min_lr=1e-6,
    )

    amp_enabled = (not bool(args.no_amp)) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_val_top1 = -1.0
    best_path = (
        str(args.ckpt_path)
        if args.ckpt_path
        else os.path.join(args.model_dir, "best_autsl_model.pt")
    )
    bad_epochs = 0

    # Track history
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    if not bool(args.eval_only):
        print(f"Starting training for {args.epochs} epochs with AdamW and ReduceLROnPlateau...")
        for epoch in range(1, int(args.epochs) + 1):
            start_time = time.time()
            tr_loss, tr_top1, tr_top5 = train_one_epoch(
                model, train_loader, criterion, optimizer, device, scaler=scaler, amp=amp_enabled
            )
            va_loss, va_top1, va_top5 = eval_epoch(model, val_loader, criterion, device)

            # Record history
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_top1)
            history["val_acc"].append(va_top1)

            # Update scheduler
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(va_top1)

            elapsed = time.time() - start_time
            print(
                f"Epoch {epoch:03d}/{args.epochs} [{elapsed:.1f}s] lr={current_lr:.1e} | "
                f"train loss={tr_loss:.4f} top1={tr_top1:.4f} | "
                f"val loss={va_loss:.4f} top1={va_top1:.4f}",
                flush=True,
            )

            if va_top1 > best_val_top1:
                # Improvement
                print(f"  --> New best model! (Old: {best_val_top1:.4f} -> New: {va_top1:.4f})")
                best_val_top1 = float(va_top1)

                if os.path.isfile(best_path):
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    backup_path = os.path.join(
                        os.path.dirname(best_path), f"best_autsl_model_backup_{ts}.pt"
                    )
                    try:
                        os.replace(best_path, backup_path)
                    except OSError:
                        pass

                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "input_dim": input_dim,
                        "num_classes": int(num_classes),
                        "target_len": int(args.target_len),
                        "include_mask": bool(include_mask),
                        "best_acc": best_val_top1,
                    },
                    best_path,
                )
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= int(args.patience):
                    print(
                        f"Early stopping at epoch {epoch}. No improvement for {args.patience} epochs."
                    )
                    break

        # Plot training history after training loop
        plot_training_history(history, args.model_dir)

    if os.path.isfile(best_path):
        try:
            ckpt = torch.load(best_path, map_location=device, weights_only=True)
        except TypeError:
            ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        print(f"Loaded best model from {best_path} with acc {ckpt.get('best_acc', 'N/A')}")

    if bool(args.eval_only):
        va_loss, va_top1, va_top5 = eval_epoch(model, val_loader, criterion, device)
        print(f"VAL | loss={va_loss:.4f} top1={va_top1:.4f} top5={va_top5:.4f}")

    te_loss, te_top1, te_top5 = eval_epoch(model, test_loader, criterion, device)
    print(f"TEST | loss={te_loss:.4f} top1={te_top1:.4f} top5={te_top5:.4f}")

    if (
        bool(args.export_test) or True
    ):  # Always export visual results if possible, user requested visuals
        out_dir = str(args.export_dir) if args.export_dir else str(args.model_dir)
        os.makedirs(out_dir, exist_ok=True)

        y, p1, p5 = predict_all(model, test_loader, device)
        np.save(os.path.join(out_dir, "test_y.npy"), y)
        np.save(os.path.join(out_dir, "test_pred.npy"), p1)
        np.save(os.path.join(out_dir, "test_top5.npy"), p5)

        ncls = int(num_classes)
        cm = np.bincount((y * ncls + p1).astype(np.int64), minlength=ncls * ncls).reshape(
            ncls, ncls
        )
        np.save(os.path.join(out_dir, "test_confusion.npy"), cm.astype(np.int64))

        # Safe division
        support = cm.sum(axis=1).astype(np.int64)
        correct = np.diag(cm).astype(np.int64)
        acc = np.divide(correct, np.maximum(1, support)).astype(np.float32)

        with open(
            os.path.join(out_dir, "test_per_class_acc.csv"), "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.writer(f)
            w.writerow(["class", "acc", "support", "correct"])
            for c in range(ncls):
                w.writerow([int(c), float(acc[c]), int(support[c]), int(correct[c])])

        # Plot confusion matrix
        plot_confusion_matrix(cm, out_dir)


if __name__ == "__main__":
    main()
