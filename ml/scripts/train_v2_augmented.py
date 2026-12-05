import argparse
import csv
import os
import sys
from pathlib import Path

# Görselleştirme araçları
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

matplotlib.use("Agg")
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


# -----------------------------------------------------------------------------
# 1. Augmentation Uygulanmış Dataset Sınıfı
# -----------------------------------------------------------------------------
class AugmentedAUTSLDataset(AUTSLHolisticCacheDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # %60'ın altında kalarak ezberlenen zayıf sınıflar
        self.problematic_classes = {
            144,
            217,
            47,
            51,
            124,
            68,
            6,
            8,
            97,
            111,
            147,
            172,
            150,
            100,
            122,
            175,
        }

    def _augment(self, X):
        """X shape: (T, 75, 3) - Orijinal veriyi bozmadan bükme işlemi yapar."""
        X_aug = X.copy()

        # A. Rastgele Döndürme (Z-ekseni) +/- 10 derece
        theta = np.deg2rad(np.random.uniform(-10, 10))
        c, s = np.cos(theta), np.sin(theta)
        R = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))

        # Verinin merkezini bulup döndürme işlemini uygula
        valid_mask = np.isfinite(X_aug)
        if valid_mask.any():
            center = np.nanmean(X_aug.reshape(-1, 3), axis=0)
            X_aug = X_aug - center
            X_aug = np.dot(X_aug, R.T)
            X_aug = X_aug + center

        # B. Rastgele Ölçeklendirme (Scaling) +/- 5%
        scale = np.random.uniform(0.95, 1.05)
        X_aug *= scale

        # C. Gaussian Noise
        noise = np.random.normal(0, 0.002, X_aug.shape).astype(np.float32)
        X_aug += noise

        return X_aug.astype(np.float32)

    def __getitem__(self, idx: int):
        shard_idx, local_idx = self._find_shard(int(idx))
        self._load_shard(shard_idx)

        X = self._loaded["X"][local_idx]  # (T,75,3)
        M = self._loaded["M"][local_idx]  # (T,75)
        y = int(self._loaded["y"][local_idx])

        # Eğitim modunda ve sorunlu sınıftaysa %80 ihtimalle bük
        if self.split == "train" and y in self.problematic_classes:
            if np.random.rand() < 0.8:
                X = self._augment(X)

        T = int(X.shape[0])
        x_flat = X.reshape(T, -1)

        if self.include_mask:
            m_flat = M.astype(np.float32)
            x = np.concatenate([x_flat, m_flat], axis=1).astype(np.float32)
        else:
            x = x_flat.astype(np.float32)

        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


# -----------------------------------------------------------------------------
# 2. Yardımcı Fonksiyonlar ve Metrikler
# -----------------------------------------------------------------------------
def _topk_correct(logits, y, k):
    if k <= 1:
        return int((logits.argmax(dim=1) == y).sum().item())
    _, pred = torch.topk(logits, k=min(k, logits.shape[1]), dim=1)
    return int(pred.eq(y.view(-1, 1)).any(dim=1).sum().item())


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, amp=True):
    model.train()
    total_loss, total_top1, total_top5, total = 0.0, 0, 0, 0
    for xb, yb in tqdm(loader, desc="train", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler and amp:
            with torch.amp.autocast("cuda"):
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

        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        total_top1 += _topk_correct(logits, yb, 1)
        total_top5 += _topk_correct(logits, yb, 5)
        total += bs
    return total_loss / total, total_top1 / total, total_top5 / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_top1, total_top5, total = 0.0, 0, 0, 0
    for xb, yb in tqdm(loader, desc="eval", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        logits, _ = model(xb)
        loss = criterion(logits, yb)
        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        total_top1 += _topk_correct(logits, yb, 1)
        total_top5 += _topk_correct(logits, yb, 5)
        total += bs
    return total_loss / total, total_top1 / total, total_top5 / total


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    y_all, p1_all, p5_all = [], [], []
    for xb, yb in tqdm(loader, desc="predict", leave=False):
        xb = xb.to(device)
        logits, _ = model(xb)
        p1 = logits.argmax(dim=1)
        p5 = torch.topk(logits, k=min(5, int(logits.shape[1])), dim=1).indices
        y_all.append(yb.cpu().numpy())
        p1_all.append(p1.cpu().numpy())
        p5_all.append(p5.cpu().numpy())
    return np.concatenate(y_all), np.concatenate(p1_all), np.concatenate(p5_all)


# -----------------------------------------------------------------------------
# 3. Görselleştirme Fonksiyonları
# -----------------------------------------------------------------------------
def plot_training_history(history, output_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.title("Loss History")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.title("Accuracy History")
    plt.legend()
    plt.grid(True)

    plt.savefig(os.path.join(output_dir, "training_history.png"))
    plt.close()


def plot_confusion_matrix(cm, output_dir):
    plt.figure(figsize=(20, 20))
    if HAS_SEABORN:
        sns.heatmap(cm, annot=False, cmap="Blues")
    else:
        plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()


# -----------------------------------------------------------------------------
# 4. Main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num_workers", type=int, default=4)  # Default to 4 workers for RTX 3050 Ti
    ap.add_argument("--dropout", type=float, default=0.5)  # Overfitting için artırıldı
    ap.add_argument("--weight_decay", type=float, default=0.05)  # Overfitting için artırıldı
    ap.add_argument("--label_smoothing", type=float, default=0.15)
    args = ap.parse_args()

    model_dir = os.path.join(CHECKPOINT_DIR, "autsl_augmented_v2")
    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # Optimize CUDNN for fixed input sizes
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"   Memory Usage: {torch.cuda.memory_allocated(0) / 1024**2:.1f}MB / {torch.cuda.get_device_properties(0).total_memory / 1024**2:.1f}MB"
        )
    else:
        print("⚠️ Warning: running on CPU. Training will be slow.")

    # Dataset Yükleme
    cache_root = os.path.join(DATA_DIR, "holistic_cache_T50")
    train_ds = AugmentedAUTSLDataset(cache_root, split="train", target_len=50, include_mask=True)
    val_ds = AUTSLHolisticCacheDataset(cache_root, split="val", target_len=50, include_mask=True)
    test_ds = AUTSLHolisticCacheDataset(cache_root, split="test", target_len=50, include_mask=True)

    # Use pinned memory for faster host-to-device transfer
    use_pin_memory = device.type == "cuda"
    num_workers = args.num_workers
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    # Model ve Optimizer
    model = CNN_FPM_BiLSTM_Att(input_dim=300, num_classes=226, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0

    print(f"Eğitim başlıyor... Zayıf sınıflar: {train_ds.problematic_classes}")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _ = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        va_loss, va_acc, va_top5 = eval_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        scheduler.step(va_acc)
        print(f"Epoch {epoch:02d} | Train Acc: {tr_acc:.4f} | Val Acc: {va_acc:.4f}")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), os.path.join(model_dir, "best_model.pt"))
            print("  --> Best Model Saved!")

    # Final Analiz ve Grafik Çizimi
    plot_training_history(history, model_dir)

    # Test Performansı ve Confusion Matrix
    y_true, y_pred, _ = predict_all(model, test_loader, device)
    cm = np.bincount((y_true * 226 + y_pred).astype(np.int64), minlength=226 * 226).reshape(
        226, 226
    )
    plot_confusion_matrix(cm, model_dir)

    # Per-Class Accuracy CSV Kaydı
    support = cm.sum(axis=1)
    correct = np.diag(cm)
    accs = np.divide(correct, np.maximum(1, support))
    with open(os.path.join(model_dir, "test_per_class.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["class", "acc", "support"])
        for i, a in enumerate(accs):
            w.writerow([i, a, support[i]])

    print(f"Tüm analizler {model_dir} dizinine kaydedildi.")


if __name__ == "__main__":
    main()
