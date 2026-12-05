import argparse
import csv
import json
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
# 1. Augmentation Pipeline (ayrı sınıf — single responsibility)
# -----------------------------------------------------------------------------
class CoordinateAugmentor:
    """
    Koordinat tabanlı landmark verisine güvenli augmentation uygular.
    Shape: (T, N, 3) veya düzleştirilmemiş herhangi bir (..., 3) yapısı.
    """

    def __init__(
        self,
        rotation_deg: float = 7.0,
        scale_range: tuple = (0.97, 1.03),
        noise_std: float = 0.0015,
    ):
        self.rotation_deg = rotation_deg
        self.scale_range = scale_range
        self.noise_std = noise_std

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """
        X: (T, D) şeklinde düzleştirilmiş koordinat dizisi.
           D'nin 3'ün katı olması beklenir (x, y, z tripletleri).
        """
        X_aug = X.copy().astype(np.float32)
        T, D = X_aug.shape

        # Shape kontrolü — D 3'ün katı değilse augmentation atlanır
        if D % 3 != 0:
            return X_aug

        # (T, D) → (T, D//3, 3) yeniden şekillendir
        X3 = X_aug.reshape(T, D // 3, 3)

        # A. Kontrollü Rotasyon (Z ekseni etrafında +/- rotation_deg derece)
        theta = np.deg2rad(np.random.uniform(-self.rotation_deg, self.rotation_deg))
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)

        valid_mask = np.isfinite(X3)
        if valid_mask.any():
            # Sadece geçerli (finite) noktaların merkezini hesapla
            valid_points = X3[valid_mask.all(axis=-1)]
            if len(valid_points) > 0:
                center = valid_points.mean(axis=0)  # (3,)
                X3 = X3 - center  # broadcast
                X3 = (R @ X3.reshape(-1, 3).T).T.reshape(T, D // 3, 3)
                X3 = X3 + center

        # B. Ölçeklendirme
        scale = np.random.uniform(*self.scale_range)
        X3 *= scale

        # C. Hafif Gaussian gürültü
        noise = np.random.normal(0, self.noise_std, X3.shape).astype(np.float32)
        X3 += noise

        return X3.reshape(T, D).astype(np.float32)


# -----------------------------------------------------------------------------
# 2. Augmentation Uygulanmış Dataset Sınıfı
# -----------------------------------------------------------------------------
class AugmentedAUTSLDataset(AUTSLHolisticCacheDataset):
    """
    Zayıf sınıflara yüksek, diğerlerine düşük olasılıkla augmentation uygular.
    Augmentation sorumluluğu CoordinateAugmentor'a devredilmiştir.
    """

    # Analizlere göre %60 altında kalan kritik sınıflar
    DEFAULT_PROBLEMATIC_CLASSES = {
        144,
        217,
        47,
        51,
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
        205,
        81,
        216,
    }

    def __init__(
        self,
        *args,
        problematic_classes: set | None = None,
        aug_prob_weak: float = 0.8,
        aug_prob_normal: float = 0.2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.problematic_classes = (
            problematic_classes
            if problematic_classes is not None
            else self.DEFAULT_PROBLEMATIC_CLASSES
        )
        self.aug_prob_weak = aug_prob_weak
        self.aug_prob_normal = aug_prob_normal
        self.augmentor = CoordinateAugmentor()

    def __getitem__(self, idx: int):
        shard_idx, local_idx = self._find_shard(int(idx))
        self._load_shard(shard_idx)

        X = self._loaded["X"][local_idx]  # (T, N, 3) ya da (T, D)
        M = self._loaded["M"][local_idx]
        y = int(self._loaded["y"][local_idx])

        T = int(X.shape[0])
        x_flat = X.reshape(T, -1).astype(np.float32)  # (T, D)

        # Augmentation yalnızca eğitim split'inde uygulanır
        if self.split == "train":
            prob = self.aug_prob_weak if y in self.problematic_classes else self.aug_prob_normal
            if np.random.rand() < prob:
                x_flat = self.augmentor(x_flat)

        if self.include_mask:
            x = np.concatenate([x_flat, M.astype(np.float32)], axis=1)
        else:
            x = x_flat

        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


# -----------------------------------------------------------------------------
# 3. Yardımcı Fonksiyonlar
# -----------------------------------------------------------------------------
def _topk_correct(logits: torch.Tensor, y: torch.Tensor, k: int) -> int:
    if k <= 1:
        return int((logits.argmax(dim=1) == y).sum().item())
    _, pred = torch.topk(logits, k=min(k, logits.shape[1]), dim=1)
    return int(pred.eq(y.view(-1, 1)).any(dim=1).sum().item())


def build_class_weights(
    num_classes: int,
    problematic_classes: set,
    weak_weight: float = 2.5,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Sınıf ağırlık vektörünü oluşturur."""
    weights = torch.ones(num_classes, device=device)
    for cls_id in problematic_classes:
        if 0 <= cls_id < num_classes:
            weights[cls_id] = weak_weight
    return weights


# -----------------------------------------------------------------------------
# 4. Eğitim ve Değerlendirme Adımları
# -----------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float, float]:
    model.train()
    total_loss, total_top1, total_top5, total = 0.0, 0, 0, 0

    for xb, yb in tqdm(loader, desc="Train", leave=False):
        xb, yb = xb.to(device), yb.to(device)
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
        total_top1 += _topk_correct(logits, yb, 1)
        total_top5 += _topk_correct(logits, yb, 5)
        total += bs

    return total_loss / total, total_top1 / total, total_top5 / total


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss, total_top1, total_top5, total = 0.0, 0, 0, 0

    for xb, yb in tqdm(loader, desc="Eval", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        logits, _ = model(xb)
        loss = criterion(logits, yb)

        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        total_top1 += _topk_correct(logits, yb, 1)
        total_top5 += _topk_correct(logits, yb, 5)
        total += bs

    return total_loss / total, total_top1 / total, total_top5 / total


# -----------------------------------------------------------------------------
# 5. Kayıt ve Görselleştirme
# -----------------------------------------------------------------------------
def save_history(history: dict, model_dir: str) -> None:
    """History'yi hem JSON hem de CSV olarak kaydeder."""
    # JSON
    json_path = os.path.join(model_dir, "training_history.json")
    with open(json_path, "w") as f:
        json.dump(history, f, indent=2)

    # CSV
    csv_path = os.path.join(model_dir, "training_history.csv")
    keys = list(history.keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + keys)
        for i, vals in enumerate(zip(*[history[k] for k in keys]), start=1):
            writer.writerow([i] + list(vals))

    print(f"  History kaydedildi → {json_path}, {csv_path}")


def plot_history(history: dict, model_dir: str) -> None:
    """Loss ve Accuracy grafiklerini kaydeder."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_title("Loss History")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Val")
    axes[1].set_title("Top-1 Accuracy History")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    out_path = os.path.join(model_dir, "training_history.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Grafik kaydedildi → {out_path}")


# -----------------------------------------------------------------------------
# 6. Main
# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="AUTSL v3 Augmented Training")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    # NOT: label_smoothing kaldırıldı — weighted loss ile birlikte
    # kullanımı loss ölçeğini bozabilir. Yalnızca birini kullanın.
    # Gerekirse aşağıdaki flag ile açabilirsiniz:
    ap.add_argument(
        "--label_smoothing",
        type=float,
        default=0.0,
        help="Weighted loss ile aynı anda kullanmayın (0 önerilir).",
    )
    ap.add_argument(
        "--weak_weight", type=float, default=2.5, help="Zayıf sınıflar için loss ağırlığı çarpanı."
    )
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    # ------------------------------------------------------------------
    model_dir = os.path.join(CHECKPOINT_DIR, "autsl_v3_augmented")
    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # ------------------------------------------------------------------
    # Dataset & DataLoader
    # ------------------------------------------------------------------
    cache_root = os.path.join(DATA_DIR, "holistic_cache_T50")

    train_ds = AugmentedAUTSLDataset(cache_root, split="train", target_len=50, include_mask=True)
    val_ds = AUTSLHolisticCacheDataset(cache_root, split="val", target_len=50, include_mask=True)
    test_ds = AUTSLHolisticCacheDataset(cache_root, split="test", target_len=50, include_mask=True)

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,  # test loader için de aktif
        persistent_workers=(args.num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    NUM_CLASSES = 226
    model = CNN_FPM_BiLSTM_Att(
        input_dim=300,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
    ).to(device)

    # ------------------------------------------------------------------
    # Loss — weighted CE (label_smoothing varsayılan 0)
    # ------------------------------------------------------------------
    weights = build_class_weights(
        NUM_CLASSES,
        train_ds.problematic_classes,
        weak_weight=args.weak_weight,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=args.label_smoothing,
    )

    # ------------------------------------------------------------------
    # Optimizer & Scheduler
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4, verbose=True
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # ------------------------------------------------------------------
    # Eğitim Döngüsü
    # ------------------------------------------------------------------
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_top5": [],
        "val_top5": [],
        "lr": [],
    }
    best_acc = 0.0
    best_ckpt = os.path.join(model_dir, "best_model_v3.pt")

    print(
        f"\n🚀 Eğitim Başlıyor!"
        f"\n   Device       : {device}"
        f"\n   AMP          : {use_amp}"
        f"\n   Epochs       : {args.epochs}"
        f"\n   Batch Size   : {args.batch_size}"
        f"\n   Zayıf Sınıf  : {len(train_ds.problematic_classes)}"
        f"\n   Model Dir    : {model_dir}\n"
    )

    for epoch in range(1, args.epochs + 1):
        curr_lr = optimizer.param_groups[0]["lr"]

        tr_loss, tr_acc, tr_top5 = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        va_loss, va_acc, va_top5 = eval_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["train_top5"].append(tr_top5)
        history["val_top5"].append(va_top5)
        history["lr"].append(curr_lr)

        scheduler.step(va_acc)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | LR: {curr_lr:.2e} "
            f"| Loss {tr_loss:.4f}/{va_loss:.4f} "
            f"| Top1 {tr_acc:.4f}/{va_acc:.4f} "
            f"| Top5 {tr_top5:.4f}/{va_top5:.4f}"
        )

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": va_acc,
                    "args": vars(args),
                    # Metadata for inference
                    "input_dim": 300,
                    "num_classes": NUM_CLASSES,
                    "target_len": 50,
                    "include_mask": True,
                },
                best_ckpt,
            )
            print(f"  ⭐ Yeni en iyi model kaydedildi (val_acc={va_acc:.4f})")

    # ------------------------------------------------------------------
    # Sonuçları Kaydet
    # ------------------------------------------------------------------
    save_history(history, model_dir)
    plot_history(history, model_dir)

    # ------------------------------------------------------------------
    # Test Seti Değerlendirmesi (en iyi model ile)
    # ------------------------------------------------------------------
    print("\n📊 Test seti değerlendirmesi yapılıyor (best_model)...")
    checkpoint = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Test için loss ağırlıksız hesapla (saf performans ölçümü)
    test_criterion = nn.CrossEntropyLoss()
    te_loss, te_acc, te_top5 = eval_epoch(model, test_loader, test_criterion, device)
    print(f"Test Sonucu | Loss: {te_loss:.4f} | Top1: {te_acc:.4f} | Top5: {te_top5:.4f}")

    # Test sonucunu da history dosyasına ekle
    test_results = {"test_loss": te_loss, "test_top1": te_acc, "test_top5": te_top5}
    results_path = os.path.join(model_dir, "test_results.json")
    with open(results_path, "w") as f:
        json.dump(test_results, f, indent=2)
    print(f"Test sonuçları → {results_path}")

    print(f"\n✅ Her şey tamamlandı. Çıktılar: {model_dir}")


if __name__ == "__main__":
    main()
