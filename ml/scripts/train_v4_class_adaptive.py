import argparse
import csv
import json
import os
import sys
from pathlib import Path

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
# 1. Augmentation Pipeline
# -----------------------------------------------------------------------------
class CoordinateAugmentor:
    """
    Koordinat tabanlı landmark verisine güvenli augmentation uygular.
    Input shape: (T, D) — D'nin 3'ün katı olması beklenir.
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
        X_aug = X.copy().astype(np.float32)
        T, D = X_aug.shape

        if D % 3 != 0:
            return X_aug

        X3 = X_aug.reshape(T, D // 3, 3)

        # A. Kontrollü Rotasyon (Z ekseni etrafında)
        theta = np.deg2rad(np.random.uniform(-self.rotation_deg, self.rotation_deg))
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)

        valid_mask = np.isfinite(X3)
        if valid_mask.any():
            valid_points = X3[valid_mask.all(axis=-1)]
            if len(valid_points) > 0:
                center = valid_points.mean(axis=0)
                X3 = X3 - center
                X3 = (R @ X3.reshape(-1, 3).T).T.reshape(T, D // 3, 3)
                X3 = X3 + center

        # B. Ölçeklendirme
        scale = np.random.uniform(*self.scale_range)
        X3 *= scale

        # C. Hafif Gaussian gürültü
        X3 += np.random.normal(0, self.noise_std, X3.shape).astype(np.float32)

        return X3.reshape(T, D).astype(np.float32)


# -----------------------------------------------------------------------------
# 2. Dataset
# -----------------------------------------------------------------------------
class AugmentedAUTSLDataset(AUTSLHolisticCacheDataset):
    """
    V4 güncellemesi:
    - Artık iyileşen sınıflar (68, 81, 122, 175, 216) listeden çıkarıldı.
    - V3'te collateral damage yiyen sınıflar (17, 37, 74, 131, 161, 171, 183, 192) eklendi.
    - Hâlâ kronik zayıf olan sınıflar (124, 140) de eklendi.
    - Collateral sınıflara daha düşük aug prob veriliyor (karışmasın diye).
    """

    # V3'te iyileşti → listeden çıkarıldı: 68, 81, 122, 175, 216
    # V3'te zarar gördü → eklendi: 17, 37, 74, 131, 161, 171, 183, 192
    # Kronik zayıf → eklendi: 124, 140
    PROBLEMATIC_CLASSES = {
        6,
        8,
        17,
        37,
        47,
        51,
        74,
        97,
        100,
        111,
        124,
        131,
        140,
        144,
        147,
        150,
        161,
        171,
        172,
        183,
        192,
        205,
        217,
    }

    # Collateral damage sınıfları — augmentation zarar verdi,
    # daha düşük prob ile ve daha hafif aug uygulanacak
    COLLATERAL_CLASSES = {17, 37, 74, 131, 171, 183, 192}

    def __init__(
        self,
        *args,
        aug_prob_weak: float = 0.80,  # Kronik zayıf sınıflar
        aug_prob_collateral: float = 0.40,  # Collateral damage sınıfları (daha temkinli)
        aug_prob_normal: float = 0.15,  # Genel sınıflar (v3'ten biraz düşürüldü)
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.aug_prob_weak = aug_prob_weak
        self.aug_prob_collateral = aug_prob_collateral
        self.aug_prob_normal = aug_prob_normal

        # Collateral sınıflar için daha hafif augmentor
        self.augmentor_strong = CoordinateAugmentor(
            rotation_deg=7.0,
            scale_range=(0.97, 1.03),
            noise_std=0.0015,
        )
        self.augmentor_light = CoordinateAugmentor(
            rotation_deg=4.0,  # Daha küçük rotasyon
            scale_range=(0.98, 1.02),  # Daha dar ölçek
            noise_std=0.0008,  # Daha az gürültü
        )

    @property
    def problematic_classes(self):
        return self.PROBLEMATIC_CLASSES

    def __getitem__(self, idx: int):
        shard_idx, local_idx = self._find_shard(int(idx))
        self._load_shard(shard_idx)

        X = self._loaded["X"][local_idx]
        M = self._loaded["M"][local_idx]
        y = int(self._loaded["y"][local_idx])

        T = int(X.shape[0])
        x_flat = X.reshape(T, -1).astype(np.float32)

        if self.split == "train":
            if y in self.COLLATERAL_CLASSES:
                # Collateral sınıflar: orta prob, hafif aug
                if np.random.rand() < self.aug_prob_collateral:
                    x_flat = self.augmentor_light(x_flat)
            elif y in self.PROBLEMATIC_CLASSES:
                # Kronik zayıf: yüksek prob, güçlü aug
                if np.random.rand() < self.aug_prob_weak:
                    x_flat = self.augmentor_strong(x_flat)
            else:
                # Normal sınıflar: düşük prob, hafif aug
                if np.random.rand() < self.aug_prob_normal:
                    x_flat = self.augmentor_light(x_flat)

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
    collateral_classes: set,
    weak_weight: float = 2.5,
    collateral_weight: float = 1.8,  # Collateral'a daha ılımlı ağırlık
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    weights = torch.ones(num_classes, device=device)
    for cls_id in problematic_classes:
        if 0 <= cls_id < num_classes:
            # Collateral sınıflar daha az ağırlık alsın
            if cls_id in collateral_classes:
                weights[cls_id] = collateral_weight
            else:
                weights[cls_id] = weak_weight
    return weights


# -----------------------------------------------------------------------------
# 4. Eğitim ve Değerlendirme
# -----------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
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
def eval_epoch(model, loader, criterion, device):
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


@torch.no_grad()
def eval_per_class(model, loader, num_classes, device):
    """Test setinde per-class accuracy hesaplar."""
    model.eval()
    correct = torch.zeros(num_classes)
    support = torch.zeros(num_classes)
    for xb, yb in tqdm(loader, desc="Per-Class Eval", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        logits, _ = model(xb)
        preds = logits.argmax(dim=1)
        for c in range(num_classes):
            mask = yb == c
            support[c] += mask.sum().item()
            correct[c] += (preds[mask] == c).sum().item()
    acc = (correct / support.clamp(min=1)).numpy()
    return acc, correct.numpy(), support.numpy()


# -----------------------------------------------------------------------------
# 5. Kayıt ve Görselleştirme
# -----------------------------------------------------------------------------
def save_history(history: dict, model_dir: str) -> None:
    json_path = os.path.join(model_dir, "training_history.json")
    with open(json_path, "w") as f:
        json.dump(history, f, indent=2)

    csv_path = os.path.join(model_dir, "training_history.csv")
    keys = list(history.keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + keys)
        for i, vals in enumerate(zip(*[history[k] for k in keys]), start=1):
            writer.writerow([i] + list(vals))
    print(f"  History → {csv_path}")


def save_per_class(acc, correct, support, model_dir, problematic, collateral):
    csv_path = os.path.join(model_dir, "test_per_class.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "accuracy", "correct", "support", "tag"])
        for c, (a, cr, su) in enumerate(zip(acc, correct, support)):
            if c in collateral:
                tag = "collateral"
            elif c in problematic:
                tag = "problematic"
            else:
                tag = "normal"
            writer.writerow([c, round(a, 6), int(cr), int(su), tag])
    print(f"  Per-class → {csv_path}")


def plot_history(history: dict, model_dir: str) -> None:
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
    out = os.path.join(model_dir, "training_history.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Grafik → {out}")


def plot_per_class(acc, model_dir, problematic, collateral, num_classes):
    fig, ax = plt.subplots(figsize=(22, 5))
    x = range(num_classes)
    colors = []
    for c in range(num_classes):
        if c in collateral:
            colors.append("#FF8A65")  # turuncu — collateral
        elif c in problematic:
            colors.append("#EF5350")  # kırmızı — kronik zayıf
        else:
            colors.append("#42A5F5")  # mavi — normal
    bars = ax.bar(x, [a * 100 for a in acc], color=colors, width=0.8, alpha=0.85)
    ax.axhline(60, color="red", lw=1.2, ls="--", alpha=0.6, label="60%")
    ax.axhline(80, color="orange", lw=1.0, ls="--", alpha=0.5, label="80%")
    ax.axhline(
        np.mean(acc) * 100, color="black", lw=1.5, ls="-", label=f"Mean: {np.mean(acc) * 100:.2f}%"
    )
    import matplotlib.patches as mpatches

    p1 = mpatches.Patch(color="#EF5350", label="Problematic")
    p2 = mpatches.Patch(color="#FF8A65", label="Collateral")
    p3 = mpatches.Patch(color="#42A5F5", label="Normal")
    ax.legend(
        handles=[
            p1,
            p2,
            p3,
            mpatches.Patch(color="red", alpha=0.5, label="60% eşiği"),
            mpatches.Patch(color="orange", alpha=0.5, label="80% eşiği"),
        ],
        fontsize=9,
    )
    ax.set_title(
        f"V4 Test Per-Class Accuracy | Mean: {np.mean(acc) * 100:.2f}% | "
        f"<60%: {(acc < 0.6).sum()} | <80%: {(acc < 0.8).sum()}"
    )
    ax.set_xlabel("Class ID")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(-1, num_classes)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    out = os.path.join(model_dir, "test_per_class_v4.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Per-class grafik → {out}")


# -----------------------------------------------------------------------------
# 6. Main
# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="AUTSL v4 Training")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.55)  # v3'ten biraz artırıldı
    ap.add_argument(
        "--weight_decay", type=float, default=0.07
    )  # v3'ten artırıldı (overfitting azaltmak için)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--weak_weight", type=float, default=2.5)
    ap.add_argument("--collateral_weight", type=float, default=1.8)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3)  # v3'te 4'tü, erken LR düşsün
    args = ap.parse_args()

    model_dir = os.path.join(CHECKPOINT_DIR, "autsl_v4")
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
        pin_memory=True,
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
    # Loss
    # ------------------------------------------------------------------
    weights = build_class_weights(
        NUM_CLASSES,
        train_ds.PROBLEMATIC_CLASSES,
        train_ds.COLLATERAL_CLASSES,
        weak_weight=args.weak_weight,
        collateral_weight=args.collateral_weight,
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
        optimizer, mode="max", factor=0.5, patience=args.patience, verbose=True
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # ------------------------------------------------------------------
    # Eğitim
    # ------------------------------------------------------------------
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_top5": [],
        "val_top5": [],
        "lr": [],
    }
    best_acc = 0.0
    best_ckpt = os.path.join(model_dir, "best_model_v4.pt")

    print(
        f"\n🚀 AUTSL V4 Eğitimi Başlıyor!"
        f"\n   Device            : {device}"
        f"\n   AMP               : {use_amp}"
        f"\n   Epochs            : {args.epochs}"
        f"\n   Dropout           : {args.dropout} (v3: 0.50)"
        f"\n   Weight Decay      : {args.weight_decay} (v3: 0.05)"
        f"\n   LR Patience       : {args.patience} (v3: 4)"
        f"\n   Problematic Sınıf : {len(train_ds.PROBLEMATIC_CLASSES)}"
        f"\n   Collateral Sınıf  : {len(train_ds.COLLATERAL_CLASSES)}"
        f"\n   Model Dir         : {model_dir}\n"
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
            print(f"  ⭐ Yeni en iyi model (val_acc={va_acc:.4f})")

    # ------------------------------------------------------------------
    # Kayıt
    # ------------------------------------------------------------------
    save_history(history, model_dir)
    plot_history(history, model_dir)

    # ------------------------------------------------------------------
    # Test Değerlendirmesi
    # ------------------------------------------------------------------
    print("\n📊 Test seti değerlendirmesi (best model)...")
    checkpoint = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_criterion = nn.CrossEntropyLoss()
    te_loss, te_acc, te_top5 = eval_epoch(model, test_loader, test_criterion, device)

    per_class_acc, per_class_correct, per_class_support = eval_per_class(
        model, test_loader, NUM_CLASSES, device
    )

    print(
        f"\nTest Sonucu:"
        f"\n  Loss   : {te_loss:.4f}"
        f"\n  Top-1  : {te_acc:.4f} ({te_acc * 100:.2f}%)"
        f"\n  Top-5  : {te_top5:.4f} ({te_top5 * 100:.2f}%)"
        f"\n  <60%   : {(per_class_acc < 0.6).sum()} sınıf"
        f"\n  <80%   : {(per_class_acc < 0.8).sum()} sınıf"
    )

    # Problematic sınıflarda özet
    print("\n  Problematic sınıf sonuçları:")
    for c in sorted(train_ds.PROBLEMATIC_CLASSES):
        tag = "(collateral)" if c in train_ds.COLLATERAL_CLASSES else ""
        print(f"    Class {c:>3} {tag:<12}: {per_class_acc[c] * 100:.1f}%")

    save_per_class(
        per_class_acc,
        per_class_correct,
        per_class_support,
        model_dir,
        train_ds.PROBLEMATIC_CLASSES,
        train_ds.COLLATERAL_CLASSES,
    )
    plot_per_class(
        per_class_acc,
        model_dir,
        train_ds.PROBLEMATIC_CLASSES,
        train_ds.COLLATERAL_CLASSES,
        NUM_CLASSES,
    )

    test_results = {
        "test_loss": te_loss,
        "test_top1": te_acc,
        "test_top5": te_top5,
        "below_60": int((per_class_acc < 0.6).sum()),
        "below_80": int((per_class_acc < 0.8).sum()),
    }
    results_path = os.path.join(model_dir, "test_results.json")
    with open(results_path, "w") as f:
        json.dump(test_results, f, indent=2)
    print(f"\n✅ Tamamlandı. Çıktılar: {model_dir}")


if __name__ == "__main__":
    main()
