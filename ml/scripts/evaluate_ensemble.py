import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

# --- repository layout ------------------------------------------------------
# Run from anywhere: paths are resolved against the repository, not the CWD.
_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = _SCRIPT_DIR.parents[1]
DATA_DIR = REPO_DIR / "data"
CHECKPOINT_DIR = REPO_DIR / "ml" / "checkpoints"
sys.path.insert(0, str(REPO_DIR / "ml" / "src"))

from tsl.dataset import AUTSLHolisticCacheDataset
from tsl.model import CNN_FPM_BiLSTM_Att


def load_model(ckpt_path: str, device: torch.device):
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    input_dim = int(ckpt.get("input_dim", 300))
    num_classes = int(ckpt.get("num_classes", 226))
    target_len = int(ckpt.get("target_len", 50))
    include_mask = bool(ckpt.get("include_mask", True))

    model = CNN_FPM_BiLSTM_Att(input_dim=input_dim, num_classes=num_classes, dropout=0.0).to(device)

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    elif "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"], strict=True)
    else:
        model.load_state_dict(ckpt, strict=True)

    model.eval()
    return model, input_dim, num_classes, target_len, include_mask


def ensemble_predict(models: list, loader: DataLoader, device: torch.device):
    all_logits = []
    all_y = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            ensemble_logits = None
            for model in models:
                logits, _ = model(xb)
                if ensemble_logits is None:
                    ensemble_logits = logits
                else:
                    ensemble_logits += logits

            all_logits.append(ensemble_logits.cpu())
            all_y.append(yb.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_y = torch.cat(all_y, dim=0)
    return all_logits, all_y


def main():
    parser = argparse.ArgumentParser(description="Ensemble test on AUTSL test set")
    parser.add_argument("--cache_root", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--target_len", type=int, default=50)
    parser.add_argument("--include_mask", type=bool, default=True)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    # Set default paths if not provided
    if args.cache_root is None:
        args.cache_root = os.path.join(DATA_DIR, "holistic_cache_T50")
    if args.output_dir is None:
        args.output_dir = os.path.join(CHECKPOINT_DIR, "autsl_ensemble_test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Model paths (v4 excluded) - absolute paths
    model_paths = [
        os.path.join(CHECKPOINT_DIR, "autsl_t50_full_run2", "best_autsl_model.pt"),
        os.path.join(CHECKPOINT_DIR, "autsl_t50_optimized", "best_autsl_model.pt"),
        os.path.join(CHECKPOINT_DIR, "autsl_augmented_v2", "best_model.pt"),
        os.path.join(CHECKPOINT_DIR, "autsl_v3_augmented", "best_model_v3.pt"),
    ]

    print(f"Loading {len(model_paths)} models...")
    models = []
    for path in model_paths:
        if not os.path.exists(path):
            print(f"Warning: Model not found at {path}, skipping")
            continue
        model, input_dim, num_classes, target_len, include_mask = load_model(path, device)
        models.append(model)
        print(f"Loaded: {path}")

    if not models:
        print("No models loaded. Exiting.")
        return

    print(f"Successfully loaded {len(models)} models")

    # Load test dataset
    print("Loading test dataset...")
    test_ds = AUTSLHolisticCacheDataset(
        cache_root=args.cache_root,
        split="test",
        target_len=args.target_len,
        include_mask=args.include_mask,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Test samples: {len(test_ds)}")

    # Ensemble prediction
    print("Running ensemble prediction...")
    logits, y = ensemble_predict(models, test_loader, device)

    # Compute metrics
    probs = torch.softmax(logits, dim=1)
    pred = logits.argmax(dim=1)
    top5_pred = torch.topk(probs, k=min(5, probs.shape[1]), dim=1).indices

    top1_acc = (pred == y).float().mean().item()
    top5_acc = (top5_pred == y.unsqueeze(1)).any(dim=1).float().mean().item()

    print(f"Ensemble Top-1 Accuracy: {top1_acc:.4f}")
    print(f"Ensemble Top-5 Accuracy: {top5_acc:.4f}")

    # Save outputs
    os.makedirs(args.output_dir, exist_ok=True)

    np.save(os.path.join(args.output_dir, "test_y.npy"), y.numpy())
    np.save(os.path.join(args.output_dir, "test_pred.npy"), pred.numpy())
    np.save(os.path.join(args.output_dir, "test_top5.npy"), top5_pred.numpy())

    # Confusion matrix
    cm = confusion_matrix(y.numpy(), pred.numpy())
    np.save(os.path.join(args.output_dir, "test_confusion.npy"), cm)

    # Per-class accuracy
    num_classes = int(y.max().item() + 1)
    per_class_acc = []
    for cls in range(num_classes):
        cls_mask = y == cls
        if cls_mask.sum() > 0:
            cls_acc = (pred[cls_mask] == y[cls_mask]).float().mean().item()
            per_class_acc.append([cls, cls_acc, cls_mask.sum().item()])
        else:
            per_class_acc.append([cls, 0.0, 0])

    csv_path = os.path.join(args.output_dir, "test_per_class_acc(Ensemble).csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "accuracy", "count"])
        writer.writerows(per_class_acc)

    print(f"Results saved to {args.output_dir}")
    print("  - test_y.npy")
    print("  - test_pred.npy")
    print("  - test_top5.npy")
    print("  - test_confusion.npy")
    print("  - test_per_class_acc(Ensemble).csv")


if __name__ == "__main__":
    main()
