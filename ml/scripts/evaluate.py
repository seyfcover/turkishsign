import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn as sns

    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

# Path Setup
# --- repository layout ------------------------------------------------------
# Run from anywhere: paths are resolved against the repository, not the CWD.
_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = _SCRIPT_DIR.parents[1]
DATA_DIR = REPO_DIR / "data"
CHECKPOINT_DIR = REPO_DIR / "ml" / "checkpoints"
sys.path.insert(0, str(REPO_DIR / "ml" / "src"))

from tsl.dataset import AUTSLHolisticCacheDataset
from tsl.model import CNN_FPM_BiLSTM_Att


def plot_confusion_matrix(cm, output_dir):
    plt.figure(figsize=(24, 24))
    if HAS_SEABORN:
        sns.heatmap(cm, annot=False, fmt="d", cmap="Blues", cbar=True)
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


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    y_all = []
    p1_all = []
    p5_all = []

    print(f"Starting predictions on {len(loader.dataset)} samples...")
    for xb, yb in tqdm(loader, desc="Testing"):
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate AUTSL Model")

    # Defaults based on previous context
    default_cache = os.path.join(DATA_DIR, "holistic_cache_T50")
    default_model_path = os.path.join(CHECKPOINT_DIR, "autsl_v3_augmented", "best_model_v3.pt")

    parser.add_argument(
        "--model_path", default=default_model_path, help="Path to the .pt model file"
    )
    parser.add_argument("--cache_root", default=default_cache, help="Path to dataset cache")
    parser.add_argument("--target_len", type=int, default=50, help="Target sequence length")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda/cpu)")

    args = parser.parse_args()

    # Create output directory based on model path
    model_dir = os.path.dirname(args.model_path)
    output_dir = os.path.join(model_dir, "evaluation_results")
    os.makedirs(output_dir, exist_ok=True)

    # Device setup
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Dataset
    print(f"Loading Test Dataset from {args.cache_root}...")
    test_ds = AUTSLHolisticCacheDataset(
        args.cache_root, split="test", target_len=args.target_len, include_mask=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Determine input dim and num classes
    # Standard: 75 points * 3 coords + 75 mask = 300
    sample_x, _ = test_ds[0]
    input_dim = sample_x.shape[1]
    num_classes = test_ds.get_num_classes()  # Should be 226

    print(f"Dataset Loaded. Input Dim: {input_dim}, Classes: {num_classes}")

    # Initialize Model
    model = CNN_FPM_BiLSTM_Att(
        input_dim=input_dim,
        num_classes=num_classes,
        dropout=0.5,  # Dropout doesn't matter for eval
    ).to(device)

    # Load Checkpoint
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}")
        return

    print(f"Loading checkpoint from {args.model_path}...")
    try:
        checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)

        if isinstance(checkpoint, dict):
            if "model_state" in checkpoint:
                # Loaded variables from detailed checkpoint (newTrain.py style)
                print("Detected full checkpoint dictionary (model_state).")
                model.load_state_dict(checkpoint["model_state"])
                if "best_acc" in checkpoint:
                    print(f"Checkpoint Best Val Acc: {checkpoint['best_acc']:.4f}")
            elif "model_state_dict" in checkpoint:
                # Standard PyTorch save style
                print("Detected full checkpoint dictionary (model_state_dict).")
                model.load_state_dict(checkpoint["model_state_dict"])
                if "val_acc" in checkpoint:
                    print(f"Checkpoint Val Acc: {checkpoint.get('val_acc', 'N/A')}")
            else:
                # Assumed direct state dict or unknown dict structure
                print("Detected state dictionary only (or unknown structure).")
                model.load_state_dict(checkpoint)
        else:
            # Not a dict, maybe just the state dict object directly (unlikely for torch.load but possible)
            print("Detected non-dict checkpoint.")
            model.load_state_dict(checkpoint)

    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    # Run Prediction
    y_true, y_pred, y_top5 = predict_all(model, test_loader, device)

    # Calculate metrics
    total = len(y_true)
    correct_top1 = (y_pred == y_true).sum()
    correct_top5 = np.array([y_true[i] in y_top5[i] for i in range(total)]).sum()

    acc_top1 = correct_top1 / total
    acc_top5 = correct_top5 / total

    print("\nFinal Test Results:")
    print(f"Top-1 Accuracy: {acc_top1:.2%}")
    print(f"Top-5 Accuracy: {acc_top5:.2%}")

    # Save metrics to text
    with open(os.path.join(output_dir, "scores.txt"), "w") as f:
        f.write(f"Top-1 Accuracy: {acc_top1:.4f}\n")
        f.write(f"Top-5 Accuracy: {acc_top5:.4f}\n")

    # Generate Confusion Matrix
    print("Generating Confusion Matrix...")
    cm = np.bincount(
        (y_true * num_classes + y_pred).astype(np.int64), minlength=num_classes**2
    ).reshape(num_classes, num_classes)

    # Save Raw CM
    np.save(os.path.join(output_dir, "confusion_matrix.npy"), cm)
    # Save CM to CSV
    np.savetxt(os.path.join(output_dir, "confusion_matrix.csv"), cm, delimiter=",", fmt="%d")

    # Plot CM
    plot_confusion_matrix(cm, output_dir)

    # Per-Class Accuracy
    support = cm.sum(axis=1)
    correct = np.diag(cm)
    per_class_acc = np.divide(correct, np.maximum(1, support))

    csv_path = os.path.join(output_dir, "per_class_accuracy.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "accuracy", "correct", "support"])
        for i in range(num_classes):
            writer.writerow([i, per_class_acc[i], correct[i], support[i]])

    print(f"Per-class accuracy saved to {csv_path}")
    print(f"Done. Results are in {output_dir}")


if __name__ == "__main__":
    main()
