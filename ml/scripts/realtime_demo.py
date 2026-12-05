import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from mediapipe.python.solutions import drawing_styles as mp_drawing_styles
from mediapipe.python.solutions import drawing_utils as mp_drawing
from mediapipe.python.solutions import holistic as mp_holistic

# --- repository layout ------------------------------------------------------
# Run from anywhere: paths are resolved against the repository, not the CWD.
_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = _SCRIPT_DIR.parents[1]
DATA_DIR = REPO_DIR / "data"
CHECKPOINT_DIR = REPO_DIR / "ml" / "checkpoints"
sys.path.insert(0, str(REPO_DIR / "ml" / "src"))

from tsl.model import CNN_FPM_BiLSTM_Att


def _normalize_with_mask(arr: np.ndarray) -> np.ndarray:
    L_SH, R_SH = 11, 12
    centers = []
    scales = []
    for t in range(arr.shape[0]):
        p = arr[t]
        ls, rs = p[L_SH], p[R_SH]
        if np.all(np.isfinite(ls)) and np.all(np.isfinite(rs)):
            c = (ls + rs) / 2.0
            s = np.linalg.norm(ls[:2] - rs[:2])
            if not np.isfinite(s) or s <= 1e-6:
                s = 1.0
        else:
            c = np.nanmean(p, axis=0)
            if not np.all(np.isfinite(c)):
                c = np.zeros(3, dtype=np.float32)
            s = np.nanstd(p[:, :2])
            if not np.isfinite(s) or s <= 1e-6:
                s = 1.0
        centers.append(c)
        scales.append(s)
    centers = np.array(centers, dtype=np.float32)
    scales = np.array(scales, dtype=np.float32).reshape(-1, 1, 1)

    out = arr - centers[:, None, :]
    out[:, :, :2] = out[:, :, :2] / scales
    out = np.nan_to_num(out, nan=0.0).astype(np.float32)
    return out


def _resample(arr: np.ndarray, target_len: int) -> np.ndarray:
    T = int(arr.shape[0])
    if T == int(target_len):
        return arr
    x_old = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, int(target_len))
    out = np.empty((int(target_len), arr.shape[1], arr.shape[2]), dtype=np.float32)
    for j in range(arr.shape[1]):
        for k in range(arr.shape[2]):
            out[:, j, k] = np.interp(x_new, x_old, arr[:, j, k])
    return out


def _resample_mask(mask: np.ndarray, target_len: int) -> np.ndarray:
    T = int(mask.shape[0])
    if T == int(target_len):
        return mask
    x_old = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, int(target_len))
    out = np.empty((int(target_len), mask.shape[1]), dtype=np.float32)
    m = mask.astype(np.float32)
    for j in range(mask.shape[1]):
        out[:, j] = np.interp(x_new, x_old, m[:, j])
    return (out >= 0.5).astype(np.uint8)


def _pack_points(res) -> tuple[np.ndarray, np.ndarray]:
    pts = np.full((75, 3), np.nan, dtype=np.float32)
    m = np.zeros((75,), dtype=np.uint8)

    if res.pose_landmarks:
        for i, lm in enumerate(res.pose_landmarks.landmark):
            if i < 33:
                pts[i] = [lm.x, lm.y, lm.z]
                m[i] = 1

    if res.left_hand_landmarks:
        for i, lm in enumerate(res.left_hand_landmarks.landmark):
            if i < 21:
                pts[33 + i] = [lm.x, lm.y, lm.z]
                m[33 + i] = 1

    if res.right_hand_landmarks:
        for i, lm in enumerate(res.right_hand_landmarks.landmark):
            if i < 21:
                pts[54 + i] = [lm.x, lm.y, lm.z]
                m[54 + i] = 1

    return pts, m


def _prepare_model_input(
    X_seq: np.ndarray, M_seq: np.ndarray, target_len: int, include_mask: bool
) -> tuple[np.ndarray, float]:
    if X_seq.size == 0:
        X = np.zeros((int(target_len), 75, 3), dtype=np.float32)
        M = np.zeros((int(target_len), 75), dtype=np.uint8)
    else:
        X0 = X_seq.astype(np.float32)
        M0 = M_seq.astype(np.uint8)
        Xn = _normalize_with_mask(X0)
        X = _resample(Xn, int(target_len)).astype(np.float32)
        M = _resample_mask(M0, int(target_len)).astype(np.uint8)

    miss = float(1.0 - np.mean(M))
    T = int(X.shape[0])
    x_flat = X.reshape(T, -1).astype(np.float32)
    if include_mask:
        x = np.concatenate([x_flat, M.astype(np.float32)], axis=1).astype(np.float32)
    else:
        x = x_flat
    return x, miss


def _load_checkpoint(ckpt_path: str, device: torch.device):
    """
    Load checkpoint compatible with autsl_v3_augmented model format
    """
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Warning: Error loading with weights_only=False: {e}")
        ckpt = torch.load(ckpt_path, map_location=device)

    # Check if checkpoint contains args
    if "args" in ckpt:
        saved_args = ckpt["args"]
        input_dim = int(getattr(saved_args, "input_dim", 300))
        num_classes = int(getattr(saved_args, "num_classes", 226))
        target_len = int(getattr(saved_args, "target_len", 50))
        include_mask = bool(getattr(saved_args, "include_mask", True))
    else:
        # Fallback to defaults
        input_dim = int(ckpt.get("input_dim", 300))
        num_classes = int(ckpt.get("num_classes", 226))
        target_len = int(ckpt.get("target_len", 50))
        include_mask = bool(ckpt.get("include_mask", True))

    model = CNN_FPM_BiLSTM_Att(input_dim=input_dim, num_classes=num_classes, dropout=0.0).to(device)

    # Load state dict - check for different formats
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print("Loaded model from 'model_state_dict' key")
    elif "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"], strict=True)
        print("Loaded model from 'model_state' key")
    else:
        # Assume the checkpoint is the state dict itself
        model.load_state_dict(ckpt, strict=True)
        print("Loaded model from direct state dict")

    model.eval()

    # Print checkpoint info
    if "epoch" in ckpt:
        print(f"Checkpoint epoch: {ckpt['epoch']}")
    if "val_acc" in ckpt:
        print(f"Checkpoint validation accuracy: {ckpt['val_acc']:.4f}")

    return model, input_dim, num_classes, target_len, include_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt", default=os.path.join(CHECKPOINT_DIR, "autsl_v3_augmented", "best_model_v3.pt")
    )
    ap.add_argument("--cam_index", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--target_len", type=int, default=None)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device(
        "cpu" if bool(args.cpu) else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if not os.path.isfile(args.ckpt):
        raise SystemExit(f"ckpt not found: {args.ckpt}")

    print(f"Loading model from {args.ckpt}...")
    model, input_dim, num_classes, ckpt_T, ckpt_mask = _load_checkpoint(args.ckpt, device=device)
    target_len = int(args.target_len) if args.target_len is not None else int(ckpt_T)
    include_mask = bool(ckpt_mask)

    print("Model loaded successfully!")
    print(f"  - Device: {device}")
    print(f"  - Input dimension: {input_dim}")
    print(f"  - Number of classes: {num_classes}")
    print(f"  - Target sequence length: {target_len}")
    print(f"  - Include mask: {include_mask}")

    cap = cv2.VideoCapture(int(args.cam_index))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera index: {args.cam_index}")

    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    recording = False
    record_start = 0.0
    buf_X = []
    buf_M = []
    last_lines = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)

            if res.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    res.pose_landmarks,
                    mp_holistic.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )
            if res.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, res.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
                )
            if res.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, res.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
                )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            y0 = 28
            cv2.putText(
                frame,
                "AUTSL V3 | 'r' record 2s | 'q' quit",
                (10, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"device={device.type} T={target_len} classes={num_classes}",
                (10, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            for i, line in enumerate(last_lines[: max(1, int(args.topk))]):
                cv2.putText(
                    frame,
                    line,
                    (10, y0 + 44 + 24 * i),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            if key == ord("r") and not recording:
                recording = True
                record_start = time.time()
                buf_X = []
                buf_M = []
                last_lines = []

            if recording:
                elapsed = time.time() - record_start
                pts, m = _pack_points(res)
                buf_X.append(pts)
                buf_M.append(m)
                cv2.putText(
                    frame,
                    f"REC {elapsed:.1f}/{float(args.seconds):.1f}s frames={len(buf_X)}",
                    (10, y0 + 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

                if elapsed >= float(args.seconds):
                    X_seq = np.array(buf_X, dtype=np.float32)
                    M_seq = np.array(buf_M, dtype=np.uint8)
                    x, miss = _prepare_model_input(
                        X_seq, M_seq, target_len=target_len, include_mask=include_mask
                    )

                    xb = torch.from_numpy(x).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits, _ = model(xb)
                        probs = torch.softmax(logits, dim=1)[0]
                        k = int(args.topk)
                        topk = torch.topk(probs, k=min(k, int(probs.numel())))

                    last_lines = [
                        f"Class {int(idx):3d}  p={float(p):.3f}  miss={miss * 100:.0f}%"
                        for p, idx in zip(
                            topk.values.detach().cpu().tolist(),
                            topk.indices.detach().cpu().tolist(),
                        )
                    ]

                    recording = False
                    buf_X = []
                    buf_M = []

            cv2.imshow("autsl_v3_predict", frame)

    finally:
        cap.release()
        holistic.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
