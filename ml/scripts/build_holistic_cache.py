import argparse
import csv
import glob
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from mediapipe.python.solutions import holistic as mp_holistic
from tqdm.auto import tqdm

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")

# --- repository layout ------------------------------------------------------
# Run from anywhere: paths are resolved against the repository, not the CWD.
_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = _SCRIPT_DIR.parents[1]
DATA_DIR = REPO_DIR / "data"
CHECKPOINT_DIR = REPO_DIR / "ml" / "checkpoints"
sys.path.insert(0, str(REPO_DIR / "ml" / "src"))


@dataclass
class ExtractResult:
    X: np.ndarray  # (T,75,3) float32
    M: np.ndarray  # (T,75) uint8
    miss: float
    det_pose: float
    det_left: float
    det_right: float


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


def _extract_from_video(
    path: str, target_len: int, holistic: mp_holistic.Holistic
) -> ExtractResult:
    cap = cv2.VideoCapture(path)
    seq = []
    mseq = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = holistic.process(rgb)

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

        seq.append(pts)
        mseq.append(m)

    cap.release()

    if len(seq) == 0:
        X = np.zeros((int(target_len), 75, 3), dtype=np.float32)
        M = np.zeros((int(target_len), 75), dtype=np.uint8)
        return ExtractResult(X=X, M=M, miss=1.0, det_pose=0.0, det_left=0.0, det_right=0.0)

    X0 = np.array(seq, dtype=np.float32)
    M0 = np.array(mseq, dtype=np.uint8)

    Xn = _normalize_with_mask(X0)
    Xr = _resample(Xn, int(target_len))
    Mr = _resample_mask(M0, int(target_len))

    miss = float(1.0 - np.mean(Mr))
    det_pose = float(np.mean(Mr[:, :33]))
    det_left = float(np.mean(Mr[:, 33:54]))
    det_right = float(np.mean(Mr[:, 54:75]))

    return ExtractResult(
        X=Xr.astype(np.float32),
        M=Mr.astype(np.uint8),
        miss=miss,
        det_pose=det_pose,
        det_left=det_left,
        det_right=det_right,
    )


def _iter_csv(csv_path: str):
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            if len(row) < 2:
                continue
            yield row[0].strip(), int(row[1])


def _count_csv_rows(csv_path: str) -> int:
    n = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _save_shard(
    out_dir: str,
    split: str,
    shard_idx: int,
    X_list,
    M_list,
    y_list,
    fn_list,
    miss_list,
    det_pose_list,
    det_left_list,
    det_right_list,
):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(
        out_dir, f"autsl_{split}_T{int(X_list[0].shape[0])}_shard{shard_idx:04d}.npz"
    )
    X = np.stack(X_list, axis=0).astype(np.float32)
    M = np.stack(M_list, axis=0).astype(np.uint8)
    y = np.array(y_list, dtype=np.int16)
    fn = np.array(fn_list, dtype=object)
    miss = np.array(miss_list, dtype=np.float32)
    det_pose = np.array(det_pose_list, dtype=np.float32)
    det_left = np.array(det_left_list, dtype=np.float32)
    det_right = np.array(det_right_list, dtype=np.float32)

    np.savez(
        out_path,
        X=X,
        M=M,
        y=y,
        filename=fn,
        miss=miss,
        det_pose=det_pose,
        det_left=det_left,
        det_right=det_right,
    )
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autsl_root", default=os.path.join(DATA_DIR, "AUTSL"))
    ap.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    ap.add_argument("--target_len", type=int, default=50)
    ap.add_argument("--out_dir", default=os.path.join(DATA_DIR, "holistic_cache_T50"))
    ap.add_argument("--shard_size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model_complexity", type=int, default=1)
    args = ap.parse_args()

    root = args.autsl_root
    if not os.path.isdir(root):
        raise SystemExit(f"AUTSL root not found: {root}")

    splits = [args.split] if args.split != "all" else ["train", "val", "test"]

    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=int(args.model_complexity),
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        for split in splits:
            csv_path = os.path.join(root, f"{split}.csv")
            vid_dir = os.path.join(root, split)
            if not os.path.isfile(csv_path):
                raise SystemExit(f"CSV not found: {csv_path}")
            if not os.path.isdir(vid_dir):
                raise SystemExit(f"Video dir not found: {vid_dir}")

            out_dir = os.path.join(args.out_dir, split)
            os.makedirs(out_dir, exist_ok=True)

            existing = sorted(
                glob.glob(
                    os.path.join(out_dir, f"autsl_{split}_T{int(args.target_len)}_shard*.npz")
                )
            )
            if existing:
                print(f"[{split}] Found existing shards: {len(existing)} under {out_dir}")

            X_list = []
            M_list = []
            y_list = []
            fn_list = []
            miss_list = []
            det_pose_list = []
            det_left_list = []
            det_right_list = []
            shard_idx = 0
            seen = 0

            total = _count_csv_rows(csv_path)
            it = _iter_csv(csv_path)
            if args.limit is not None:
                lim = int(args.limit)
                total = min(total, lim)
                it = (x for _, x in zip(range(lim), it))

            for filename, label in tqdm(it, total=total, desc=f"extract {split}", unit="video"):
                video_path = os.path.join(vid_dir, filename)
                if not os.path.isfile(video_path):
                    continue

                r = _extract_from_video(
                    video_path, target_len=int(args.target_len), holistic=holistic
                )

                X_list.append(r.X)
                M_list.append(r.M)
                y_list.append(int(label))
                fn_list.append(str(filename))
                miss_list.append(float(r.miss))
                det_pose_list.append(float(r.det_pose))
                det_left_list.append(float(r.det_left))
                det_right_list.append(float(r.det_right))

                seen += 1
                if len(X_list) >= int(args.shard_size):
                    out_path = _save_shard(
                        out_dir=out_dir,
                        split=split,
                        shard_idx=shard_idx,
                        X_list=X_list,
                        M_list=M_list,
                        y_list=y_list,
                        fn_list=fn_list,
                        miss_list=miss_list,
                        det_pose_list=det_pose_list,
                        det_left_list=det_left_list,
                        det_right_list=det_right_list,
                    )
                    print(f"[{split}] saved shard {shard_idx} n={len(X_list)} -> {out_path}")
                    shard_idx += 1
                    X_list, M_list, y_list, fn_list = [], [], [], []
                    miss_list, det_pose_list, det_left_list, det_right_list = [], [], [], []

            if X_list:
                out_path = _save_shard(
                    out_dir=out_dir,
                    split=split,
                    shard_idx=shard_idx,
                    X_list=X_list,
                    M_list=M_list,
                    y_list=y_list,
                    fn_list=fn_list,
                    miss_list=miss_list,
                    det_pose_list=det_pose_list,
                    det_left_list=det_left_list,
                    det_right_list=det_right_list,
                )
                print(f"[{split}] saved shard {shard_idx} n={len(X_list)} -> {out_path}")

            print(f"[{split}] done. extracted={seen}")

    finally:
        holistic.close()


if __name__ == "__main__":
    main()
