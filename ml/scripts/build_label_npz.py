import argparse
import contextlib
import glob
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")


# --- repository layout ------------------------------------------------------
# Run from anywhere: paths are resolved against the repository, not the CWD.
_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = _SCRIPT_DIR.parents[1]
DATA_DIR = REPO_DIR / "data"
CHECKPOINT_DIR = REPO_DIR / "ml" / "checkpoints"
sys.path.insert(0, str(REPO_DIR / "ml" / "src"))

from tqdm.auto import tqdm  # noqa: E402

from tsl.features import extract_sequence_from_video  # noqa: E402


def _is_int_string(s: str) -> bool:
    try:
        int(s)
        return True
    except Exception:
        return False


@contextlib.contextmanager
def _redirect_stderr_to_devnull(enabled: bool):
    if not enabled:
        yield
        return

    fd = 2
    saved_fd = os.dup(fd)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, fd)
        yield
    finally:
        os.dup2(saved_fd, fd)
        os.close(devnull_fd)
        os.close(saved_fd)


def _compute_scores(X: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    diffs = np.abs(np.diff(X, axis=1))
    motion_per_dim = diffs.mean(axis=1).mean(axis=0)

    mean_seq = X.mean(axis=0, keepdims=True)
    within_per_dim = np.abs(X - mean_seq).mean(axis=1).mean(axis=0)

    score_per_dim = motion_per_dim / (within_per_dim + eps)
    return motion_per_dim, within_per_dim, score_per_dim


def build_for_label(
    train_dir: str,
    label: str,
    out_root: str,
    target_len: int,
    top_k: int,
    eps: float,
    motion_min: float,
    max_zero_frac: float,
    limit_videos: Optional[int],
    quiet_stderr: bool,
) -> str:
    in_dir = os.path.join(train_dir, label)
    if not os.path.isdir(in_dir):
        raise SystemExit(f"Label folder not found: {in_dir}")

    vids = sorted(glob.glob(os.path.join(in_dir, "*.mp4")))
    if not vids:
        raise SystemExit(f"No videos found for label {label} in {in_dir}")

    if limit_videos is not None:
        vids = vids[: max(0, int(limit_videos))]

    X_list: list[np.ndarray] = []
    for mp4 in tqdm(vids, desc=f"Label {label}", unit="video", file=sys.stdout):
        with _redirect_stderr_to_devnull(quiet_stderr):
            arr = extract_sequence_from_video(mp4, target_len=target_len)
        X_list.append(arr.astype(np.float32))

    X = np.stack(X_list, axis=0)
    _, _, D = X.shape

    # dims that are frequently exactly 0.0 are usually missing landmarks after nan_to_num
    # (real normalized coordinates rarely become exactly zero for most frames)
    zero_frac_per_dim = np.mean(np.isclose(X, 0.0, atol=1e-12), axis=(0, 1))

    motion_per_dim, within_per_dim, score_per_dim = _compute_scores(X, eps=eps)

    motion_min_f = float(motion_min)
    max_zero_frac_f = float(max_zero_frac)

    mask_bad = np.zeros((D,), dtype=bool)
    if motion_min_f > 0:
        mask_bad |= motion_per_dim < motion_min_f
    if 0 <= max_zero_frac_f < 1.0:
        mask_bad |= zero_frac_per_dim > max_zero_frac_f

    if np.any(mask_bad):
        score_per_dim = score_per_dim.copy()
        score_per_dim[mask_bad] = 0.0

    K = min(int(top_k), int(D))
    top_idx = np.argsort(-score_per_dim)[:K].astype(np.int32)
    X_sel = X[:, :, top_idx]

    sel_motion = motion_per_dim[top_idx]
    sel_within = within_per_dim[top_idx]
    sel_score = score_per_dim[top_idx]
    if motion_min_f > 0 or (0 <= max_zero_frac_f < 1.0):
        filtered_motion = int(np.sum(motion_per_dim < motion_min_f)) if motion_min_f > 0 else 0
        filtered_zero = (
            int(np.sum(zero_frac_per_dim > max_zero_frac_f)) if (0 <= max_zero_frac_f < 1.0) else 0
        )
        filtered_union = int(np.sum(mask_bad))
        print(
            f"[Label {label}] motion_min={motion_min_f:g} max_zero_frac={max_zero_frac_f:g} "
            f"filtered_union={filtered_union}/{D} (motion={filtered_motion}, zero={filtered_zero})",
            flush=True,
        )
    if int(top_k) >= int(D):
        print(
            f"[Label {label}] WARN: top_k({int(top_k)}) >= D({int(D)}): selecting all dims, feature selection has no effect",
            flush=True,
        )
    print(
        f"[Label {label}] N={X.shape[0]} T={target_len} D={D} K={K} | "
        f"motion(mean={float(np.mean(sel_motion)):.6f}, min={float(np.min(sel_motion)):.6f}, max={float(np.max(sel_motion)):.6f}) | "
        f"within(mean={float(np.mean(sel_within)):.6f}, min={float(np.min(sel_within)):.6f}, max={float(np.max(sel_within)):.6f}) | "
        f"score(mean={float(np.mean(sel_score)):.6f}, min={float(np.min(sel_score)):.6f}, max={float(np.max(sel_score)):.6f})",
        flush=True,
    )

    out_dir = os.path.join(out_root, label)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "label_final.npz")

    np.savez(
        out_path,
        X=X_sel,
        dims=top_idx,
        label=np.array(label),
        motion=motion_per_dim.astype(np.float32),
        within=within_per_dim.astype(np.float32),
        score=score_per_dim.astype(np.float32),
        target_len=np.int32(target_len),
        top_k=np.int32(K),
        n_videos=np.int32(X.shape[0]),
        full_dim=np.int32(D),
    )

    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", default="grouped_videos_train")
    parser.add_argument(
        "--label", default=None, help="If omitted, process all numeric label subfolders"
    )
    parser.add_argument("--out_root", default=os.path.join(DATA_DIR, "final"))
    parser.add_argument("--target_len", type=int, default=50)
    parser.add_argument("--top_k", type=int, default=256)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--motion_min", type=float, default=1e-4)
    parser.add_argument("--max_zero_frac", type=float, default=0.5)
    parser.add_argument("--limit_videos", type=int, default=None)
    parser.add_argument(
        "--quiet_stderr",
        action="store_true",
        help="Suppress MediaPipe/TFLite warning spam by redirecting stderr during extraction",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.train_dir):
        raise SystemExit(f"train_dir not found: {args.train_dir}")

    if args.label is not None:
        out = build_for_label(
            train_dir=args.train_dir,
            label=str(args.label),
            out_root=args.out_root,
            target_len=int(args.target_len),
            top_k=int(args.top_k),
            eps=float(args.eps),
            motion_min=float(args.motion_min),
            max_zero_frac=float(args.max_zero_frac),
            limit_videos=args.limit_videos,
            quiet_stderr=bool(args.quiet_stderr),
        )
        print(f"Saved: {out}")
        return

    labels = [
        name
        for name in sorted(
            os.listdir(args.train_dir), key=lambda x: int(x) if _is_int_string(x) else x
        )
        if os.path.isdir(os.path.join(args.train_dir, name)) and _is_int_string(name)
    ]
    if not labels:
        raise SystemExit(f"No numeric label subfolders found under: {args.train_dir}")

    for lab in labels:
        out = build_for_label(
            train_dir=args.train_dir,
            label=lab,
            out_root=args.out_root,
            target_len=int(args.target_len),
            top_k=int(args.top_k),
            eps=float(args.eps),
            motion_min=float(args.motion_min),
            max_zero_frac=float(args.max_zero_frac),
            limit_videos=args.limit_videos,
            quiet_stderr=bool(args.quiet_stderr),
        )
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
