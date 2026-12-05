import argparse
import glob
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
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

from tsl.features import normalize_sequence  # noqa: E402


@dataclass
class LabelDims:
    label: str
    dims: np.ndarray


def _load_label_dims(final_root: str) -> list[LabelDims]:
    npzs = sorted(glob.glob(os.path.join(final_root, "*", "label_final.npz")))
    if not npzs:
        raise SystemExit(f"No label_final.npz found under: {final_root}")

    out: list[LabelDims] = []
    for p in npzs:
        d = np.load(p, allow_pickle=True)
        label = str(d["label"]) if "label" in d else os.path.basename(os.path.dirname(p))
        dims = d["dims"].astype(np.int32)
        out.append(LabelDims(label=label, dims=dims))

    out.sort(key=lambda x: int(x.label) if str(x.label).isdigit() else str(x.label))
    return out


def _dims_to_landmark_sets(dims: np.ndarray) -> tuple[set[int], set[int], set[int]]:
    pose = set()
    left = set()
    right = set()
    for d in dims.astype(int).tolist():
        lm = int(d) // 3
        if 0 <= lm <= 32:
            pose.add(lm)
        elif 33 <= lm <= 53:
            left.add(lm - 33)
        elif 54 <= lm <= 74:
            right.add(lm - 54)
    return pose, left, right


def _highlight_points(
    frame: np.ndarray, res, pose_set: set[int], left_set: set[int], right_set: set[int]
):
    h, w = frame.shape[:2]

    def draw(lm, color, radius=7):
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), radius, color, 2)

    if res.pose_landmarks and pose_set:
        for i, lm in enumerate(res.pose_landmarks.landmark):
            if i in pose_set:
                draw(lm, (0, 255, 255), radius=6)

    if res.left_hand_landmarks and left_set:
        for i, lm in enumerate(res.left_hand_landmarks.landmark):
            if i in left_set:
                draw(lm, (255, 0, 255), radius=7)

    if res.right_hand_landmarks and right_set:
        for i, lm in enumerate(res.right_hand_landmarks.landmark):
            if i in right_set:
                draw(lm, (255, 255, 0), radius=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final_root", default=os.path.join(DATA_DIR, "final"))
    ap.add_argument("--label", default=None)
    ap.add_argument("--cam_index", type=int, default=1)
    ap.add_argument("--buffer_len", type=int, default=50)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    labels = _load_label_dims(args.final_root)
    if not labels:
        raise SystemExit("No labels loaded")

    idx = 0
    if args.label is not None:
        for i, it in enumerate(labels):
            if str(it.label) == str(args.label):
                idx = i
                break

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

    pose_landmark_count = 33
    left_hand_start = pose_landmark_count
    right_hand_start = left_hand_start + 21
    total = pose_landmark_count + 42

    buf: deque[np.ndarray] = deque(maxlen=int(args.buffer_len))
    last_miss = None
    last_tick = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("]"), ord("n")):
                idx = (idx + 1) % len(labels)
                buf.clear()
            if key in (ord("["), ord("p")):
                idx = (idx - 1) % len(labels)
                buf.clear()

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

            cur = labels[idx]
            pose_set, left_set, right_set = _dims_to_landmark_sets(cur.dims)
            _highlight_points(frame, res, pose_set, left_set, right_set)

            pts = np.full((total, 3), np.nan, dtype=np.float32)
            if res.pose_landmarks:
                for i_lm, lm in enumerate(res.pose_landmarks.landmark):
                    if i_lm < pose_landmark_count:
                        pts[i_lm] = [lm.x, lm.y, lm.z]
            if res.left_hand_landmarks:
                for i_lm, lm in enumerate(res.left_hand_landmarks.landmark):
                    if i_lm < 21:
                        pts[left_hand_start + i_lm] = [lm.x, lm.y, lm.z]
            if res.right_hand_landmarks:
                for i_lm, lm in enumerate(res.right_hand_landmarks.landmark):
                    if i_lm < 21:
                        pts[right_hand_start + i_lm] = [lm.x, lm.y, lm.z]

            buf.append(pts)

            now = time.time()
            if len(buf) >= 5 and (now - last_tick) >= 0.2:
                arr = np.array(buf, dtype=np.float32)
                arr = normalize_sequence(arr)
                flat = arr.reshape(arr.shape[0], -1)
                sel = flat[:, cur.dims]
                last_miss = float(np.mean(np.isclose(sel, 0.0, atol=1e-12)))
                last_tick = now

            y0 = 28
            cv2.putText(
                frame,
                "q quit | [p]/]n change label",
                (10, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"label={cur.label}  K={int(cur.dims.shape[0])}  buf={len(buf)}/{int(args.buffer_len)}",
                (10, y0 + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            det_pose = 1 if res.pose_landmarks else 0
            det_l = 1 if res.left_hand_landmarks else 0
            det_r = 1 if res.right_hand_landmarks else 0
            cv2.putText(
                frame,
                f"det pose={det_pose} left={det_l} right={det_r} | selected pose={len(pose_set)} left={len(left_set)} right={len(right_set)}",
                (10, y0 + 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            if last_miss is not None:
                cv2.putText(
                    frame,
                    f"miss={last_miss * 100:.0f}% (selected dims)",
                    (10, y0 + 72),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2,
                )

            cv2.imshow("final_debug_points", frame)

    finally:
        cap.release()
        holistic.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
