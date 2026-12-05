"""Landmark extraction, normalisation and resampling for training.

``normalize_sequence`` and ``resample_sequence`` are pure NumPy and define the
pre-processing the published checkpoints were trained with. The serving code
re-implements exactly these two functions in ``serve/app/ml/preprocess.py`` so
that the container needs neither OpenCV nor MediaPipe; the two are kept in step
by ``serve/tests/test_parity.py``.

OpenCV and MediaPipe are imported lazily, inside the one function that needs
them, so that the numeric helpers stay importable without them.
"""

import numpy as np


def extract_sequence_from_video(path: str, target_len: int = 50) -> np.ndarray:
    """Run MediaPipe Holistic over a video and return normalised features."""
    import cv2
    from mediapipe.python.solutions import holistic as mp_holistic

    cap = cv2.VideoCapture(path)
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    seq = []
    pose_landmark_count = 33
    left_hand_start = pose_landmark_count
    right_hand_start = left_hand_start + 21
    total = pose_landmark_count + 42
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = holistic.process(rgb)
        pts = np.full((total, 3), np.nan, dtype=np.float32)
        if res.pose_landmarks:
            for i, lm in enumerate(res.pose_landmarks.landmark):
                if i < pose_landmark_count:
                    pts[i] = [lm.x, lm.y, lm.z]
        if res.left_hand_landmarks:
            for i, lm in enumerate(res.left_hand_landmarks.landmark):
                if i < 21:
                    pts[left_hand_start + i] = [lm.x, lm.y, lm.z]
        if res.right_hand_landmarks:
            for i, lm in enumerate(res.right_hand_landmarks.landmark):
                if i < 21:
                    pts[right_hand_start + i] = [lm.x, lm.y, lm.z]
        seq.append(pts)
    cap.release()
    holistic.close()
    if len(seq) == 0:
        return np.zeros((target_len, total * 3), dtype=np.float32)
    arr = np.array(seq, dtype=np.float32)  # T x N x 3
    arr = normalize_sequence(arr)
    arr = resample_sequence(arr, target_len)
    arr = arr.reshape(arr.shape[0], -1)
    return arr


def normalize_sequence(arr: np.ndarray) -> np.ndarray:
    # center by shoulders midpoint, scale by shoulder distance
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
    out = np.nan_to_num(out, nan=0.0)
    return out


def resample_sequence(arr: np.ndarray, target_len: int) -> np.ndarray:
    T = arr.shape[0]
    if target_len == T:
        return arr
    x_old = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, target_len)
    out = np.empty((target_len, arr.shape[1], arr.shape[2]), dtype=np.float32)
    for j in range(arr.shape[1]):
        for k in range(arr.shape[2]):
            out[:, j, k] = np.interp(x_new, x_old, arr[:, j, k])
    return out


def sequence_to_features(arr_flat: np.ndarray) -> np.ndarray:
    # arr_flat: T x D
    T, D = arr_flat.shape
    mean = arr_flat.mean(axis=0)
    std = arr_flat.std(axis=0)
    d1 = np.diff(arr_flat, axis=0)
    d1_mean = d1.mean(axis=0) if d1.shape[0] > 0 else np.zeros(D, dtype=np.float32)
    d1_std = d1.std(axis=0) if d1.shape[0] > 0 else np.zeros(D, dtype=np.float32)
    feat = np.concatenate([mean, std, d1_mean, d1_std]).astype(np.float32)
    return feat


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    # a,b: T x D
    Ta, Da = a.shape
    Tb, Db = b.shape
    if Da != Db:
        raise ValueError("dimension mismatch")
    dist = np.full((Ta + 1, Tb + 1), np.inf, dtype=np.float32)
    dist[0, 0] = 0.0
    for i in range(1, Ta + 1):
        ai = a[i - 1]
        for j in range(1, Tb + 1):
            cost = np.linalg.norm(ai - b[j - 1])
            dist[i, j] = cost + min(dist[i - 1, j], dist[i, j - 1], dist[i - 1, j - 1])
    return float(dist[Ta, Tb])


try:
    from numba import njit

    @njit(cache=True, fastmath=True)
    def _dtw_band_numba(a: np.ndarray, b: np.ndarray, w: int, early_stop_val: float) -> float:
        Ta, Da = a.shape
        Tb, Db = b.shape
        inf = 1e30
        dist = np.empty((Ta + 1, Tb + 1), dtype=np.float32)
        for i in range(Ta + 1):
            for j in range(Tb + 1):
                dist[i, j] = inf
        dist[0, 0] = 0.0
        for i in range(1, Ta + 1):
            j_start = 1 if i - w < 1 else i - w
            j_end = Tb if i + w > Tb else i + w
            row_min = inf
            for j in range(j_start, j_end + 1):
                cost = 0.0
                for d in range(Da):
                    tmp = a[i - 1, d] - b[j - 1, d]
                    cost += tmp * tmp
                cost = cost**0.5
                best_prev = dist[i - 1, j]
                if dist[i, j - 1] < best_prev:
                    best_prev = dist[i, j - 1]
                if dist[i - 1, j - 1] < best_prev:
                    best_prev = dist[i - 1, j - 1]
                v = cost + best_prev
                dist[i, j] = v
                if v < row_min:
                    row_min = v
            if early_stop_val > 0 and row_min > early_stop_val:
                return row_min
        return dist[Ta, Tb]

    def dtw_distance_band(
        a: np.ndarray, b: np.ndarray, window: int | None = None, early_stop: float | None = None
    ) -> float:
        Ta, Da = a.shape
        Tb, Db = b.shape
        if Da != Db:
            raise ValueError("dimension mismatch")
        if window is None:
            window = max(0, abs(Ta - Tb))
        w = max(window, abs(Ta - Tb))
        es = early_stop if (early_stop is not None and np.isfinite(early_stop)) else -1.0
        return float(_dtw_band_numba(a.astype(np.float32), b.astype(np.float32), int(w), float(es)))
except Exception:

    def dtw_distance_band(
        a: np.ndarray, b: np.ndarray, window: int | None = None, early_stop: float | None = None
    ) -> float:
        Ta, Da = a.shape
        Tb, Db = b.shape
        if Da != Db:
            raise ValueError("dimension mismatch")
        if window is None:
            window = max(0, abs(Ta - Tb))
        w = max(window, abs(Ta - Tb))
        inf = np.inf
        dist = np.full((Ta + 1, Tb + 1), inf, dtype=np.float32)
        dist[0, 0] = 0.0
        for i in range(1, Ta + 1):
            ai = a[i - 1]
            j_start = max(1, i - w)
            j_end = min(Tb, i + w)
            row_min = inf
            for j in range(j_start, j_end + 1):
                cost = np.linalg.norm(ai - b[j - 1])
                best_prev = min(dist[i - 1, j], dist[i, j - 1], dist[i - 1, j - 1])
                dist[i, j] = cost + best_prev
                if dist[i, j] < row_min:
                    row_min = dist[i, j]
            if early_stop is not None and row_min > early_stop:
                return row_min
        return float(dist[Ta, Tb])
