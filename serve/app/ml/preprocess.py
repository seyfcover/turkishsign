"""Landmark pre-processing: the exact pipeline the models were trained with.

The browser sends raw MediaPipe Holistic landmarks (75 points x 3 coords per
frame, `null` where a point was not localised). Four steps turn that into the
(T, D) tensor the network expects:

1. **Shoulder normalisation** - translate to the shoulder midpoint and scale by
   the shoulder distance, making the features invariant to where the signer
   stands and how far from the camera they are.
2. **Temporal resampling** - linearly resample to a fixed ``target_len``
   (50 frames) so sequences of any duration share one shape.
3. **Mask resampling** - the per-landmark presence mask follows the same
   resampling, by majority vote.
4. **Flatten and concatenate** - ``(T, 75, 3) -> (T, 225)``, optionally with the
   75-wide mask appended, giving D = 300.

Any change here must be mirrored in ``ml/src/tsl/features.py``, or inference
will silently diverge from training.
"""

from __future__ import annotations

import numpy as np

#: MediaPipe Holistic pose indices used as the normalisation anchor.
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

#: 33 pose + 21 left-hand + 21 right-hand landmarks.
NUM_LANDMARKS = 75
NUM_COORDS = 3


def normalize(seq: np.ndarray) -> np.ndarray:
    """Centre on the shoulder midpoint and scale by shoulder width.

    Falls back to the frame's own centroid and spread when either shoulder is
    missing, so a partially tracked frame still contributes usable features.
    """
    centers = np.empty((seq.shape[0], NUM_COORDS), dtype=np.float32)
    scales = np.empty(seq.shape[0], dtype=np.float32)

    for t in range(seq.shape[0]):
        frame = seq[t]
        left, right = frame[LEFT_SHOULDER], frame[RIGHT_SHOULDER]
        if np.all(np.isfinite(left)) and np.all(np.isfinite(right)):
            center = (left + right) / 2.0
            scale = float(np.linalg.norm(left[:2] - right[:2]))
        else:
            center = np.nanmean(frame, axis=0)
            if not np.all(np.isfinite(center)):
                center = np.zeros(NUM_COORDS, dtype=np.float32)
            scale = float(np.nanstd(frame[:, :2]))
        if not np.isfinite(scale) or scale <= 1e-6:
            scale = 1.0
        centers[t] = center
        scales[t] = scale

    out = seq - centers[:, None, :]
    out[:, :, :2] /= scales.reshape(-1, 1, 1)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def resample(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a ``(T, J, C)`` sequence along time."""
    length = int(seq.shape[0])
    target_len = int(target_len)
    if length == target_len:
        return seq

    src = np.linspace(0.0, 1.0, length)
    dst = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, seq.shape[1], seq.shape[2]), dtype=np.float32)
    for joint in range(seq.shape[1]):
        for coord in range(seq.shape[2]):
            out[:, joint, coord] = np.interp(dst, src, seq[:, joint, coord])
    return out


def resample_mask(mask: np.ndarray, target_len: int) -> np.ndarray:
    """Resample a ``(T, J)`` presence mask, thresholding back to 0/1."""
    length = int(mask.shape[0])
    target_len = int(target_len)
    if length == target_len:
        return mask.astype(np.uint8)

    src = np.linspace(0.0, 1.0, length)
    dst = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, mask.shape[1]), dtype=np.float32)
    for joint in range(mask.shape[1]):
        out[:, joint] = np.interp(dst, src, mask[:, joint].astype(np.float32))
    return (out >= 0.5).astype(np.uint8)


def _empty(target_len: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((int(target_len), NUM_LANDMARKS, NUM_COORDS), dtype=np.float32),
        np.zeros((int(target_len), NUM_LANDMARKS), dtype=np.uint8),
    )


def _assemble(
    seq: np.ndarray, mask: np.ndarray, target_len: int, include_mask: bool
) -> tuple[np.ndarray, float]:
    if seq.size == 0:
        seq, mask = _empty(target_len)
    else:
        seq = resample(normalize(seq.astype(np.float32)), target_len)
        mask = resample_mask(mask, target_len)

    miss_ratio = float(1.0 - np.mean(mask))
    flat = seq.reshape(seq.shape[0], -1).astype(np.float32)
    if include_mask:
        flat = np.concatenate([flat, mask.astype(np.float32)], axis=1)
    return flat.astype(np.float32), miss_ratio


def process_landmarks(
    frames: list[list[list[float | None]]],
    target_len: int = 50,
    include_mask: bool = True,
) -> tuple[np.ndarray, float]:
    """Turn the request payload into ``(features, miss_ratio)``.

    Args:
        frames: ``T`` frames of ``75`` points of ``3`` coordinates. ``None`` or
            ``NaN`` marks a landmark MediaPipe could not localise.
        target_len: Fixed sequence length the checkpoint was trained for.
        include_mask: Whether the checkpoint expects the presence mask appended.

    Returns:
        ``features`` shaped ``(target_len, 225)`` or ``(target_len, 300)``, and
        ``miss_ratio``, the fraction of landmarks missing after resampling.

    Raises:
        ValueError: if the payload is not a rectangular ``(T, 75, 3)`` block.
    """
    if not frames:
        return _assemble(*_empty(target_len), target_len, include_mask)

    try:
        seq = np.asarray(frames, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "landmarks must be a rectangular (frames, 75, 3) array of numbers"
        ) from exc

    if seq.ndim != 3 or seq.shape[1] != NUM_LANDMARKS or seq.shape[2] != NUM_COORDS:
        raise ValueError(
            f"expected landmarks shaped (frames, {NUM_LANDMARKS}, {NUM_COORDS}), "
            f"got {tuple(seq.shape)}"
        )

    # A landmark is present unless any of its coordinates is NaN.
    mask = (~np.isnan(seq).any(axis=2)).astype(np.uint8)
    return _assemble(seq, mask, target_len, include_mask)
