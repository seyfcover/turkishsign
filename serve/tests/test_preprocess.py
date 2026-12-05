"""Pre-processing contract: shapes, masking, and invariances.

If any of these break, inference silently diverges from how the published
checkpoints were trained, so they are the tests that matter most.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.preprocess import (
    NUM_COORDS,
    NUM_LANDMARKS,
    normalize,
    process_landmarks,
    resample,
    resample_mask,
)


def _sequence(frames: int = 40, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.5, 0.15, size=(frames, NUM_LANDMARKS, NUM_COORDS)).astype(np.float32)


def _payload(seq: np.ndarray) -> list:
    return [
        [[None if np.isnan(c) else float(c) for c in point] for point in frame] for frame in seq
    ]


# --- shapes ---------------------------------------------------------------


@pytest.mark.parametrize("frames", [1, 17, 50, 123])
def test_output_is_always_target_len_by_300(frames):
    features, _ = process_landmarks(_payload(_sequence(frames)), target_len=50)
    assert features.shape == (50, 300)
    assert features.dtype == np.float32


def test_without_mask_the_width_drops_to_225():
    features, _ = process_landmarks(_payload(_sequence(30)), target_len=50, include_mask=False)
    assert features.shape == (50, 225)


def test_empty_input_yields_zeros_and_full_miss():
    features, miss = process_landmarks([], target_len=50)
    assert features.shape == (50, 300)
    assert not features.any()
    assert miss == 1.0


# --- validation -----------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        [[[0.1, 0.2]] * NUM_LANDMARKS],  # two coordinates
        [[[0.1, 0.2, 0.3]] * 10],  # ten landmarks
        [[[0.1, 0.2, 0.3]] * NUM_LANDMARKS * 2],  # 150 landmarks
    ],
)
def test_wrong_shape_is_rejected(bad):
    with pytest.raises(ValueError, match="expected landmarks shaped"):
        process_landmarks(bad)


def test_ragged_input_is_rejected():
    frames = [[[0.1, 0.2, 0.3]] * NUM_LANDMARKS, [[0.1, 0.2, 0.3]] * 40]
    with pytest.raises(ValueError):
        process_landmarks(frames)


# --- masking --------------------------------------------------------------


def test_miss_ratio_tracks_the_share_of_missing_landmarks():
    seq = _sequence(50)
    seq[:, :15] = np.nan  # 15 of 75 landmarks absent in every frame
    _, miss = process_landmarks(_payload(seq), target_len=50)
    assert miss == pytest.approx(15 / 75, abs=1e-6)


def test_missing_landmarks_become_zeros_not_nans():
    seq = _sequence(50)
    seq[:, 3] = np.nan
    features, _ = process_landmarks(_payload(seq), target_len=50)
    assert np.isfinite(features).all()


def test_mask_columns_mark_absent_landmarks():
    seq = _sequence(50)
    seq[:, 7] = np.nan
    features, _ = process_landmarks(_payload(seq), target_len=50)
    mask = features[:, 225:]
    assert (mask[:, 7] == 0).all()
    assert (mask[:, 8] == 1).all()


# --- invariances the architecture relies on --------------------------------


def test_normalisation_is_invariant_to_translation():
    seq = _sequence(30)
    shifted = seq + np.array([0.25, -0.1, 0.05], dtype=np.float32)
    assert np.allclose(normalize(seq), normalize(shifted), atol=1e-5)


def test_normalisation_is_invariant_to_scale_in_the_image_plane():
    seq = _sequence(30)
    scaled = seq.copy()
    scaled[:, :, :2] *= 2.0
    # x and y are divided by the shoulder distance, which scales with them.
    assert np.allclose(normalize(seq)[:, :, :2], normalize(scaled)[:, :, :2], atol=1e-4)


def test_normalisation_survives_both_shoulders_missing():
    seq = _sequence(10)
    seq[:, 11] = np.nan
    seq[:, 12] = np.nan
    out = normalize(seq)
    assert np.isfinite(out).all()


def test_degenerate_frame_does_not_divide_by_zero():
    seq = np.zeros((5, NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
    out = normalize(seq)
    assert np.isfinite(out).all()


# --- resampling -----------------------------------------------------------


def test_resample_is_identity_at_the_target_length():
    seq = _sequence(50)
    assert resample(seq, 50) is seq


@pytest.mark.parametrize("frames,target", [(10, 50), (120, 50), (50, 25)])
def test_resample_changes_only_the_time_axis(frames, target):
    out = resample(_sequence(frames), target)
    assert out.shape == (target, NUM_LANDMARKS, NUM_COORDS)


def test_resample_preserves_endpoints():
    seq = _sequence(23)
    out = resample(seq, 50)
    assert np.allclose(out[0], seq[0], atol=1e-5)
    assert np.allclose(out[-1], seq[-1], atol=1e-5)


def test_resampled_mask_stays_binary():
    rng = np.random.default_rng(3)
    mask = (rng.random((31, NUM_LANDMARKS)) > 0.3).astype(np.uint8)
    out = resample_mask(mask, 50)
    assert out.shape == (50, NUM_LANDMARKS)
    assert set(np.unique(out)) <= {0, 1}


# --- determinism ----------------------------------------------------------


def test_processing_is_deterministic():
    payload = _payload(_sequence(44, seed=11))
    first, miss_first = process_landmarks(payload, target_len=50)
    second, miss_second = process_landmarks(payload, target_len=50)
    assert np.array_equal(first, second)
    assert miss_first == miss_second
