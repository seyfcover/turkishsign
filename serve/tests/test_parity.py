"""The serving and training pre-processing must stay numerically identical.

``serve/app/ml/preprocess.py`` is a deliberate copy of the normalisation and
resampling in ``ml/src/tsl/features.py``: the container must not depend on
OpenCV or MediaPipe. A copy only stays correct while something checks it, so
this is that check.

Skipped when the training sources are not present (for example in an image
built from serve/ alone).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from app.ml.preprocess import NUM_COORDS, NUM_LANDMARKS, normalize, resample

ML_SRC = Path(__file__).resolve().parents[2] / "ml" / "src"

if ML_SRC.is_dir():
    sys.path.insert(0, str(ML_SRC))
    try:
        from tsl import features as tsl_features
    except Exception:  # pragma: no cover
        tsl_features = None
else:  # pragma: no cover
    tsl_features = None

requires_ml = pytest.mark.skipif(tsl_features is None, reason="ml/src/tsl is not importable here")


def _sequence(frames: int = 37, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.5, 0.15, size=(frames, NUM_LANDMARKS, NUM_COORDS)).astype(np.float32)


@requires_ml
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_normalisation_matches_the_training_implementation(seed):
    seq = _sequence(seed=seed)
    expected = tsl_features.normalize_sequence(seq.copy())
    assert np.allclose(normalize(seq), expected, atol=1e-6), (
        "serve/app/ml/preprocess.normalize has drifted from ml/src/tsl/features.normalize_sequence"
    )


@requires_ml
@pytest.mark.parametrize("frames,target", [(20, 50), (90, 50)])
def test_resampling_matches_the_training_implementation(frames, target):
    seq = _sequence(frames=frames)
    expected = tsl_features.resample_sequence(seq.copy(), target)
    assert np.allclose(resample(seq, target), expected, atol=1e-6), (
        "serve/app/ml/preprocess.resample has drifted from ml/src/tsl/features.resample_sequence"
    )
