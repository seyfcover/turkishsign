"""Shared training-side library for the Turkish Sign Language recogniser.

* :mod:`tsl.model` -- the CNN-FPM-BiLSTM-Attention network.
* :mod:`tsl.features` -- MediaPipe Holistic extraction, normalisation, resampling.
* :mod:`tsl.dataset` -- the cached-landmark AUTSL dataset.

The serving code keeps its own copy of the architecture and the pre-processing
(``serve/app/ml/``) so that the deployed container does not depend on OpenCV or
MediaPipe. The two must stay numerically identical; ``tests/`` asserts that.
"""

__all__ = ["__version__"]
__version__ = "2.2.0"
