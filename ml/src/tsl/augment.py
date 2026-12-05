"""Class-adaptive augmentation, as used by the V2/V3/V4 training runs.

Lifted verbatim from ``ml/scripts/train_v3_augmented.py`` so that the ablation
runner trains under exactly the policy that produced the published models.
Any behavioural change here invalidates the comparison with V3, so keep the
numerics identical.

The policy applies a spatial perturbation to a training sample with a
probability that depends on its class:

=============  ====================================================
V3             weak classes p=0.80, everything else p=0.20
V4             weak p=0.80, collateral p=0.40, everything else p=0.15
=============  ====================================================

V4's weak list was revised after V3: classes that had recovered were dropped,
classes that V3 appeared to damage were added at a lower probability. The
manuscript discusses the resulting collateral-damage effect.
"""

from __future__ import annotations

import numpy as np
import torch

from tsl.dataset import AUTSLHolisticCacheDataset

__all__ = [
    "CoordinateAugmentor",
    "ClassAdaptiveAUTSLDataset",
    "V3_WEAK_CLASSES",
    "V4_WEAK_CLASSES",
    "V4_COLLATERAL_CLASSES",
]

#: V3: the 18 classes that fell below 60% accuracy in earlier runs.
#: The manuscript now states openly that this list was derived from per-class
#: *test* accuracy, which is why the augmented models may be slightly
#: optimistic on exactly these classes.
V3_WEAK_CLASSES = frozenset(
    {144, 217, 47, 51, 68, 6, 8, 97, 111, 147, 172, 150, 100, 122, 175, 205, 81, 216}
)

#: V4: the five classes that recovered under V3 (68, 81, 122, 175, 216) removed,
#: the eight that lost accuracy under V3 (17, 37, 74, 131, 161, 171, 183, 192)
#: and the two still chronically weak (124, 140) added. Taken from
#: ``PROBLEMATIC_CLASSES`` in ml/scripts/train_v4_class_adaptive.py, which
#: trained the released V4 checkpoint.
V4_WEAK_CLASSES = frozenset(
    {
        6, 8, 17, 37, 47, 51, 74, 97, 100, 111, 124, 131, 140,
        144, 147, 150, 161, 171, 172, 183, 192, 205, 217,
    }
)

#: V4 augments these more cautiously: they are the suspected collateral damage.
#: A subset of :data:`V4_WEAK_CLASSES`, so the remaining 16 take ``p_weak``.
V4_COLLATERAL_CLASSES = frozenset({17, 37, 74, 131, 171, 183, 192})


class CoordinateAugmentor:
    """Rotation about the z axis, isotropic scaling, and Gaussian jitter.

    Operates on a flattened ``(T, D)`` coordinate sequence where ``D`` is a
    multiple of three. Deliberately mild: large perturbations would move a
    sign out of its own class.
    """

    def __init__(
        self,
        rotation_deg: float = 7.0,
        scale_range: tuple[float, float] = (0.97, 1.03),
        noise_std: float = 0.0015,
    ) -> None:
        self.rotation_deg = rotation_deg
        self.scale_range = scale_range
        self.noise_std = noise_std

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X_aug = X.copy().astype(np.float32)
        T, D = X_aug.shape
        if D % 3 != 0:  # not coordinate triplets; leave it alone
            return X_aug

        X3 = X_aug.reshape(T, D // 3, 3)

        # Rotation about z, around the centroid of the tracked points.
        theta = np.deg2rad(np.random.uniform(-self.rotation_deg, self.rotation_deg))
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)

        valid_mask = np.isfinite(X3)
        if valid_mask.any():
            valid_points = X3[valid_mask.all(axis=-1)]
            if len(valid_points) > 0:
                center = valid_points.mean(axis=0)
                X3 = X3 - center
                X3 = (R @ X3.reshape(-1, 3).T).T.reshape(T, D // 3, 3)
                X3 = X3 + center

        X3 *= np.random.uniform(*self.scale_range)
        X3 += np.random.normal(0, self.noise_std, X3.shape).astype(np.float32)

        return X3.reshape(T, D).astype(np.float32)


class ClassAdaptiveAUTSLDataset(AUTSLHolisticCacheDataset):
    """AUTSL cache with per-class augmentation probabilities.

    Covers both published policies: pass only ``weak_classes`` for V3, or add
    ``collateral_classes`` with its own probability for V4. Augmentation is
    applied to the training split only.

    Args:
        weak_classes: Augmented with ``p_weak``.
        collateral_classes: Augmented with ``p_collateral`` and, as in V4, with
            the milder ``collateral_augmentor``; takes precedence over
            ``weak_classes`` when a class appears in both.
        p_weak, p_collateral, p_normal: Augmentation probabilities.
        augment: Set ``False`` to disable augmentation entirely.
    """

    def __init__(
        self,
        *args,
        weak_classes: frozenset[int] | set[int] = V3_WEAK_CLASSES,
        collateral_classes: frozenset[int] | set[int] = frozenset(),
        p_weak: float = 0.80,
        p_collateral: float = 0.40,
        p_normal: float = 0.20,
        augment: bool = True,
        augmentor: CoordinateAugmentor | None = None,
        collateral_augmentor: CoordinateAugmentor | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.weak_classes = frozenset(weak_classes)
        self.collateral_classes = frozenset(collateral_classes)
        self.p_weak = p_weak
        self.p_collateral = p_collateral
        self.p_normal = p_normal
        self.augment = augment
        self.augmentor = augmentor or CoordinateAugmentor()
        # V4 perturbs the collateral classes less: smaller rotation, a narrower
        # scale range and less jitter than the strong augmentor above.
        self.collateral_augmentor = collateral_augmentor or CoordinateAugmentor(
            rotation_deg=4.0, scale_range=(0.98, 1.02), noise_std=0.0008
        )

    def augmentation_probability(self, label: int) -> float:
        if label in self.collateral_classes:
            return self.p_collateral
        if label in self.weak_classes:
            return self.p_weak
        return self.p_normal

    def augmentor_for(self, label: int) -> CoordinateAugmentor:
        if label in self.collateral_classes:
            return self.collateral_augmentor
        return self.augmentor

    def __getitem__(self, idx: int):
        X, M, y = self.sample(idx)
        x_flat = X.reshape(int(X.shape[0]), -1).astype(np.float32)

        if (
            self.augment
            and self.split == "train"
            and np.random.rand() < self.augmentation_probability(y)
        ):
            x_flat = self.augmentor_for(y)(x_flat)

        if self.include_mask:
            x_flat = np.concatenate([x_flat, M.astype(np.float32)], axis=1)

        return torch.from_numpy(x_flat), torch.tensor(y, dtype=torch.long)


def build_class_weights(
    num_classes: int,
    weak_classes: frozenset[int] | set[int],
    weak_weight: float = 2.5,
    device: torch.device | str = "cpu",
    collateral_classes: frozenset[int] | set[int] = frozenset(),
    collateral_weight: float = 1.8,
) -> torch.Tensor:
    """Cross-entropy weights: ``weak_weight`` on weak classes, 1.0 elsewhere.

    V4 adds a third tier, so a class in ``collateral_classes`` takes
    ``collateral_weight`` even when it also appears in ``weak_classes``.
    """
    weights = torch.ones(num_classes, device=device)
    for class_id in weak_classes:
        if 0 <= class_id < num_classes:
            weights[class_id] = weak_weight
    for class_id in collateral_classes:
        if 0 <= class_id < num_classes:
            weights[class_id] = collateral_weight
    return weights
