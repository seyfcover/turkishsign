"""Model registry: discovery, loading and softmax-averaged ensembling.

A model is a sub-directory of ``settings.model_dir`` containing exactly one
``*.pt`` checkpoint; the directory name becomes the model name used in the API
and stored in the database. Dropping a folder in is all it takes to add a
member to the ensemble -- there is no list to edit.

Each checkpoint carries its own ``input_dim`` / ``num_classes`` /
``target_len`` / ``include_mask`` metadata, so models trained with different
pre-processing settings can coexist.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from app.core.config import settings
from app.ml.architecture import CNN_FPM_BiLSTM_Att

logger = logging.getLogger(__name__)

#: Checkpoint defaults for models saved before metadata was recorded.
DEFAULTS = {"input_dim": 300, "num_classes": 226, "target_len": 50, "include_mask": True}


@dataclass(slots=True)
class LoadedModel:
    name: str
    path: Path
    model: torch.nn.Module
    input_dim: int
    num_classes: int
    target_len: int
    include_mask: bool


@dataclass(slots=True)
class FailedModel:
    name: str
    path: Path
    error: str


@dataclass(slots=True)
class ModelPrediction:
    """One model's ranked output for a single request."""

    name: str
    top_k: list[tuple[int, float]] = field(default_factory=list)
    error: str | None = None


@dataclass(slots=True)
class EnsembleResult:
    top_k: list[tuple[int, float]]
    per_model: list[ModelPrediction]
    miss_ratio: float
    num_models_used: int


def _load_checkpoint(path: Path, device: torch.device) -> LoadedModel:
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except (TypeError, RuntimeError):
        # Older checkpoints were pickled with non-tensor objects.
        ckpt = torch.load(path, map_location=device, weights_only=False)

    meta = {key: type(default)(ckpt.get(key, default)) for key, default in DEFAULTS.items()}

    model = CNN_FPM_BiLSTM_Att(
        input_dim=meta["input_dim"], num_classes=meta["num_classes"], dropout=0.0
    ).to(device)

    # Three checkpoint layouts exist across the training scripts.
    for key in ("model_state_dict", "model_state"):
        if key in ckpt:
            state = ckpt[key]
            break
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    return LoadedModel(
        name=path.parent.name,
        path=path,
        model=model,
        input_dim=meta["input_dim"],
        num_classes=meta["num_classes"],
        target_len=meta["target_len"],
        include_mask=meta["include_mask"],
    )


class ModelRegistry:
    """Holds every loaded model and runs the ensemble."""

    def __init__(self, model_dir: Path, device: torch.device, num_classes: int) -> None:
        self.model_dir = model_dir
        self.device = device
        self.num_classes = num_classes
        self.loaded: list[LoadedModel] = []
        self.failed: list[FailedModel] = []

    # --- lifecycle --------------------------------------------------------

    @classmethod
    def discover(cls) -> ModelRegistry:
        device = torch.device(
            "cuda" if torch.cuda.is_available() and not settings.force_cpu else "cpu"
        )
        registry = cls(settings.model_dir, device, settings.num_classes)
        registry.load_all()
        return registry

    def load_all(self) -> None:
        if not self.model_dir.is_dir():
            logger.error("model directory not found: %s", self.model_dir)
            return

        for sub in sorted(p for p in self.model_dir.iterdir() if p.is_dir()):
            checkpoints = sorted(sub.glob("*.pt"))
            if not checkpoints:
                continue
            path = checkpoints[0]
            if len(checkpoints) > 1:
                logger.warning(
                    "%s holds %d checkpoints, using %s",
                    sub.name,
                    len(checkpoints),
                    path.name,
                )
            try:
                model = _load_checkpoint(path, self.device)
            except Exception as exc:  # a bad checkpoint must not stop the service
                logger.exception("failed to load %s", sub.name)
                self.failed.append(FailedModel(sub.name, path, str(exc)))
                continue
            self.loaded.append(model)
            logger.info(
                "loaded %s (classes=%d, target_len=%d, mask=%s)",
                model.name,
                model.num_classes,
                model.target_len,
                model.include_mask,
            )

        logger.info(
            "%d/%d models ready on %s",
            len(self.loaded),
            len(self.loaded) + len(self.failed),
            self.device.type,
        )

    # --- introspection ----------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return bool(self.loaded)

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.loaded]

    @property
    def reference(self) -> LoadedModel | None:
        """Model whose pre-processing settings drive feature extraction.

        All deployed checkpoints share ``target_len=50`` and ``include_mask``,
        so one feature tensor can feed the whole ensemble.
        """
        return self.loaded[0] if self.loaded else None

    def describe(self) -> dict[str, object]:
        ref = self.reference
        return {
            "device": self.device.type,
            "models_loaded": len(self.loaded),
            "model_names": self.names,
            "models": [
                {
                    "name": m.name,
                    "checkpoint": m.path.name,
                    "num_classes": m.num_classes,
                    "input_dim": m.input_dim,
                    "target_len": m.target_len,
                    "include_mask": m.include_mask,
                }
                for m in self.loaded
            ],
            "failed": [{"name": f.name, "error": f.error} for f in self.failed],
            "input_dim": ref.input_dim if ref else DEFAULTS["input_dim"],
            "num_classes": ref.num_classes if ref else DEFAULTS["num_classes"],
            "target_len": ref.target_len if ref else DEFAULTS["target_len"],
            "include_mask": ref.include_mask if ref else DEFAULTS["include_mask"],
        }

    # --- inference --------------------------------------------------------

    def predict(self, features: np.ndarray, miss_ratio: float, top_k: int) -> EnsembleResult:
        """Run every model on one sample and average their softmax outputs.

        Models with fewer than ``num_classes`` outputs are zero-padded before
        averaging, so a narrower model contributes no mass to classes it was
        never trained on.
        """
        batch = torch.from_numpy(features).unsqueeze(0).to(self.device)  # (1, T, D)

        per_model: list[ModelPrediction] = []
        probs_to_average: list[torch.Tensor] = []

        for entry in self.loaded:
            try:
                with torch.inference_mode():
                    logits, _attention = entry.model(batch)
                    probs = torch.softmax(logits, dim=1)[0]
            except Exception as exc:  # one broken model must not fail the request
                logger.exception("inference failed for %s", entry.name)
                per_model.append(ModelPrediction(name=entry.name, error=str(exc)))
                continue

            per_model.append(ModelPrediction(name=entry.name, top_k=_top_k(probs, top_k)))

            if entry.num_classes < self.num_classes:
                padded = torch.zeros(self.num_classes, device=self.device)
                padded[: entry.num_classes] = probs
                probs = padded
            probs_to_average.append(probs)

        if not probs_to_average:
            raise RuntimeError("every model failed to produce a prediction")

        ensemble = torch.stack(probs_to_average).mean(dim=0)
        return EnsembleResult(
            top_k=_top_k(ensemble, top_k),
            per_model=per_model,
            miss_ratio=miss_ratio,
            num_models_used=len(probs_to_average),
        )


def _top_k(probs: torch.Tensor, top_k: int) -> list[tuple[int, float]]:
    values, indices = torch.topk(probs, k=min(top_k, int(probs.numel())))
    return [(int(i.item()), float(v.item())) for v, i in zip(values, indices, strict=True)]
