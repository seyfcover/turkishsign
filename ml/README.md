<div align="center">
  <img src="../web/assets/logo128.png" width="80" alt="TurkishSign">
  <h1>ml — training and evaluation</h1>
</div>

Everything that produces a checkpoint. The serving side is in
[`../serve/`](../serve) and shares nothing at runtime.

```
ml/
├── src/tsl/            importable library
│   ├── model.py          CNN-FPM-BiLSTM-Attention
│   ├── features.py       MediaPipe extraction, normalisation, resampling
│   └── dataset.py        cached-landmark AUTSL dataset
├── scripts/            entry points, one per pipeline stage
├── results/            ✅ tracked: curves, confusion matrices, per-class CSVs
└── checkpoints/        ⛔ gitignored: training output
```

## Scripts

```mermaid
flowchart LR
    A["AUTSL videos"] --> B["build_holistic_cache.py"]
    B --> C["train_*.py"]
    C --> D["evaluate.py"]
    D --> E["evaluate_ensemble.py"]
    C --> F["realtime_demo.py"]

    style B fill:#eef2ff,stroke:#6366f1
    style C fill:#fef3c7,stroke:#f59e0b
    style D fill:#ede9fe,stroke:#7c3aed
```

| Script | Stage |
|---|---|
| `build_holistic_cache.py` | Videos → normalised landmark cache. Slow, runs once |
| `build_label_npz.py` | Build an `.npz` for a single label, for quick experiments |
| `inspect_npz.py` | Report shapes and dimensions of a cache file |
| `train_baseline.py` | Plain training from the cache (Run1 / Run2) |
| `train_optimized.py` | Tuned schedule and regularisation |
| `train_v2_augmented.py` | Global spatial augmentation |
| **`train_v3_augmented.py`** | **The final model: 86.50% Top-1** |
| `train_v4_class_adaptive.py` | Augmentation aimed at weak classes |
| `evaluate.py` | Top-1/Top-5, confusion matrix, per-class accuracy |
| `evaluate_ensemble.py` | Softmax-averaged ensemble over four checkpoints |
| `realtime_demo.py` | Webcam inference, current checkpoint format |
| `realtime_demo_legacy.py` | Webcam inference, pre-metadata checkpoints |
| `debug_landmarks.py` | Draw landmarks live, to debug extraction |
| `update_checkpoint.py` | Add missing metadata to an old checkpoint |

Every script takes `--help` and resolves paths against the repository, so the
working directory does not matter.

## Quick start

```bash
pip install -r requirements.txt            # from ml/
python scripts/build_holistic_cache.py     # needs data/AUTSL/ — see ../data/README.md
python scripts/train_v3_augmented.py
python scripts/evaluate.py
```

→ [../docs/training.md](../docs/training.md) for hyperparameters, the
augmentation story and how to deploy a trained checkpoint.

## `results/` — what is tracked

Small artefacts per run, kept so the paper's figures can be rebuilt without
retraining:

| Run | Contents |
|---|---|
| `autsl_v3_augmented/` | Training history (CSV/JSON/PNG), confusion matrix, per-class accuracy, `scores.txt` |
| `autsl_t50_optimized/` | History, confusion matrix, per-class accuracy |
| `autsl_augmented_v2/` | History, confusion matrix, per-class accuracy |
| `autsl_t50_full_run2/` | Same architecture, no augmentation |
| `autsl_t50_full_run1/` | A run recorded as a BiLSTM-only baseline; its checkpoint has the full architecture, so it is not reported in the paper |
| `autsl_v4/` | Class-adaptive run, for the V3-vs-V4 comparison |
| `revision/test_predictions.npz` | Per-sample test predictions and top-5, every model plus the ensemble |

The four deployed checkpoints live in [`../serve/models/`](../serve/models),
which the service scans at start-up. V4 and Run1 are not deployed, so they are
kept out of that directory, but the paper reports their accuracy and they are
tracked under `checkpoints/autsl_v4/` and `checkpoints/autsl_t50_full_run1/`.
No other training checkpoint is tracked.

## The parity contract

`src/tsl/features.py` defines the pre-processing the checkpoints were trained
with. `../serve/app/ml/preprocess.py` re-implements exactly
`normalize_sequence` and `resample_sequence`, so that the production image
needs neither MediaPipe nor OpenCV.

Change one and you must change the other;
[`../serve/tests/test_parity.py`](../serve/tests/test_parity.py) compares them
to 1e-6 and fails otherwise. A silent divergence would mean serving the model
inputs it was never trained on, which no test downstream would catch.
