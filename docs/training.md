<div align="center">
  <img src="../web/assets/logo128.png" width="80" alt="TurkishSign">
  <h1>Training</h1>
</div>

## Pipeline

```mermaid
flowchart TD
    A["AUTSL videos<br/>28,142 train · 4,418 val · 3,742 test"]
    B["build_holistic_cache.py<br/>MediaPipe Holistic per frame"]
    C["data/holistic_cache_T50/<br/>normalised (50, 75, 3) + mask, as .npz"]
    D["train_v3_augmented.py<br/>AdamW · ReduceLROnPlateau · 50 epochs"]
    E["ml/checkpoints/&lt;run&gt;/best_model.pt<br/>weights + metadata"]
    F["evaluate.py<br/>Top-1/5 · confusion · per-class"]
    G["evaluate_ensemble.py<br/>softmax average over 4 models"]
    H["serve/models/&lt;name&gt;/<br/>deployed"]

    A --> B --> C --> D --> E --> F --> G
    E -.->|copy the checkpoint| H

    style B fill:#eef2ff,stroke:#6366f1
    style D fill:#fef3c7,stroke:#f59e0b
    style F fill:#ede9fe,stroke:#7c3aed
    style H fill:#dcfce7,stroke:#22c55e
```

The expensive step is the first one and it runs **once**. Extracting landmarks
from 36,302 videos takes hours; training on the cache then takes minutes per
epoch, because the model reads `(50, 300)` float arrays rather than video.

## Setup

```bash
pip install -r ml/requirements.txt
```

For CUDA training, install the matching torch build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r ml/requirements.txt
```

Get AUTSL from [its official page](https://cvml.ankara.edu.tr/datasets/), which
is not redistributed here, and lay it out as `data/README.md` describes.

Scripts resolve paths against the repository, not the working directory, so
they run from anywhere.

## 1 · Build the landmark cache

```bash
python ml/scripts/build_holistic_cache.py
```

Per frame: MediaPipe Holistic → 75 landmarks (33 pose + 21 + 21 hand) →
shoulder-centred normalisation → linear resampling to `T = 50` → a presence
mask alongside. Written to `data/holistic_cache_T50/{train,val,test}/`.

Untracked landmarks stay `NaN` through normalisation and become zeros with a
mask bit of 0, so the network can tell "at the origin" from "not seen".

## 2 · Train

| Script | Run | What it does |
|---|---|---|
| `train_baseline.py` | Run1/Run2 | Plain training from the cache |
| `train_optimized.py` | Optimized | Tuned schedule and regularisation |
| `train_v2_augmented.py` | V2 Augmented | Global spatial augmentation |
| **`train_v3_augmented.py`** | **V3 Augmented** | **The final model** |
| `train_v4_class_adaptive.py` | V4 | Augmentation targeted at weak classes |

```bash
python ml/scripts/train_v3_augmented.py
python ml/scripts/train_v3_augmented.py --epochs 50 --batch_size 64 --lr 1e-3
```

Checkpoints and curves go to `ml/checkpoints/<run>/` and `ml/results/<run>/`.
Pass `--help` to any script for its full flag list.

### Configuration of the final model

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 0.05 |
| Schedule | ReduceLROnPlateau, halve after 4 epochs without val Top-1 gain |
| Batch size | 64 |
| Epochs | up to 50 (the schedule provides implicit early stopping) |
| Loss | weighted cross-entropy, 2.5 on the 18 weak classes and 1.0 elsewhere; no label smoothing |
| Dropout | 0.5 |
| Input | `T = 50`, `D = 300` (225 coordinates + 75 mask) |
| Augmentation | rotation ±7°, scale 0.97–1.03, Gaussian noise σ = 0.0015, applied with p = 0.80 to the 18 weak classes and p = 0.20 to the rest |

Typical behaviour for V3: loss drops sharply over the first ten epochs, then
validation Top-1 fluctuates between about 70% and 82% (93–97% Top-5) until the
scheduler steps the learning rate down at epochs 40 and 49. The first step adds
about two points and the second about one, and the best checkpoint is the last
epoch (85.54% val Top-1).

### On class-adaptive augmentation

V4 augmented weak classes harder than the rest. Targeted classes improved
(*piknik* 53% → 82%, *tehlike* 59% → 82%) but overall Top-1 fell 86.50% → 85.57%
and the count of sub-60% classes rose from 15 to 20.

Heavily augmenting a class pushes its decision boundary outward, and a
visually similar neighbour that was *not* augmented loses samples to it. If you
try this, measure the neighbours, not only the targets. See
[results.md](results.md).

## 3 · Evaluate

```bash
python ml/scripts/evaluate.py --model_path ml/checkpoints/autsl_v3_augmented/best_model_v3.pt
python ml/scripts/evaluate_ensemble.py
```

Writes Top-1/Top-5, a 226×226 confusion matrix, per-class accuracy CSV and
training-history plots into `ml/results/<run>/`.

## 4 · Deploy a model

Copy the checkpoint into its own directory under `serve/models/` and restart.
Discovery is automatic: the directory name becomes the model name used in the
API and stored in the database:

```bash
mkdir -p serve/models/my_run
cp ml/checkpoints/my_run/best_model.pt serve/models/my_run/
make up
curl -s localhost:8080/api/health | jq '.model_names'
```

A checkpoint should carry `input_dim`, `num_classes`, `target_len` and
`include_mask`. Older ones without that metadata fall back to 300/226/50/true;
to write it in explicitly:

```bash
python ml/scripts/update_checkpoint.py path/to/best_model.pt
```

## Try it on a webcam

```bash
python ml/scripts/realtime_demo.py \
    --ckpt serve/models/autsl_v3_augmented/best_model_v3.pt --cam_index 0
```

→ [realtime-demo.md](realtime-demo.md) for every flag and for debugging
landmark extraction visually.

## Keeping training and serving in step

`serve/app/ml/preprocess.py` re-implements the normalisation and resampling in
`ml/src/tsl/features.py`, so the production image needs neither OpenCV nor
MediaPipe. If you change the pre-processing on one side, change it on both;
`serve/tests/test_parity.py` fails otherwise, and a silent mismatch would mean
the model is served inputs it was never trained on.

```bash
cd serve && python -m pytest tests/test_parity.py -v
```
