<div align="center">
  <img src="../web/assets/logo128.png" width="80" alt="TurkishSign">
  <h1>Webcam demo without Docker</h1>
</div>

Run a trained model straight against your webcam: no server, no database, no
browser. Useful for checking a fresh checkpoint and for debugging landmark
extraction visually.

```bash
pip install -r ml/requirements.txt
```

Scripts resolve paths against the repository, so the working directory does not
matter.

---

## Single model

```bash
python ml/scripts/realtime_demo.py \
    --ckpt serve/models/autsl_v3_augmented/best_model_v3.pt
```

Press **space** to record a window, **q** to quit. Each window is captured,
passed through MediaPipe, normalised, resampled and classified; the top-K
predictions appear on the frame.

| Flag | Default | Meaning |
|---|---|---|
| `--ckpt` | `serve/models/autsl_v3_augmented/best_model_v3.pt` | Checkpoint to load |
| `--cam_index` | `0` | `0` built-in, `1` first external USB camera |
| `--seconds` | `2.0` | Length of each recording window |
| `--topk` | `5` | Predictions to display |
| `--target_len` | from checkpoint | Sequence length; normally 50 |
| `--cpu` | off | Force CPU inference |

### Available checkpoints

| Path | AUTSL Top-1 | Notes |
|---|---:|---|
| `serve/models/autsl_v3_augmented/best_model_v3.pt` | 86.50% | **Final model** — start here |
| `serve/models/autsl_t50_optimized/best_autsl_model.pt` | 86.45% | Tuned schedule |
| `serve/models/autsl_augmented_v2/best_model.pt` | 86.05% | Augmented, earlier weak-class list |
| `serve/models/autsl_t50_full_run2/best_autsl_model.pt` | 82.82% | Same architecture, trained without augmentation |
| `ml/checkpoints/autsl_v4/best_model_v4.pt` | 85.57% | Class-adaptive augmentation |

`ml/checkpoints/` is gitignored, so only the four under `serve/models/` exist
in a fresh clone.

---

## Older checkpoint format

Checkpoints saved before metadata was recorded need the legacy entry point:

```bash
python ml/scripts/realtime_demo_legacy.py --ckpt path/to/old_model.pt
```

Better: write the metadata in once and use the normal script afterwards.

```bash
python ml/scripts/update_checkpoint.py path/to/old_model.pt
```

---

## Debugging landmark extraction

```bash
python ml/scripts/debug_landmarks.py --cam_index 0
```

Draws the 75 landmarks live, with the normalised coordinates alongside. Reach
for this when predictions look random: most of the time the cause is upstream
of the model:

- hands leaving the frame, so hand landmarks go missing;
- backlighting, which costs MediaPipe the hands first;
- standing too far away, leaving too few pixels per hand;
- the wrong camera index, when a virtual camera is installed.

The browser UI shows the same information as `miss_percent` in every
prediction response: the share of the 75 expected landmarks MediaPipe could not
localise. Below 10% is comfortable, above 30% accuracy drops noticeably
(see [results.md](results.md)).

---

## Testing a running service instead

To exercise the real API rather than a local model:

```bash
python serve/scripts/smoke_test.py --url http://localhost:8080
python serve/scripts/smoke_test.py --url https://your-deployment.example --frames 60
```

This posts one synthetic landmark sequence. The prediction is meaningless, but
it proves validation, pre-processing, all four models, the database write and
the response shape all work.
