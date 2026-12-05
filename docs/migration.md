# Migration notes

The repository was reorganised in November 2026, from a working directory into
something publishable. This page maps the old layout to the new one. It only
matters if you have an older checkout or local scripts that reference the old
paths.

## What changed, and why

| Before | After | Reason |
|---|---|---|
| `autsl-api/` and `autsl-service/` | `serve/` | The two trees were byte-identical copies of the same service |
| `autsl-service/web/` | *(removed)* | A third, older copy of the same front-end |
| `templates/index.html` + `html/index.html` | `web/index.html` | The two differed only in the `/api` prefix; the API now answers at both, so `build-frontend.sh` is gone |
| `src/` and `src/final/` | `ml/src/tsl/` and `ml/scripts/` | A library and its entry points, separated |
| `models/` | `ml/checkpoints/` (gitignored) and `ml/results/` (tracked) | Weights and analysis artefacts have different lifetimes |
| `models_deep/` | `ml/checkpoints/legacy_deep/` | Pre-AUTSL experiment, kept for reference |
| `autsl-api/static/*.mp4` | `web/samples/` | Reference videos are a release asset, not repository content |
| `autsl-service/logos/` | `web/assets/` | Also wired into the page as favicons |
| `data/SignList_ClassId_TR_EN.csv` | also `serve/app/data/labels.csv` | The service owns its own copy; CI checks they match |
| *(new)* | `data/field-study/` | The deployment's database, exported as CSV |
| *(new)* | `deploy/` | Compose files, nginx and the tunnel in one place |
| *(new)* | `serve/tests/` | 51 tests; there were none |

## Script renames

Names now say what the script does rather than when it was written.

| Before | After |
|---|---|
| `src/final/build_autsl_holistic_cache.py` | `ml/scripts/build_holistic_cache.py` |
| `src/final/build_final_label_npz.py` | `ml/scripts/build_label_npz.py` |
| `src/final/inspect_final_npz_dims.py` | `ml/scripts/inspect_npz.py` |
| `src/final/train_autsl_from_cache.py` | `ml/scripts/train_baseline.py` |
| `src/final/newTrain.py` | `ml/scripts/train_optimized.py` |
| `src/final/train_augmented.py` | `ml/scripts/train_v2_augmented.py` |
| `src/final/train_augv3.py` | `ml/scripts/train_v3_augmented.py` |
| `src/final/train_v4.py` | `ml/scripts/train_v4_class_adaptive.py` |
| `src/final/evaluate_autsl_v3.py` | `ml/scripts/evaluate.py` |
| `src/final/ensemble_test_autsl.py` | `ml/scripts/evaluate_ensemble.py` |
| `src/final/realtime_cam_autsl_v3_predict.py` | `ml/scripts/realtime_demo.py` |
| `src/final/realtime_cam_autsl_deep_predict.py` | `ml/scripts/realtime_demo_legacy.py` |
| `src/final/realtime_cam_final_debug_points.py` | `ml/scripts/debug_landmarks.py` |
| `src/deep_model.py` | `ml/src/tsl/model.py` |
| `src/features.py` | `ml/src/tsl/features.py` |
| `src/final/autsl_cache_dataset.py` | `ml/src/tsl/dataset.py` |

Scripts also no longer depend on the working directory: paths resolve against
the repository, and imports come from the `tsl` package instead of `sys.path`
manipulation.

## API changes

The service was split from one 719-line `app.py` into routers. Behaviour is
unchanged where it was correct; a regression check confirmed the refactored
pipeline produces bit-identical probabilities to the original on the same
input.

| Before | After | Note |
|---|---|---|
| `/label-stats` | `/api/stats/labels` | |
| `/model-label-stats` | `/api/stats/model-labels` | |
| `/ensemble-stats` | `/api/stats/ensemble` | |
| `/model-stats` | `/api/stats/models` | |
| `/predict`, `/feedback`, … | unchanged, plus `/api/…` | Both prefixes work |
| *(new)* | `/api/labels` | The 226-sign table |

Fixed along the way:

- `/predictions/recent` was unreachable: it was declared after
  `/predictions/{prediction_id}`, so `recent` was parsed as an id and returned
  `422`. It is now declared first, and a test pins the ordering.
- `POST /feedback/detailed` parsed its body by hand with `print()` debugging
  and could leave a partially written record when a model name was wrong. It
  now validates with Pydantic and writes atomically.
- Duplicate feedback returned `400`; it now returns `409`, which is what the
  condition is.
- Prediction responses now carry `label_tr` and `label_en` alongside the class
  index.
- A hardcoded four-entry `MODEL_CONFIGS` dict was replaced by directory
  discovery in `serve/models/`.

## Database

The schema is unchanged. Table and column names were deliberately kept so the
deployed database, and the field-study data in it, reads without a
migration. `datetime.utcnow` was replaced by an equivalent non-deprecated call
that still writes naive UTC, matching the existing `timestamp without time
zone` columns.

## `old/`

Superseded trees were moved to `old/` rather than deleted, and `old/` is
gitignored. It holds the previous `autsl-api/`, `autsl-service/`, `src/`,
`models/`, `models_deep/`, the archive zips and the manuscript. Nothing in the
new layout reads from it; it is there so nothing is lost locally.

It is **not** part of the repository. A fresh clone will not have it, and
nothing in the build, the tests or CI depends on it.
