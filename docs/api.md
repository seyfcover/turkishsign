# API reference

Base URL on localhost: `http://localhost:8080`. Interactive docs:
`/api/docs` (Swagger) and `/api/redoc`.

Every path below also answers without the `/api` prefix (`/predict`,
`/health`, …). The prefixed form is canonical.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/predict` | Recognise a sign from landmarks |
| `POST` | `/api/feedback` | Rate an ensemble prediction |
| `POST` | `/api/feedback/detailed` | Rate the ensemble and every member |
| `GET` | `/api/feedback/{prediction_id}` | Read a verdict |
| `GET` | `/api/predictions/recent` | Latest predictions |
| `GET` | `/api/predictions/{prediction_id}` | One prediction in full |
| `GET` | `/api/labels` | The 226 sign labels |
| `GET` | `/api/health` | Model and database readiness |
| `GET` | `/api/stats/ensemble` | Overall ensemble accuracy |
| `GET` | `/api/stats/models` | Accuracy per model |
| `GET` | `/api/stats/labels` | Accuracy per sign |
| `GET` | `/api/stats/model-labels` | Accuracy per model per sign |

---

## `POST /api/predict`

Request:

```json
{
  "landmarks": [
    [[0.51, 0.42, -0.01], [0.49, 0.43, -0.02], "... 75 points per frame ..."],
    "... T frames ..."
  ],
  "user_intended_label": 42
}
```

- `landmarks` — `(T, 75, 3)`. 75 = 33 pose + 21 left-hand + 21 right-hand
  MediaPipe Holistic landmarks, in that order. Use `null` for a coordinate
  MediaPipe could not localise; the mask channel records it and the model is
  trained to cope. `T` is free: the server resamples to 50 frames. Around 50–60
  frames (about 2 s at 25–30 fps) matches the training distribution.
- `user_intended_label` — optional. The sign the user meant to make, when the
  UI knows; stored for later analysis, never used for inference.

Response `200`:

```json
{
  "prediction_id": 2093,
  "top1": {"label": 15, "prob": 0.9617, "label_tr": "arkadas", "label_en": "friend"},
  "top5": [
    {"label": 15, "prob": 0.9617, "label_tr": "arkadas", "label_en": "friend"},
    {"label": 8,  "prob": 0.0121, "label_tr": "aile",     "label_en": "family"}
  ],
  "models": {
    "autsl_v3_augmented":  {"top1": {"label": 15, "prob": 0.987}, "top5": []},
    "autsl_t50_optimized": {"top1": {"label": 15, "prob": 0.944}, "top5": []},
    "autsl_augmented_v2":  {"top1": {"label": 15, "prob": 0.901}, "top5": []},
    "autsl_t50_full_run2": {"error": "…"}
  },
  "miss_percent": 3.92,
  "num_models_used": 3
}
```

- `miss_percent` — share of the 75 expected landmarks MediaPipe missed, after
  resampling. A useful quality signal: above roughly 30%, accuracy drops
  (see [results.md](results.md)).
- A model that fails appears with an `error` and is excluded from the average;
  the request still succeeds. `num_models_used` says how many contributed.
- Keep `prediction_id` to post feedback later.

Errors: `400` malformed landmark array (wrong landmark or coordinate count,
ragged frames) · `422` schema violation (for example an empty list) ·
`503` no model is loaded, or all of them failed.

---

## `POST /api/feedback`

```json
{
  "prediction_id": 2093,
  "is_correct": false,
  "correct_label": 112,
  "correct_label_text": "kimlik",
  "confidence": "sure",
  "notes": null
}
```

`confidence` is one of `very_sure`, `sure`, `unsure`. When `is_correct` is
false, `correct_label` is what makes confusion-pair analysis possible, so send it.

Returns `201` with the stored record. A prediction can be rated **once**: a
second attempt returns `409`. An unknown `prediction_id` returns `404`.

---

## `POST /api/feedback/detailed`

Rates the ensemble and each member in one atomic call.

```json
{
  "prediction_id": 2093,
  "ensemble_feedback": {"prediction_id": 2093, "is_correct": true, "confidence": "very_sure"},
  "model_feedbacks": [
    {
      "model_name": "autsl_v3_augmented",
      "predicted_label": 15, "predicted_label_text": "arkadas", "predicted_prob": 0.987,
      "is_correct": true, "model_confidence": "sure"
    }
  ]
}
```

Every `model_name` must have taken part in that prediction, otherwise the call
returns `400` and writes nothing at all. Returns `201` with
`model_feedbacks_count`.

---

## `GET /api/health`

```json
{
  "status": "ok",
  "version": "2.2.0",
  "device": "cpu",
  "database": "up",
  "models_loaded": 4,
  "model_names": ["autsl_augmented_v2", "autsl_t50_full_run2",
                  "autsl_t50_optimized", "autsl_v3_augmented"],
  "models": [{"name": "autsl_v3_augmented", "checkpoint": "best_model_v3.pt",
              "num_classes": 226, "input_dim": 300, "target_len": 50,
              "include_mask": true}],
  "failed": [],
  "input_dim": 300, "num_classes": 226, "target_len": 50, "include_mask": true
}
```

Always `200`, so a probe can tell "process alive" from "fully ready". Read
`status`: `ok` means models loaded and the database reachable, `degraded` means
one of those is missing; `failed` and `database` say which.

---

## `GET /api/labels`

```json
{"count": 226, "labels": [{"label": 0, "tr": "abla", "en": "sister"}]}
```

Lets a client render predictions without hard-coding the vocabulary.

---

## Statistics

All four return `{"stats": [ … ]}` and read only the feedback tables, so they
report **field** accuracy, not benchmark accuracy.

- `/api/stats/ensemble` — totals and overall accuracy.
- `/api/stats/models` — one row per model.
- `/api/stats/labels?min_samples=2&limit=300` — per sign, aggregated per
  session: a session counts as correct when at least half its models were.
- `/api/stats/model-labels?limit=5000` — the cross-product, for "which model is
  best at which sign".

These queries use PostgreSQL-specific SQL (`width_bucket`, `bool_or`,
`regexp_replace`). The same numbers are exported as CSV by
`serve/scripts/export_field_study.py`.

---

## Client example

```bash
# health
curl -s localhost:8080/api/health | jq '{status, models_loaded}'

# predict, then rate the result
PID=$(curl -s -X POST localhost:8080/api/predict \
        -H 'Content-Type: application/json' \
        -d @sequence.json | jq .prediction_id)

curl -s -X POST localhost:8080/api/feedback \
     -H 'Content-Type: application/json' \
     -d "{\"prediction_id\": $PID, \"is_correct\": true, \"confidence\": \"sure\"}"
```

Or synthesise a request end to end:

```bash
python serve/scripts/smoke_test.py --url http://localhost:8080
```
