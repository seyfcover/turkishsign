<div align="center">
  <img src="../web/assets/logo128.png" width="80" alt="TurkishSign">
  <h1>serve — the API</h1>
</div>

FastAPI service: landmarks in, ranked signs out, feedback stored.

```
serve/
├── app/
│   ├── main.py          app factory, lifespan, static mounts
│   ├── api/             one router per concern
│   │   ├── predict.py     POST /predict
│   │   ├── feedback.py    POST /feedback, /feedback/detailed
│   │   ├── predictions.py GET  /predictions/recent, /predictions/{id}
│   │   ├── stats.py       GET  /stats/*
│   │   ├── health.py      GET  /health, /labels
│   │   └── deps.py        shared dependencies
│   ├── ml/
│   │   ├── architecture.py  CNN-FPM-BiLSTM-Attention
│   │   ├── preprocess.py    normalise · resample · mask
│   │   └── registry.py      discovery, loading, ensembling
│   ├── db/              async engine, session, ORM models
│   ├── core/            settings, the 226-label table
│   ├── data/labels.csv  ClassId → TR / EN
│   └── schemas.py       request and response models
├── models/              the four deployed checkpoints (tracked)
├── scripts/             export_field_study.py, init_db.py, smoke_test.py
├── tests/               51 tests
└── Dockerfile
```

## Run it

```bash
make up            # from the repository root: API + PostgreSQL on :8080
make dev           # or: PostgreSQL in Docker, uvicorn with --reload on the host
```

By hand:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
DATABASE_URL=postgresql+asyncpg://autsl_user:autsl_password@localhost:5432/autsl_db \
FORCE_CPU=1 uvicorn app.main:app --reload --port 8080
```

| | |
|---|---|
| Front-end | <http://localhost:8080> |
| Swagger | <http://localhost:8080/api/docs> |
| ReDoc | <http://localhost:8080/api/redoc> |
| Statistics | <http://localhost:8080/stats> |
| Health | <http://localhost:8080/api/health> |

## Test

```bash
make test                               # 51 tests
python -m pytest tests -v
python -m pytest tests/test_parity.py   # training/serving pre-processing agree
```

Tests run on in-memory SQLite with a stub model registry: no GPU, no
PostgreSQL, no checkpoints needed.

## Adding a model

Drop a directory holding one `*.pt` into `models/` and restart. The directory
name becomes the model name in the API and in the database. There is no list to
edit.

```
models/my_run/best.pt   →   appears in /api/health and in the ensemble
```

Each checkpoint carries its own `input_dim`, `num_classes`, `target_len` and
`include_mask`; a model with fewer than 226 outputs is zero-padded before
averaging.

## Docker

The image is built from the **repository root**, because it needs `web/` too:

```bash
docker build -f serve/Dockerfile -t turkishsign/api:latest .
```

Torch comes from the CPU wheel index; the CUDA build adds about 2 GB that a
300-dimensional model has no use for.

## Notes

- Every route answers twice: under `/api/...` (canonical, documented) and at
  the bare path (hidden from the schema, for direct and legacy calls).
- A model that throws during inference is reported in the response and skipped;
  the request still succeeds with the rest.
- One feedback per prediction, enforced with a `409`. The field-study dataset
  depends on that.
- The statistics endpoints use PostgreSQL-specific SQL and are not covered by
  the SQLite test suite.

→ [../docs/api.md](../docs/api.md) · [../docs/architecture.md](../docs/architecture.md)
