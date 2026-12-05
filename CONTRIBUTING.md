# Contributing

Thanks for taking a look. Issues and pull requests are both welcome.

## Getting set up

```bash
git clone https://github.com/seyfcover/turkishsign.git
cd turkishsign
make up          # API + PostgreSQL on localhost:8080
make test        # 51 tests; no GPU, no database, no checkpoints needed
```

For work on the API itself, an editable environment is faster:

```bash
make venv
make dev         # uvicorn with --reload against the Dockerised database
```

## Before opening a pull request

```bash
make test
make lint
```

Both run in CI. `make fmt` applies the formatting rather than just checking it.

## What to know before changing things

**Pre-processing is duplicated on purpose.** `ml/src/tsl/features.py` and
`serve/app/ml/preprocess.py` implement the same normalisation and resampling,
so the production image needs neither MediaPipe nor OpenCV. Change one and you
must change the other; `serve/tests/test_parity.py` enforces it. A silent
divergence means serving the model inputs it was never trained on.

**The model architecture is checkpoint-compatible.** Renaming a layer or
changing a channel count in `serve/app/ml/architecture.py` breaks
`load_state_dict(strict=True)` against the published checkpoints. If you need a
new architecture, add it alongside rather than editing this one.

**Database column names are load-bearing.** The deployed instance holds the
field-study data the paper is built on. Renaming a column in
`serve/app/db/models.py` without a migration orphans it.

**One feedback per prediction.** The duplicate rejection in
`serve/app/api/feedback.py` is not defensive coding, it is what keeps the
dataset one-verdict-per-sample. Please do not relax it to an upsert.

**Adding a model needs no code.** Drop a directory with one `*.pt` into
`serve/models/`. If you find yourself editing a list of model names, something
has gone wrong.

## Style

- Python 3.11, formatted and linted with `ruff`.
- Type hints on anything public.
- Comments explain *why*; the code already says *what*.
- Docstrings on modules and on non-obvious functions.
- English in code and documentation. The user interface is Turkish.

## Tests

```bash
cd serve
python -m pytest tests -v
python -m pytest tests/test_preprocess.py   # pre-processing contract
python -m pytest tests/test_api.py          # endpoints, with a stub registry
python -m pytest tests/test_parity.py       # training/serving agreement
```

Tests use in-memory SQLite and a stub model registry, so the whole suite runs
in about ten seconds. Please keep it that way: a slow suite is a suite nobody
runs.

Worth adding a test for: anything touching pre-processing, any new endpoint,
and any rule about what the API rejects.

## Commits and pull requests

- One concern per pull request.
- Say what changed and why; if behaviour changed, say how you verified it.
- Mention it explicitly if you touched pre-processing, the schema, or the
  architecture.

## Reporting a bug

Useful detail:

- what you ran, and what happened instead;
- `curl -s localhost:8080/api/health | jq` output;
- the browser and OS, for front-end problems;
- whether `make test` passes.

## Where things live

| Area | Start here |
|---|---|
| API behaviour | `serve/app/api/`, [docs/api.md](docs/api.md) |
| Inference, ensembling | `serve/app/ml/registry.py` |
| Pre-processing | `serve/app/ml/preprocess.py`, `ml/src/tsl/features.py` |
| Training | `ml/scripts/`, [docs/training.md](docs/training.md) |
| Front-end | `web/index.html` — one file, no build step |
| Deployment | `deploy/`, [docs/deployment.md](docs/deployment.md) |

## Scope

This is research code published alongside a paper, not a general-purpose sign
language platform. Changes that keep it reproducible, clearer or easier to run
are very welcome. Large feature additions are better discussed in an issue
first.

Please also keep in mind what the system is: an assistive demonstrator over a
226-sign vocabulary, evaluated with nine non-native signers. It is not a
substitute for a qualified human interpreter, and the documentation should
never imply otherwise.
