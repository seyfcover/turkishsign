<div align="center">

<img src="web/assets/logo256.png" width="110" alt="TurkishSign logo">

# TurkishSign

Skeleton-based Turkish Sign Language recognition for the 226-sign AUTSL
vocabulary, with the browser deployment it was evaluated in.

[![Paper](https://img.shields.io/badge/Sensors-10.3390%2Fs26248034-b31b1b?style=flat-square)](https://www.mdpi.com/1424-8220/26/24/8034)
[![AUTSL Top-1](https://img.shields.io/badge/AUTSL_Top--1-86.50%25-informational?style=flat-square)](docs/results.md)
[![Field](https://img.shields.io/badge/field_accuracy-86.62%25-informational?style=flat-square)](docs/results.md)
[![Model](https://img.shields.io/badge/model-3.7_MB-informational?style=flat-square)](docs/architecture.md)
[![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)](LICENSE)

[Quick start](#quick-start) ·
[How it works](#how-it-works) ·
[Results](#results) ·
[Dataset](#field-study-data) ·
[Docs](#documentation) ·
[Türkçe](README.tr.md)

</div>

---

Most published sign-language recognisers work on small vocabularies, do not
generalise to signers they were not trained on, or have never been run outside
a lab. This repository holds a model that was deployed: the network, the
service, the front end, and 1,233 user-validated predictions collected from
real use at turkishsign.com. That deployment has since been retired; the data
it produced is released here in full.

Landmark extraction runs in the browser. MediaPipe Holistic reduces each frame
to 75 points before it leaves the device, so the server receives about 500 KB
of coordinates instead of video, the whole thing fits in one CPU container, and
camera frames stay on the user's machine.

## Quick start

```bash
git clone https://github.com/seyfcover/turkishsign.git
cd turkishsign
make up
```

Open <http://localhost:8080>, allow the camera, and sign.

| | |
|---|---|
| Front end | <http://localhost:8080> |
| API docs (Swagger) | <http://localhost:8080/api/docs> |
| Statistics dashboard | <http://localhost:8080/stats> |
| Health | <http://localhost:8080/api/health> |
| Database UI (`make tools`) | <http://localhost:8081> |

`make up` builds the API image and starts PostgreSQL beside it. The four model
checkpoints are tracked in the repository, so predictions work straight away.

The database starts empty, so the statistics page has nothing to show until
the published field-study data is loaded into it:

```bash
make seed
```

The UI can play a reference video for each sign, which a non-signer needs in
order to know what to do. The videos are a release asset of about 36 MB rather
than repository content:

```bash
make samples
```

<details>
<summary>Running the API without Docker, changing ports, smoke tests</summary>

```bash
make venv          # .venv + CPU torch + dev dependencies
make dev           # Postgres in Docker, uvicorn with autoreload on the host
```

By hand:

```bash
docker compose --project-directory deploy -f deploy/docker-compose.yml up -d postgres

cd serve
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
DATABASE_URL=postgresql+asyncpg://autsl_user:autsl_password@localhost:5432/autsl_db \
FORCE_CPU=1 uvicorn app.main:app --reload --port 8080
```

Ports already taken:

```bash
cp deploy/.env.example deploy/.env
# edit API_PORT / POSTGRES_PORT / ADMINER_PORT
make up
```

Checks:

```bash
make smoke                      # posts one synthetic sequence end to end
make test                       # 51 tests, no GPU and no database needed
curl -s localhost:8080/api/health | jq '{status, models_loaded, device}'
```
</details>

## How it works

```mermaid
flowchart LR
    A["Camera<br/>~2 s"] --> B["MediaPipe Holistic<br/>in the browser"]
    B --> C["75 landmarks x T frames"]
    C -->|"POST /api/predict<br/>~500 KB JSON"| D["Normalise + resample<br/>to (50, 300)"]
    D --> E["4 x CNN-FPM-BiLSTM-Att"]
    E --> F["softmax average"]
    F --> G["Top-5, per-model votes,<br/>confidence"]
    G --> H["user feedback<br/>to PostgreSQL"]
```

**The model.** 960,098 parameters, 3.7 MB in fp32, about 42 M multiply-adds per
50-frame sequence. A 1-D CNN, then a Feature Pyramid Module of four parallel
dilated convolutions (rates 1, 2, 4, 8), then a BiLSTM, then additive temporal
attention, then a 226-way classifier. Of those components only the attention
module survives a controlled ablation; see [Results](#results).

**The ensemble.** Three of the four checkpoints sit within half a point of each
other on the benchmark (86.05 to 86.50%) and the fourth reaches 82.82%, yet in
the field they spread by almost seven points (76.2 to 83.1%). Averaging their
softmax outputs beats every member on the field data. How many of the four
agree is also a usable confidence signal.

Layer diagrams and the request sequence: [docs/architecture.md](docs/architecture.md).

## Results

### AUTSL signer-independent test split (n = 3,742)

| Model | Top-1 | Top-5 | classes &lt;60% | classes &lt;80% |
|---|---:|---:|---:|---:|
| Run2 | 82.82% | 97.62% | 26 | 84 |
| Optimized | 86.45% | 97.33% | 16 | 58 |
| V2 Augmented | 86.05% | 97.54% | 17 | 54 |
| **V3 Augmented (deployed)** | **86.50%** | **98.10%** | **15** | 56 |
| V4 Class-Adaptive | 85.57% | 97.57% | 20 | 62 |
| Four-model ensemble | 89.23% | 98.72% | — | — |

All four deployed checkpoints share the CNN-FPM-BiLSTM-Attention architecture;
they differ in training configuration ([docs/training.md](docs/training.md)).
An earlier baseline run is excluded: its checkpoint does not match the
architecture it was recorded under and its training log is lost. It is kept at
`ml/checkpoints/autsl_t50_full_run1/` so the claim can be checked, as is V4 at
`ml/checkpoints/autsl_v4/`; neither is deployed, so neither sits under
`serve/models/`.

### Controlled ablation, six seeds per configuration

Each row removes one component from the V3 configuration and keeps data,
augmentation, loss, optimiser and epoch budget identical. `p` is a Welch
t-test against the full model.

| Configuration | Params | Top-1 | Δ | p |
|---|---:|---:|---:|---:|
| Full model (V3) | 960,098 | 85.15 ± 1.04% | — | — |
| w/o attention | 894,050 | 82.37 ± 1.20% | −2.79 | **0.002** |
| FPM → capacity-matched single scale | 960,098 | 84.42 ± 1.17% | −0.73 | 0.28 |
| w/o class-adaptive augmentation | 960,098 | 85.36 ± 0.62% | +0.21 | 0.68 |
| w/o detection mask | 912,098 | 85.45 ± 0.51% | +0.30 | 0.55 |
| w/o weighted loss | 960,098 | 86.08 ± 0.59% | +0.92 | 0.10 |
| w/o FPM | 696,034 | 86.09 ± 0.60% | +0.94 | 0.09 |

Attention is the only component whose removal measurably hurts. Removing the
FPM does not: the point estimate improves and the capacity-matched single-scale
variant is no better, so the multi-scale argument for the FPM does not hold at
this model size. The FPM is kept in the deployed configuration because the
released checkpoints were trained with it.

Two further notes, because single runs are easy to over-read. The deployed V3
checkpoint scores 86.50% but it is one run, and its weak-class list was derived
from test accuracy, so it is not comparable with the means above. And the 3.7
point gap between Run2 and V3 is a training-configuration effect, not an FPM
effect: the two share an architecture.

Full table including Top-5, validation accuracy and epochs to 70% validation:
[`ml/results/revision/SUMMARY.md`](ml/results/revision/SUMMARY.md).

### Field study, 1,233 user-validated predictions

| Model | AUTSL Top-1 | Field | Drop |
|---|---:|---:|---:|
| V3 Augmented | 86.50% | 83.13% | −3.37 |
| Optimized | 86.45% | 79.89% | −6.56 |
| V2 Augmented | 86.05% | 77.94% | −8.11 |
| Run2 | 82.82% | 76.16% | −6.66 |
| **Four-model ensemble** | 89.23% | **86.62%** | −2.61 |

Every model loses ground outside the lab, the ensemble included. What the
ensemble does is beat its best member on the field data by three and a half
points, 86.62% against 83.13%.

Ensemble confidence tracks accuracy closely enough to be worth showing to a
user:

| Ensemble confidence | Predictions | Accuracy |
|---|---:|---:|
| 0.8 – 1.0 | 491 | 98.57% |
| 0.6 – 0.8 | 303 | 94.39% |
| 0.4 – 0.6 | 244 | 78.69% |
| 0.2 – 0.4 | 178 | 57.87% |
| 0.0 – 0.2 | 17 | 17.65% |

So does agreement among the four models:

| Models agreeing | Share | Accuracy |
|---|---:|---:|
| 4 of 4 | 58.2% | 97.91% |
| 3 of 4 | 22.6% | 83.51% |
| 2 of 4 | 16.6% | 60.98% |
| 1 of 4 | 2.5% | 22.58% |

Server-side inference on one core of an i5-11400H takes 4.0 ms for a single
model and 17.7 ms for the ensemble (95th percentiles 5.1 and 21.9 ms).
Client-side landmark extraction costs 32.5 ms per frame, inside the 40 ms
budget of a 25 fps capture loop.

Error analysis, confusion pairs and per-sign accuracy:
[docs/results.md](docs/results.md).

## Field-study data

`data/field-study/` holds what the deployed service recorded, as plain CSV.
The study ran over nine days between **17 March and 2 May 2026**; the files
also carry 38 later requests, which are the authors' own testing after the
study ended and are flagged by the `in_study_window` column.

| File | Rows | In study window | What it is |
|---|---:|---:|---|
| `predictions.csv` | 2,017 | 1,979 | Every request: ensemble top-5, frame count, landmark miss rate |
| `model_predictions.csv` | 8,068 | 7,916 | Each model's top-5 behind each request |
| `feedback.csv` | 1,235 | 1,233 | User verdict and the correct sign when wrong |
| `model_feedback.csv` | 4,940 | 4,932 | Per-model verdicts |
| `summary_*.csv` | — | — | Six aggregates: model accuracy, calibration, consensus, frame quality, per-sign accuracy, confusion pairs |

Summary tables carry Turkish and English sign names, so they read without a
join. Request provenance (IP address, session, user agent) is not exported;
`client_id` is a pseudonymous per-browser number.

Regenerate them from a running instance:

```bash
make export-data      # serve/scripts/export_field_study.py
```

Schema and the AUTSL download: [data/README.md](data/README.md).

## Repository layout

```
turkishsign/
├── ml/                  Training: library, pipeline scripts, result artefacts
│   ├── src/tsl/           model, features, dataset, augmentation, ablation
│   ├── scripts/           cache -> train -> evaluate -> realtime demo
│   └── results/           curves, confusion matrices, per-class accuracy
├── serve/               The API
│   ├── app/               api/ ml/ db/ core/
│   ├── models/            the four deployed checkpoints (tracked)
│   ├── tests/             51 tests
│   └── Dockerfile
├── web/                 Front end: recogniser and stats dashboard, no build step
│   ├── index.html         capture and recognition
│   ├── stats.html         dashboard over /api/stats/*
│   └── js/ css/ assets/   modules, styles, logo
├── deploy/              docker compose (dev and prod), nginx, Cloudflare Tunnel
├── data/field-study/    Released CSVs from the deployment
└── docs/                Architecture, API, training, deployment, results, figures
```

## Training

AUTSL is not redistributed here. Get it from
[its official page](https://cvml.ankara.edu.tr/datasets/), then:

```bash
pip install -r ml/requirements.txt

python ml/scripts/build_holistic_cache.py      # one-off and slow: MediaPipe over every video
python ml/scripts/train_v3_augmented.py        # the deployed model
python ml/scripts/evaluate.py                  # Top-1/Top-5, confusion matrix
python ml/scripts/evaluate_ensemble.py         # the four-model ensemble
```

The split is 28,142 train / 4,418 validation / 3,742 test videos, signer
independent.

To reproduce the ablation table above:

```bash
python ml/scripts/revision/run_all.py --seeds 1 2 3 4 5 6
```

Try a trained model on your own webcam, with no server involved:

```bash
python ml/scripts/realtime_demo.py --ckpt serve/models/autsl_v3_augmented/best_model_v3.pt
```

Pipeline and hyperparameters: [docs/training.md](docs/training.md).

## Deployment

Production runs behind a Cloudflare Tunnel, so the host publishes no port,
needs no inbound firewall rule and holds no certificate; TLS terminates at the
Cloudflare edge.

```mermaid
flowchart LR
    U["user"] -->|HTTPS| CF["Cloudflare edge<br/>TLS, WAF, cache"]
    CF -.->|"outbound tunnel<br/>no open port"| CD["cloudflared"]
    CD --> N["nginx<br/>static + /api proxy"]
    N --> A["FastAPI :8080"]
    A --> P[("PostgreSQL")]
```

```bash
cp deploy/.env.example deploy/.env    # set POSTGRES_PASSWORD and TUNNEL_TOKEN
make image
make prod-up
```

Tunnel setup, backups and upgrades: [docs/deployment.md](docs/deployment.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System and model diagrams, request sequence, adding a model |
| [docs/api.md](docs/api.md) | Every endpoint, payloads, error codes |
| [docs/training.md](docs/training.md) | Data pipeline, training runs, hyperparameters |
| [docs/deployment.md](docs/deployment.md) | Localhost, Cloudflare Tunnel, operations |
| [docs/results.md](docs/results.md) | Benchmark and field results, error analysis |
| [docs/realtime-demo.md](docs/realtime-demo.md) | Webcam scripts without Docker |
| [data/README.md](data/README.md) | Dataset schema and provenance |

## Limitations

- **Isolated signs only.** One sign per recording. Continuous signing, where
  signs blend into each other, is a harder problem and not addressed here.
- **226 signs.** Enough for a demonstrator, far from the language.
- **No Deaf signers in the field study.** The nine participants had no
  sign-language training, so the field numbers are a robustness and usability
  test of the pipeline, not an accuracy estimate for the target population.
- **Grammar is out of scope.** Facial expression and body grammar carry real
  meaning in Turkish Sign Language; this model sees hands and upper body.
- **The benchmark flatters the models.** Expect 3 to 8 points lower in the
  field than on the AUTSL test split.
- **Feedback was optional.** 62.3% of requests were rated, and rated requests
  had higher mean confidence than skipped ones (0.68 against 0.41), so the
  field accuracy above is likely optimistic.

## License and credits

This repository is the artefact behind:

> Harman, G.; Taş, S. A Lightweight Skeleton-Based Recognizer for Turkish Sign
> Language and Its In-the-Wild Web Deployment for Accessibility. *Sensors*
> **2026**, *26*(24), 8034.
> [doi:10.3390/s26248034](https://www.mdpi.com/1424-8220/26/24/8034)

Please cite the article rather than the repository; [CITATION.cff](CITATION.cff)
resolves to it. Code is under the [MIT License](LICENSE). The dataset and the
weights trained on it are not: see [NOTICE](NOTICE).

- **AUTSL dataset** — Sincan & Keles, *IEEE Access*, 2020. Covered by its own
  licence; download it from the authors, not from here.
- **MediaPipe** — Google, Apache-2.0.
- **PyTorch**, **FastAPI**, **SQLAlchemy** — their respective licences.

Work carried out at the Department of Computer Engineering, Yalova University.

The sign names, example videos and field-study data describe Turkish Sign
Language as used by its community. Treat this system as an assistive
demonstrator, never as a substitute for a qualified human interpreter.
