<div align="center">
  <img src="../web/assets/logo128.png" width="80" alt="TurkishSign">
  <h1>Architecture</h1>
</div>

## The whole system

```mermaid
flowchart LR
    subgraph browser["Browser (the device never uploads video)"]
        cam["getUserMedia<br/>~2 s capture"] --> mp["MediaPipe Holistic<br/>(JS, on-device)"]
        mp --> buf["75 landmarks × T frames<br/>≈ 500 KB JSON"]
        ui["Top-5 + feedback UI"]
    end

    subgraph edge["☁️ Cloudflare"]
        cf["Edge TLS<br/>+ tunnel"]
    end

    subgraph server["Server (one CPU container)"]
        ngx["nginx<br/>/ → web/ · /api/ → api"]
        api["FastAPI<br/>serve/app"]
        pre["preprocess<br/>normalise · resample T=50"]
        reg["ModelRegistry<br/>4 × CNN-FPM-BiLSTM-Att"]
        ens["softmax average"]
        db[("PostgreSQL<br/>predictions · feedback")]
    end

    buf -->|POST /api/predict| cf --> ngx --> api --> pre --> reg --> ens
    ens --> db
    ens -->|top-5 + per-model| ui
    ui -->|POST /api/feedback| cf

    style browser fill:#eef2ff,stroke:#6366f1
    style server fill:#f5f3ff,stroke:#7c3aed
    style edge fill:#fff7ed,stroke:#f59e0b
```

Landmark extraction runs **in the browser**. The server never receives video,
only a `(T, 75, 3)` array of coordinates, roughly 500 KB of JSON for a
two-second recording. That is what makes the deployment cheap enough to run on
a single CPU container, and it means camera frames never leave the device.

## Request path

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant A as FastAPI
    participant M as ModelRegistry
    participant D as PostgreSQL

    B->>B: record ~2 s, run MediaPipe per frame
    B->>A: POST /api/predict {landmarks: (T,75,3)}
    A->>A: normalise · resample → (50, 300)
    A->>M: features
    par four models in one process
        M->>M: autsl_v3_augmented
        M->>M: autsl_t50_optimized
        M->>M: autsl_augmented_v2
        M->>M: autsl_t50_full_run2
    end
    M-->>A: 4 × softmax → mean → top-5
    A->>D: INSERT prediction + 4 model_predictions
    D-->>A: prediction_id
    A-->>B: top-5, per-model results, miss_percent, prediction_id
    B->>A: POST /api/feedback {prediction_id, is_correct, correct_label}
    A->>D: INSERT feedback
```

A model that throws is reported in the response with an `error` and excluded
from the average; the request still succeeds with the remaining members.

## Pre-processing

Four steps turn raw landmarks into the tensor the network was trained on
([`serve/app/ml/preprocess.py`](../serve/app/ml/preprocess.py)):

```mermaid
flowchart TD
    A["raw landmarks<br/>(T, 75, 3), nulls where untracked"]
    B["1 · shoulder normalisation<br/>centre on shoulder midpoint,<br/>scale by shoulder width"]
    C["2 · temporal resampling<br/>linear interp → T = 50"]
    D["3 · mask resampling<br/>presence mask, majority vote"]
    E["4 · flatten + concat<br/>(50,75,3) → (50,225) ⊕ mask(50,75)"]
    F["(50, 300) float32<br/>+ miss_ratio"]

    A --> B --> C --> E
    A --> D --> E --> F

    style B fill:#eef2ff
    style C fill:#eef2ff
    style D fill:#eef2ff
    style F fill:#ede9fe,stroke:#7c3aed
```

Step 1 is what makes the model indifferent to where the signer stands and how
far they are from the camera. Step 3 is why a partially tracked frame still
contributes: the mask tells the network which coordinates are real.

## Model

`CNN-FPM-BiLSTM-Attention`, 960,098 trainable parameters and 3.7 MB of weights
in fp32 ([`serve/app/ml/architecture.py`](../serve/app/ml/architecture.py)).
The checkpoint files are larger than that: `best_model_v3.pt` is 12 MB because
it also stores the AdamW moment buffers, which inference never reads.

```mermaid
flowchart TD
    I["input (B, 50, 300)"] --> C1["Conv1d 300→128, k=5<br/>BatchNorm + ReLU"]

    C1 --> F1["Conv1d k=3, d=1"]
    C1 --> F2["Conv1d k=3, d=2"]
    C1 --> F4["Conv1d k=3, d=4"]
    C1 --> F8["Conv1d k=3, d=8"]
    F1 --> CAT["concat → 512"]
    F2 --> CAT
    F4 --> CAT
    F8 --> CAT
    CAT --> PRJ["Conv1d 1×1 → 128<br/>BatchNorm + ReLU"]

    PRJ --> C2["Conv1d 128→128, k=3<br/>BatchNorm + ReLU"]
    C2 --> DO["Dropout"]
    DO --> L["BiLSTM 128 → 2×128"]
    L --> AT["additive temporal attention<br/>→ context (B, 256)"]
    AT --> H["Linear 256→256 + ReLU + Dropout"]
    H --> O["Linear 256→226<br/>logits"]

    subgraph FPM["Feature Pyramid Module (four dilation rates)"]
        F1
        F2
        F4
        F8
        CAT
        PRJ
    end

    style FPM fill:#fef3c7,stroke:#f59e0b
    style AT fill:#dbeafe,stroke:#3b82f6
    style O fill:#ede9fe,stroke:#7c3aed
```

The **attention pooling** replaces taking the last BiLSTM state, and it is the
one component a controlled ablation supports: removing it costs 2.79 points of
Top-1 accuracy over six seeds (p = 0.002). A sign rarely ends at the last
recorded frame, so a learned weighting over time steps is a better summary than
the final hidden state.

The **Feature Pyramid Module** does not survive the same test. Removing it
raises mean Top-1 by 0.94 points (p = 0.09) and saves 0.26 M parameters, and
replacing the pyramid with a capacity-matched single-scale block is no better
either. The multi-scale argument for it, that signs mix a finger flick with an
arm sweep and the parallel dilations see both, is plausible but unsupported at
this model size. It stays in the deployed configuration because the released
checkpoints were trained with it. See
[results.md](results.md#ablation-what-each-component-is-worth).

## Why an ensemble

Three of the four checkpoints score within half a point of each other on the
AUTSL test split and the fourth reaches 82.82%, so on paper one would do. In
the field they spread over seven points, and averaging them beats every
member:

```mermaid
xychart-beta
    title "Top-1 accuracy: benchmark vs field (%)"
    x-axis ["v3_aug", "optimized", "aug_v2", "run2", "ensemble"]
    y-axis "accuracy %" 70 --> 92
    bar [86.50, 86.45, 86.05, 82.82, 89.23]
    line [83.13, 79.89, 77.94, 76.16, 86.62]
```

Bars are the AUTSL test split, the line is user-validated field accuracy. Every
configuration loses ground outside the lab, the ensemble included. What the
ensemble does is beat every individual model on the field data, by 3.5 points
over the best of them (McNemar p = 8e-05). Their errors are only partly
correlated, which is the condition under which averaging helps, and the
agreement count doubles as a free confidence signal: when all four agree,
accuracy is 97.9%.

See [results.md](results.md) for the full numbers.

## Where the code lives

```mermaid
flowchart TD
    R["turkishsign/"]
    R --> ML["ml/ — training"]
    R --> SV["serve/ — API"]
    R --> WB["web/ — front-end"]
    R --> DP["deploy/ — compose · nginx · tunnel"]
    R --> DT["data/field-study/ — released CSVs"]
    R --> PR["docs/ — guides + figures"]

    ML --> MLS["src/tsl/ — model · features · dataset"]
    ML --> MLC["scripts/ — cache → train → evaluate"]
    ML --> MLR["results/ — curves, confusion, per-class"]

    SV --> SA["app/api/ — routers"]
    SV --> SM["app/ml/ — architecture · preprocess · registry"]
    SV --> SD["app/db/ — session · ORM"]
    SV --> SC["app/core/ — settings · labels"]
    SV --> ST["models/ — 4 deployed checkpoints"]
    SV --> SS["tests/ — 51 tests"]

    style ML fill:#fef3c7,stroke:#f59e0b
    style SV fill:#ede9fe,stroke:#7c3aed
    style WB fill:#eef2ff,stroke:#6366f1
    style DP fill:#dcfce7,stroke:#22c55e
    style PR fill:#f1f5f9,stroke:#94a3b8
```

| Path | Role |
|---|---|
| `serve/app/main.py` | App factory, lifespan, static mounts, router wiring |
| `serve/app/api/` | One router per concern: predict, feedback, predictions, stats, health |
| `serve/app/ml/` | Architecture, pre-processing, model registry |
| `serve/app/db/` | Async engine, session dependency, ORM models |
| `serve/app/core/` | Settings and the 226-label table |
| `ml/src/tsl/` | Training-side library: model, features, dataset |
| `ml/scripts/` | Pipeline entry points, one per stage |
| `web/index.html` + `web/js/` | Capture, MediaPipe, rendering, feedback |
| `web/stats.html` | Feedback dashboard over the `/api/stats/*` endpoints |

### The one deliberate duplication

The architecture and the pre-processing exist twice: once under `ml/src/tsl/`
for training, once under `serve/app/ml/` for serving. This keeps MediaPipe and
OpenCV, about 500 MB installed, out of the production image.

Duplication is a liability unless something enforces it, so
[`serve/tests/test_parity.py`](../serve/tests/test_parity.py) asserts that both
normalisation and resampling agree to 1e-6 on random inputs. If you change one
side, that test fails.

### Adding a model to the ensemble

There is no list to edit. Drop a directory holding one `*.pt` checkpoint into
`serve/models/` and restart:

```
serve/models/
├── autsl_v3_augmented/best_model_v3.pt    ← directory name = model name
├── autsl_t50_optimized/best_autsl_model.pt
└── my_new_model/best.pt                   ← picked up automatically
```

Each checkpoint carries its own `input_dim`, `num_classes`, `target_len` and
`include_mask`, so models trained with different settings can coexist; a model
with fewer than 226 outputs is zero-padded before averaging.

## Dual route prefixes

Every endpoint answers at two paths:

- `/api/...` — canonical. The front-end and nginx use it, and it is what the
  OpenAPI document describes.
- `/...` — the same handler, hidden from the schema. Lets you call the service
  directly with no proxy in front, and keeps pre-2.2 clients working.

This is why `web/index.html` can be served unchanged both by FastAPI
(`http://localhost:8080`) and by nginx behind the tunnel: there is no build
step rewriting URLs, which the previous `build-frontend.sh` existed to do.
