<div align="center">
  <img src="../web/assets/logo128.png" width="80" alt="TurkishSign">
  <h1>Results</h1>
</div>

Two evaluations, and the gap between them is the interesting part:

1. **AUTSL signer-independent test split.** 3,742 studio videos, signers the
   model never saw during training.
2. **The field.** 1,233 predictions made through
   turkishsign.com by nine participants over nine
   days between 17 March and 2 May 2026, each rated by the user who made it.

Everything below is reproducible from [`data/field-study/`](../data/field-study)
and [`ml/results/`](../ml/results). The scripts that produce it are
`ml/scripts/revision/field_analysis.py` and
`ml/scripts/revision/autsl_analysis.py`.

---

## 1. AUTSL benchmark

| Model | Top-1 | 95% CI | Top-5 | classes &lt;60% | classes &lt;80% |
|---|---:|---:|---:|---:|---:|
| Run2 | 82.82% | 81.6–84.0 | 97.62% | 26 | 84 |
| Optimized | 86.45% | 85.3–87.5 | 97.33% | 16 | 58 |
| V2 Augmented | 86.05% | 84.9–87.1 | 97.54% | 17 | 54 |
| **V3 Augmented (deployed)** | **86.50%** | 85.4–87.6 | **98.10%** | **15** | 56 |
| V4 Class-Adaptive | 85.57% | 84.4–86.7 | 97.57% | 20 | 62 |
| Four-model ensemble | 89.23% | — | 98.72% | — | — |

The intervals overlap for Optimized, V2 and V3, so those three are not
separable on this split. Top-5 is the number that matters for an interface that
offers candidates instead of asserting one answer: the true sign is among the
five highest-scoring classes 98.10% of the time.

All four deployed checkpoints share the CNN-FPM-BiLSTM-Attention architecture
and differ in training configuration only. An earlier BiLSTM baseline run is
not listed: its checkpoint does not match the architecture it was recorded
under and its training log is lost, so the number cannot be attributed to a
known configuration.

### Ablation: what each component is worth

One component removed at a time from the V3 configuration, with data,
augmentation, loss, optimiser and epoch budget held identical, six seeds each.
`p` is a Welch t-test against the full model.

| Configuration | Params | Top-1 | Δ | p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| Full model (V3) | 960,098 | 85.15 ± 1.04% | — | — | — |
| w/o attention | 894,050 | 82.37 ± 1.20% | −2.79 | **0.002** | −2.49 |
| FPM → capacity-matched single scale | 960,098 | 84.42 ± 1.17% | −0.73 | 0.28 | −0.66 |
| w/o class-adaptive augmentation | 960,098 | 85.36 ± 0.62% | +0.21 | 0.68 | +0.25 |
| w/o detection mask | 912,098 | 85.45 ± 0.51% | +0.30 | 0.55 | +0.37 |
| w/o weighted loss | 960,098 | 86.08 ± 0.59% | +0.92 | 0.10 | +1.09 |
| w/o FPM | 696,034 | 86.09 ± 0.60% | +0.94 | 0.09 | +1.11 |
| V4 class-adaptive policy | 960,098 | 85.20 ± 0.98% | +0.04 | 0.947 | +0.04 |

**Attention is the only component the ablation supports.** Removing it costs
2.79 points and is the one result significant at six seeds. It also costs
convergence speed: 15.8 epochs on average to reach 70% validation accuracy,
against 11.2 for the full model.

**The FPM does not.** Removing it entirely improves the point estimate by 0.94
points while saving 0.26 M parameters, and a capacity-matched single-scale
block is no better than the pyramid. Whatever the four dilation rates are
doing, it is not worth measuring at this model size. The FPM is kept in the
deployed configuration because the released checkpoints were trained with it.

**The detection mask has no measurable effect on this benchmark.** AUTSL is
recorded under controlled conditions and few of its landmarks are missing, so
this does not test the mask in the regime it was added for; it just means the
benchmark cannot show a benefit.

Two cautions about single runs:

- The deployed V3 checkpoint scores 86.50%, above all six seeds of the same
  configuration (mean 85.15, best seed 85.92). It is one run, and its
  weak-class list was derived from test accuracy, so it should not be compared
  against these means.
- The 3.7 point gap between Run2 and V3 is a training-configuration effect, not
  an FPM effect. The two share an architecture; Run2 was trained without
  augmentation and with different regularisation.

Full table with Top-5, validation accuracy and per-seed detail:
[`ml/results/revision/SUMMARY.md`](../ml/results/revision/SUMMARY.md).

### Recomputing these numbers

The per-sample predictions on the AUTSL test split are published, so every
figure in the table above can be recomputed without re-running inference:

| File | Shape | What it is |
|---|---|---|
| `ml/results/revision/_labels_test.npy` | (3742,) | Ground-truth class id per test video |
| `ml/results/revision/_prob_test_<model>.npy` | (3742, 226) | Softmax output per video, for `run2`, `optimized`, `augmented_v2`, `v3_augmented`, `v4_class_adaptive` and `run1_baseline` |
| `ml/results/revision/_released_v3_test_{pred,y}.npy` | (3742,) | Predictions of the released V3 checkpoint |

Row order is the same in every file, so the four-model ensemble is the mean of
the four `_prob_test_*.npy` matrices and the McNemar tests compare two
`argmax(1)` vectors against the labels:

```python
import numpy as np
y = np.load("ml/results/revision/_labels_test.npy")
p = np.load("ml/results/revision/_prob_test_v3_augmented.npy")
print((p.argmax(1) == y).mean() * 100)      # 86.50
```

The validation matrices and the per-seed ablation matrices are not tracked;
`ml/scripts/revision/` regenerates them from the checkpoints.

### The class-adaptive policy, measured on its own targets

V3 augments 18 chronically weak classes at p = 0.80 against 0.20 elsewhere and
weights their loss by 2.5. Overall Top-1 barely moves when that is switched
off, which is unsurprising: those 18 classes are 294 of the 3,742 test videos,
7.9% of the split. Scoring the two groups separately is the test that matters.

| Configuration | The 18 targeted classes | The other 208 |
|---|---:|---:|
| V3 policy (augmentation + weighted loss) | 59.92 ± 2.10% | 87.31 ± 1.01% |
| without the targeted augmentation | **65.08 ± 2.35%** | 87.09 ± 0.54% |
| without the weighted loss | 61.28 ± 1.56% | 88.19 ± 0.65% |
| without the policy entirely | 59.86 ± 2.05% | 87.56 ± 1.10% |

Augmenting the targeted classes four times as often as the rest makes them
**5.16 points worse** (Welch p = 0.003, Cohen's d = 2.31), and leaves the other
208 classes unchanged (−0.21, p = 0.66). The policy damages exactly the classes
it was built to protect.

The likely mechanism: the augmentation and the loss weight apply the same
correction twice, and the result overshoots. Removing the augmentation half
alone recovers the 5 points; removing both halves does not, because the
weighted loss then goes too.

---

## 2. In the field

Nine participants, none with sign-language training. They could watch a
reference video for each sign, then signed to their own webcam and marked each
prediction right or wrong.

| Model | AUTSL | Field | Δ |
|---|---:|---:|---:|
| autsl_v3_augmented | 86.50% | 83.13% | −3.37 |
| autsl_t50_optimized | 86.45% | 79.89% | −6.56 |
| autsl_augmented_v2 | 86.05% | 77.94% | −8.11 |
| autsl_t50_full_run2 | 82.82% | 76.16% | −6.66 |
| **Four-model ensemble** | 89.23% | **86.62%** | −2.61 |

Two things follow.

**The benchmark overestimates field performance by 3 to 8 points.** Webcam
lighting, off-axis camera placement, varied distances and untrained signers all
differ from studio capture. Any accuracy number from a curated split is an
upper bound.

**Ensembling pays most under distribution shift.** Three of the four models are
within half a point on AUTSL, where averaging would buy little. In the field
they spread over seven points and their errors decorrelate, which is when
averaging helps: the ensemble beats its best member by 3.5 points there
(McNemar on 1,233 paired predictions, 78 against 35 discordant, p = 8e-05)
while adding only 2.7 points on the benchmark.

A definition worth stating, because the original submission got it wrong. The
application asked users to judge each of the four models separately and then
derived an ensemble verdict as a majority vote over those four, ties counted as
correct. That stored flag reads 88.56%, but it answers "were most models
right", not "was the ensemble's prediction right". Every ensemble number here
compares the ensemble's own top-1 against the sign the participant indicated,
which gives 86.62%.

### Confidence is monotonic but under-confident

| Ensemble confidence | Predictions | Correct | Accuracy |
|---|---:|---:|---:|
| 0.8 – 1.0 | 491 | 484 | **98.57%** |
| 0.6 – 0.8 | 303 | 286 | 94.39% |
| 0.4 – 0.6 | 244 | 192 | 78.69% |
| 0.2 – 0.4 | 178 | 103 | 57.87% |
| 0.0 – 0.2 | 17 | 3 | 17.65% |

Accuracy rises with confidence in every bin, which is what lets the interface
say "fairly sure" and be believed: above 0.8 show one answer, below 0.4 show
the top-5 and ask.

The ensemble is not well calibrated in the strict sense, though. Mean
confidence is 0.677 against 86.62% accuracy, so it is under-confident by 18.9
points, with ECE 0.189 and a Brier score of 0.132 on the top label. Softmax
averaging over four models pulls probability mass away from the top label, and
the ordering survives that while the absolute values do not. Treat the
confidence as a ranking signal, not as a probability.

### Model agreement is a second, free signal

| Models agreeing on top-1 | Share | Accuracy |
|---|---:|---:|
| 4 of 4 | 58.2% | **97.91%** |
| 3 of 4 | 22.6% | 83.51% |
| 2 of 4 | 16.6% | 60.98% |
| 1 of 4 | 2.5% | 22.58% |

Unanimity covers 58% of predictions and is right 97.9% of the time. Total
disagreement is rare and mostly wrong, which makes a usable "I don't know"
test.

### Frame quality

`miss_percent` is the share of the 75 expected landmarks MediaPipe failed to
localise on a frame, a proxy for lighting, framing and occlusion.

| Landmark miss rate | Predictions | Accuracy |
|---|---:|---:|
| 0 – 5% | 461 | 88.72% |
| 5 – 10% | 422 | 85.07% |
| 10 – 20% | 298 | 86.91% |
| 20 – 30% | 29 | 75.86% |
| 30%+ | 23 | 82.61% |

The trend is downward but not monotonic, and the two sparsest bins hold 29 and
23 predictions between them, so there is not enough data here to claim graceful
degradation. The ablation does not support crediting the detection mask for
robustness either: dropping the mask changes AUTSL accuracy by +0.30 points
(p = 0.55). Whether the mask helps when landmarks are genuinely sparse is
untested.

---

## 3. Error analysis

### Easiest and hardest signs in the field

Signs with at least five validated samples, 106 of the 226. Ties broken by
sample count.

| Recognised perfectly | n | | Hardest | n | Accuracy |
|---|---:|---|---|---:|---:|
| yatak (bed) | 14 | | şeker (sugar) | 5 | 0.00% |
| şeytan (evil) | 12 | | atatürk | 12 | 25.00% |
| abla (sister) | 11 | | bardak (glass) | 6 | 33.33% |
| düşman (enemy) | 10 | | bal (honey) | 13 | 38.46% |
| yastık (pillow) | 10 | | dakika (minute) | 5 | 40.00% |
| bekar (single) | 9 | | hep (always) | 5 | 40.00% |
| yarın (tomorrow) | 9 | | göl (lake) | 15 | 53.33% |
| söz (promise) | 9 | | yapmak (do) | 13 | 53.85% |
| çatal (fork) | 8 | | ağaç (tree) | 12 | 58.33% |
| devirmek (topple) | 8 | | tamam (okay) | 10 | 60.00% |

Field accuracy is the joint outcome of what the model can recognise and how
faithfully an untrained user reproduces the sign, so this list is not a
property of the model alone.

### Confusion pairs

Occurrences of a (true sign → predicted sign) pair among the 1,233 validated
predictions. Thirty distinct pairs occur at least twice; only one reaches five.

| True sign | Predicted as | Times |
|---|---|---:|
| göl (lake) | eczane (pharmacy) | 7 |
| atatürk | müdür (manager) | 4 |
| bal (honey) | kimlik (identity) | 4 |
| bardak (glass) | nasıl (how) | 4 |
| haklı (right) | yarın (tomorrow) | 4 |
| yapmak (do) | doktor (doctor) | 4 |
| afiyet olsun | süt (milk) | 3 |
| ağaç (tree) | kahvaltı (breakfast) | 3 |
| bal (honey) | eldiven (glove) | 3 |
| hep (always) | itmek (push) | 3 |
| terazi (scales) | alışveriş (shopping) | 3 |
| terazi (scales) | ocak (oven) | 3 |

These are occurrences, not sessions: the database stores no session identifier,
only a per-request row and a coarse per-browser `client_id`.

Two structures stand out, and one commonly assumed structure is absent.

- **Sources.** Some signs produce several different errors rather than being
  the target of one. *bal* is read as *kimlik* four times and as *eldiven*
  three; *terazi* goes to *alışveriş* and to *ocak* three times each.
- **Attractors.** Some signs absorb errors from several sources: *dakika* is
  the prediction for both *doktor* and *yapmak*, twice each.
- **No bidirectional pairs.** Not one pair in the field data runs in both
  directions, so the mutual-confusion reading given in the original submission
  does not hold.

Seven of the thirty field pairs appear among V3's errors on the AUTSL test
split, and only two of the six pairs with four or more field occurrences do
(lake to pharmacy, twice; haklı to yarın, once). The
field confusions are therefore mostly specific to the deployed setting rather
than a boundary ambiguity the benchmark also shows, which fits non-signing
participants producing the signs differently from AUTSL signers. Targeted data
collection on these pairs would have to come from the field, not from more
AUTSL video.

---

## 4. Latency

| What | Mean | 95th percentile |
|---|---:|---:|
| One model, forward pass, 1 core | 4.0 ms | 5.1 ms |
| Four-model ensemble, 1 core | 17.7 ms | 21.9 ms |
| Four-model ensemble, 6 threads | 21.7 ms | 26.4 ms |
| Four-model ensemble, CUDA | 10.7 ms | 13.8 ms |
| MediaPipe.js extraction, per frame | 32.5 ms | 36.3 ms |

CPU figures are one core of an Intel Core i5-11400H, 200 timed forward passes
after 20 warm-up passes through the registry the service uses. Intra-op
parallelism buys nothing at batch size one. Model inference is negligible
beside the two-second duration of a sign; the browser-side extraction is the
real per-frame cost, and it fits inside the 40 ms budget of a 25 fps capture
loop. Building the Holistic graph costs about 10 s once per page load.

The MediaPipe.js row is 293 frames of AUTSL video after five warm-up frames,
in Chrome 151 on an RTX 3050 Ti laptop; the per-frame timings are released in
`ml/results/revision/mediapipe_js_latency.json`. Measure it on real frames:
Holistic finds no body in a synthetic image and exits early, which makes the
cost look several times lower than it is.

Reproduce with `ml/scripts/revision/latency.py` and
`ml/scripts/revision/mediapipe_parity.py`.

---

## 5. Reproducing these numbers

```bash
# Benchmark, from the AUTSL test split
python ml/scripts/evaluate.py --model_path serve/models/autsl_v3_augmented/best_model_v3.pt
python ml/scripts/evaluate_ensemble.py

# Intervals, calibration, paired tests, leakage check
python ml/scripts/revision/autsl_analysis.py

# Every field table on this page, from the released CSVs
python ml/scripts/revision/field_analysis.py

# The ablation
python ml/scripts/revision/run_all.py --seeds 1 2 3 4 5 6
python ml/scripts/revision/weak_class_effect.py

# Field CSVs, from a running instance
make export-data
```

Pre-computed artefacts already in the repository:

| Path | Contents |
|---|---|
| `ml/results/autsl_v3_augmented/` | Training history, confusion matrix, per-class accuracy, `scores.txt` |
| `ml/results/autsl_v4/` | Class-adaptive run, for the V3-vs-V4 comparison |
| `ml/results/revision/` | Ablation runs, `SUMMARY.md`, analysis JSON, latency |
| `ml/results/revision/test_predictions.npz` | Per-sample test predictions and top-5 for all six models and the ensemble |
| `ml/results/revision/mediapipe_js_latency.json` | Per-frame browser extraction timings behind the table above |
| `data/field-study/summary_*.csv` | Every field table on this page |

---

## 6. What these numbers do not show

- **Nine people, 1,233 predictions.** Enough to identify systematic
  confusions, not enough for claims about individual classes. All 226 signs
  reach two validated samples but only 106 reach five, and a per-sign rate
  built on five samples moves 20 points per error.
- **One client dominates.** The in-window requests come from six distinct
  browser clients; one accounts for 1,097 of the 1,233 rated predictions.
  Between-participant variation is largely confounded with between-device
  variation.
- **Feedback was optional.** 62.3% of requests were rated. Rated requests had
  markedly higher mean ensemble confidence than skipped ones (0.68 against
  0.41) and fewer missing landmarks (7.8% against 11.2%), so the field accuracy
  above is likely optimistic with respect to all traffic.
- **No Deaf signers.** No participant had sign-language training. Fluent
  signing is faster, smaller in amplitude and more variable, and is likely
  harder rather than easier. Read this section as a robustness and usability
  test of the deployed pipeline, not as an accuracy estimate for the target
  population.
- **Self-reported correctness.** Participants judged their own signing against
  a reference video, which is not expert annotation.
- **Isolated signs in a quiet setting.** Continuous signing and cluttered
  environments are untested.
