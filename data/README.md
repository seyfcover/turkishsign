<div align="center">
  <img src="../web/assets/logo128.png" width="80" alt="TurkishSign">
  <h1>Data</h1>
</div>

Two very different things live here: a dataset **we release** (the field
study), and a dataset **we do not** (AUTSL).

```
data/
├── field-study/        ✅ in the repository — 10 CSVs from the deployment
├── SignList_ClassId_TR_EN.csv   the 226 labels (also at serve/app/data/labels.csv)
├── AUTSL/              ⛔ gitignored — download it yourself
├── holistic_cache_T50/ ⛔ gitignored — generated, tens of GB
└── grouped_videos*/    ⛔ gitignored — working copies
```

---

## 1 · Field study (released)

Everything the turkishsign.com deployment recorded before it was retired: nine
participants, none with prior sign-language training, who rated each prediction
they made.

### The study window

The study ran from **17 March to 2 May 2026**. The service stayed reachable
afterwards and logged a little of the authors' own testing: 38 requests, of
which 2 were rated, on 3 May and between 20 June and 1 July. Those rows are
kept here for completeness and marked `in_study_window = False`.

**Every summary table is restricted to the study window, and so is every number
reported in the paper.** Including the post-study traffic would change the
headline accuracy by 0.02 pp, but it would also mean describing requests that
no participant made as part of a nine-participant study.

| | Study window | All rows |
|---|---:|---:|
| Requests | 1,979 | 2,017 |
| Validated | 1,233 | 1,235 |
| Feedback rate | 62.3% | 61.2% |
| Model-level feedback | 4,932 (= 1,233 × 4) | 4,940 |
| Ensemble accuracy (majority vote) | 88.56% | 88.58% |
| Ensemble accuracy (own top-1) | 86.62% | — |

To reproduce the published analysis, filter on `in_study_window`; the helper
`ml/scripts/revision/field_analysis.py` does it by default.

### Raw tables

| File | Rows | Grain |
|---|---:|---|
| `predictions.csv` | 2,017 (1,979 in window) | One request |
| `model_predictions.csv` | 8,068 (7,916) | One model's output for one request |
| `feedback.csv` | 1,235 (1,233) | One user verdict on the ensemble |
| `model_feedback.csv` | 4,940 (4,932) | One user verdict on one model |

`predictions.csv`

| Column | Meaning |
|---|---|
| `id` | Primary key; `prediction_id` elsewhere |
| `created_at` | UTC timestamp |
| `ensemble_top1_label` / `_prob` | Winning class and its averaged probability |
| `ensemble_top5` | JSON array of `{label, prob}` |
| `num_frames` | Frames the client captured, before resampling |
| `miss_percent` | Share of the 75 landmarks MediaPipe could not localise |
| `num_models_used` | Models that contributed (4 unless one failed) |
| `client_id` | Pseudonymous device number, 1-6 in the study window |
| `in_study_window` | `False` marks post-study testing by the authors |

`feedback.csv`

| Column | Meaning |
|---|---|
| `prediction_id` | Foreign key |
| `is_correct` | User's verdict on the ensemble top-1 |
| `correct_label` / `_text` | The sign actually made, when the prediction was wrong |
| `confidence` | `very_sure` \| `sure` \| `unsure` |

Only 1,233 of the 1,979 in-window predictions were rated: participants skipped the ones they
were unsure about, so the validated subset is slightly cleaner than raw use.

### Summary tables

One per figure in the paper. Sign ids carry `*_tr` and `*_en` name columns, so
these read without a join.

| File | Contents |
|---|---|
| `summary_model_accuracy.csv` | Field accuracy of each model and of the ensemble |
| `summary_confidence_bins.csv` | Confidence calibration in five bins |
| `summary_consensus.csv` | How many of the four agreed, versus accuracy |
| `summary_frame_quality.csv` | Landmark miss rate versus accuracy |
| `summary_per_sign_accuracy.csv` | Per-sign accuracy (all 226 signs, 2 to 20 samples each) |
| `summary_confusion_pairs.csv` | Confusions occurring at least twice |

All summary tables cover the study window only.

### What `client_id` is, and is not

`client_id` numbers the distinct browser user-agent strings seen, in order of
first appearance. The user-agent itself is **not** exported: a hash of it would
be reversible, because user-agent strings carry very little entropy.

It bounds the number of distinct devices without identifying anyone. In the
study window all 1,979 requests come from **six** clients, four of which
account for 1,976 of them, consistent with a small, briefed group rather than
public traffic, which would present many more. It cannot separate participants
who used the same browser, which is why per-participant statistics are not
recoverable from this dataset.

### Timing

Collection was concentrated: after a pilot session on 17 March 2026, four days
between 23 and 28 April carry 1,196 of the 1,233 validated predictions.
Requests fall in 25 contiguous blocks with a median of 14 seconds between
consecutive requests. Because predictions made within a session are not
independent, interval estimates resample whole days rather than individual
predictions.

### Coverage

The validated set covers all 226 signs, with 2 to 20 samples each (median 4);
106 signs reach five or more.

### How the ensemble verdict is derived

`feedback.is_correct` is **not** a direct judgment of the ensemble. The
interface asked users to rate each of the four models separately and then
computed the ensemble verdict as a majority vote over those four, with ties
counted as correct (`web/js/ui.js`). That is "a majority of the models was
right", which is a different question from "the ensemble's prediction was
right", because the softmax average can rank a label first that no majority
picked.

Analyses should therefore reconstruct the sign the user performed and compare
it with `ensemble_top1_label`:

* if `correct_label` is set, that is the sign;
* otherwise it is the label predicted by the models the user marked correct.

`ml/scripts/revision/field_analysis.py` does this. On the study window it
gives **86.62%** (95% CI 84.60-88.41) for the ensemble, against **88.56%** for
the majority-vote figure the original submission reported.

Three predictions show the difference plainly. On ids 992, 994 and 996 two
models predicted *psikoloji* and were marked correct, two predicted *türkiye* and
were marked wrong; the tie made the stored verdict "correct", yet the
ensemble's own top-1 was the label the user had just rejected.

### Privacy

`client_ip`, `session_id` and `user_agent` exist in the service schema and are
**never exported**; only the derived `client_id` above is. No column identifies a participant, and no video, image or
audio was ever stored, only landmark coordinates, which are discarded after
inference.

### Reproducing

```bash
make export-data
DATABASE_URL=postgresql://user:pass@host:5432/autsl_db \
    python serve/scripts/export_field_study.py --out data/field-study
```

The script owns both the SQL and the privacy filter, so the published CSVs stay
in step with the database.

### Caveats

- Nine participants, none a native signer. Enough for systematic confusions,
  not for claims about individual rare classes.
- Self-reported correctness, judged against a reference video.
- Isolated signs, quiet settings, consumer webcams.

---

## 2 · AUTSL (not redistributed)

Training needs the AUTSL dataset, which has its own licence. Request it from
the authors:

> **AUTSL: A Large Scale Multi-Modal Turkish Sign Language Dataset and Baseline
> Methods** — Sincan & Keleş, *IEEE Access* 8 (2020), 181340–181355.
> <https://cvml.ankara.edu.tr/datasets/>

226 signs, 43 signers, Kinect v2, studio conditions:

| Split | Videos |
|---|---:|
| train | 28,142 |
| val | 4,418 |
| test | 3,742 |

Expected layout:

```
data/AUTSL/
├── train/      train_*_color.mp4
├── val/
├── test/
├── train.csv   video id, class id
├── val.csv
└── test.csv
```

Then build the landmark cache, which is what training actually reads:

```bash
python ml/scripts/build_holistic_cache.py
```

→ `data/holistic_cache_T50/{train,val,test}/`, normalised `(50, 75, 3)` arrays
plus presence masks. Generated and gitignored: rebuild it rather than copy it.

---

## 3 · Labels

`SignList_ClassId_TR_EN.csv` maps the 226 class ids to Turkish and English
names.

```csv
ClassId,TR,EN
0,abla,sister
1,acele,hurry
2,acikmak,hungry
```

The service reads its own copy at `serve/app/data/labels.csv` and exposes it at
`GET /api/labels`. Keep the two identical.

Turkish names are ASCII-folded as they come from the dataset (`acikmak`, not
`acıkmak`); the front-end renders the accented forms.
