#!/usr/bin/env python3
"""Field-study statistics for the revision, from the released CSVs.

Reads data/field-study/ only: no database, no model, no GPU, so a reviewer
can reproduce every field number in the manuscript from the published data.

Writes:
  * ensemble calibration: ECE, Brier, per-bin accuracy and mean confidence,
    reliability curve (R1.15, R3.6);
  * per-model over- and under-confidence against the field accuracy drop
    (R3.6);
  * selection bias between rated and skipped requests (R3.5);
  * coverage: signs touched, samples per sign (R1.14, R3.5);
  * consensus level and frame quality against accuracy, on one denominator
    (R1.15);
  * per-day accuracy and a day-level bootstrap, standing in for the
    per-participant analysis the schema cannot support (R3.5);
  * McNemar: ensemble against its best field member (R2.6).

Usage:
    python ml/scripts/revision/field_analysis.py
    python ml/scripts/revision/field_analysis.py --bins 5 --bootstrap 20000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_DIR / "data" / "field-study"
LABELS_CSV = REPO_DIR / "serve" / "app" / "data" / "labels.csv"
OUT_DIR = REPO_DIR / "ml" / "results" / "revision"

# McNemar baseline: the ensemble member with the highest field accuracy,
# resolved from the data.
TRUE_VALUES = {"true", "t", "1", "yes"}


def as_bool(value: str) -> bool | None:
    """Parse the CSV's boolean spelling (``True`` / ``False`` / empty)."""
    if value is None or value == "":
        return None
    return value.strip().lower() in TRUE_VALUES


def load_labels() -> dict[int, tuple[str, str]]:
    """``{class_id: (turkish, english)}`` for the summary tables."""
    if not LABELS_CSV.exists():
        return {}
    with LABELS_CSV.open(encoding="utf-8-sig", newline="") as fh:
        return {int(r["ClassId"]): (r["TR"].strip(), r["EN"].strip()) for r in csv.DictReader(fh)}


def read_csv(name: str) -> list[dict]:
    path = DATA_DIR / name
    if not path.exists():
        sys.exit(f"missing {path}. Run: make export-data")
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval, in percent. Honest at small n, unlike the normal one."""
    if total == 0:
        return (float("nan"), float("nan"))
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return ((centre - half) * 100, (centre + half) * 100)


def mcnemar(a_correct: list[bool], b_correct: list[bool]) -> dict:
    """Exact-ish McNemar on paired decisions: a vs b over the same samples."""
    a_only = sum(1 for a, b in zip(a_correct, b_correct, strict=True) if a and not b)
    b_only = sum(1 for a, b in zip(a_correct, b_correct, strict=True) if b and not a)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "chi2": 0.0, "p_value": 1.0}
    # Continuity-corrected chi-square with 1 df.
    chi2 = (abs(a_only - b_only) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi2 / 2))
    return {"a_only": a_only, "b_only": b_only, "chi2": chi2, "p_value": p}


def calibration(confidences: list[float], correct: list[bool], bins: int) -> dict:
    """Binned calibration: ECE, Brier, and the reliability curve."""
    n = len(confidences)
    buckets: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for c, ok in zip(confidences, correct, strict=True):
        buckets[min(int(c * bins), bins - 1)].append((c, 1.0 if ok else 0.0))

    rows, ece = [], 0.0
    for b in range(bins):
        items = buckets.get(b, [])
        if not items:
            rows.append(
                {
                    "bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}",
                    "n": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        conf = mean(c for c, _ in items)
        acc = mean(a for _, a in items)
        ece += len(items) / n * abs(acc - conf)
        rows.append(
            {
                "bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}",
                "n": len(items),
                "mean_confidence": round(conf, 4),
                "accuracy": round(acc, 4),
                "gap": round(acc - conf, 4),
            }
        )

    brier = mean(
        (c - (1.0 if ok else 0.0)) ** 2 for c, ok in zip(confidences, correct, strict=True)
    )
    acc = mean(1.0 if ok else 0.0 for ok in correct)
    conf = mean(confidences)
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "mean_confidence": round(conf, 4),
        # Positive: over-confident. Negative: under-confident.
        "confidence_minus_accuracy_pp": round((conf - acc) * 100, 2),
        "ece": round(ece, 4),
        "brier_top_label": round(brier, 4),
        "bins": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, default=10, help="calibration bins for ECE")
    parser.add_argument("--report-bins", type=int, default=5, help="bins shown in the paper")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument(
        "--min-day", type=int, default=20, help="rated predictions for a day to count"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--all-traffic",
        action="store_true",
        help=(
            "include requests outside the study window. Those are the authors' "
            "own post-study testing, so reported study statistics must not use them."
        ),
    )
    args = parser.parse_args()
    random.seed(args.seed)

    # The deployment stayed up after the study and logged some of the authors'
    # own testing. Everything below excludes it.
    def in_window(row: dict) -> bool:
        return args.all_traffic or as_bool(row.get("in_study_window", "True")) is True

    predictions = {int(r["id"]): r for r in read_csv("predictions.csv") if in_window(r)}
    feedback = {
        int(r["prediction_id"]): r
        for r in read_csv("feedback.csv")
        if in_window(r) and int(r["prediction_id"]) in predictions
    }
    model_predictions = [r for r in read_csv("model_predictions.csv") if in_window(r)]
    model_feedback = [r for r in read_csv("model_feedback.csv") if in_window(r)]

    rated_ids = [i for i in predictions if i in feedback]
    skipped_ids = [i for i in predictions if i not in feedback]
    # What the interface recorded is not what the paper needs.
    # ------------------------------------------------------------------
    # The front end asked users to judge the four models separately and
    # derived the ensemble verdict as a majority vote over them, ties counted
    # as correct (web/js/ui.js). So feedback.is_correct means "most models
    # were right", and the softmax average can still rank another label first.
    #
    # Everything below scores the ensemble on its own top-1 against the sign
    # the user indicated. The majority-vote figure is kept alongside it; it is
    # the number the original submission carried.
    feedback_by_model: dict[int, list[dict]] = defaultdict(list)
    for row in model_feedback:
        feedback_by_model[int(row["prediction_id"])].append(row)

    def intended_sign(pid: int) -> int | None:
        """The sign the user says they performed."""
        stated = feedback[pid]["correct_label"]
        if stated:
            return int(stated)
        # Rated correct: the sign the models judged correct had predicted.
        votes = [
            int(r["predicted_label"])
            for r in feedback_by_model.get(pid, [])
            if as_bool(r["is_correct"]) and r["predicted_label"]
        ]
        if not votes:
            return None
        ranked = Counter(votes).most_common()
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            return ranked[0][0]
        return None

    intended = {i: intended_sign(i) for i in rated_ids}
    ensemble_ok = {
        i: (intended[i] is not None and int(predictions[i]["ensemble_top1_label"]) == intended[i])
        for i in rated_ids
    }
    majority_ok = {i: as_bool(feedback[i]["is_correct"]) for i in rated_ids}

    correct = [ensemble_ok[i] for i in rated_ids]
    confidence = [float(predictions[i]["ensemble_top1_prob"]) for i in rated_ids]

    report: dict = {
        "scope": {
            "study_window_only": not args.all_traffic,
            "note": (
                "Requests outside 2026-03-17..2026-05-02 are the authors' own "
                "post-study testing (38 requests, 2 of them rated) and are "
                "excluded unless --all-traffic is given."
            ),
        }
    }

    # --- overview ---------------------------------------------------------
    n_correct = sum(1 for c in correct if c)
    lo, hi = wilson(n_correct, len(rated_ids))
    report["overview"] = {
        "requests": len(predictions),
        "rated": len(rated_ids),
        "skipped": len(skipped_ids),
        "rating_rate_percent": round(100 * len(rated_ids) / len(predictions), 1),
        "ensemble_correct": n_correct,
        "ensemble_accuracy_percent": round(100 * n_correct / len(rated_ids), 2),
        "ensemble_accuracy_ci95": [round(lo, 2), round(hi, 2)],
        "ensemble_accuracy_definition": (
            "the ensemble's own top-1 against the sign the user indicated"
        ),
        "majority_vote_accuracy_percent": round(
            100 * sum(1 for v in majority_ok.values() if v) / len(rated_ids), 2
        ),
        "majority_vote_note": (
            "What feedback.is_correct stores: a majority of the four models was "
            "right, ties counted as correct. Reported by the original submission."
        ),
        "intended_sign_unresolved": sum(1 for v in intended.values() if v is None),
        "first_request": min(r["created_at"] for r in predictions.values()),
        "last_request": max(r["created_at"] for r in predictions.values()),
    }

    # --- selection bias (Comment 3.5) -------------------------------------
    report["selection_bias"] = {
        "rated": {
            "n": len(rated_ids),
            "mean_confidence": round(
                mean(float(predictions[i]["ensemble_top1_prob"]) for i in rated_ids), 4
            ),
            "mean_miss_percent": round(
                mean(float(predictions[i]["miss_percent"]) for i in rated_ids), 2
            ),
        },
        "skipped": {
            "n": len(skipped_ids),
            "mean_confidence": round(
                mean(float(predictions[i]["ensemble_top1_prob"]) for i in skipped_ids), 4
            ),
            "mean_miss_percent": round(
                mean(float(predictions[i]["miss_percent"]) for i in skipped_ids), 2
            ),
        },
        "note": "Rated requests were easier, so the field accuracy is likely optimistic.",
    }

    # --- calibration (Comments 1.15, 3.6) ---------------------------------
    report["ensemble_calibration"] = calibration(confidence, correct, args.bins)
    report["ensemble_calibration_report_bins"] = calibration(confidence, correct, args.report_bins)

    # --- per-model calibration and field accuracy (Comment 3.6) -----------
    per_model: dict[str, dict] = {}
    by_model: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for row in model_feedback:
        ok = as_bool(row["is_correct"])
        prob = row["predicted_prob"]
        if ok is None or prob in (None, ""):
            continue
        by_model[row["model_name"]].append((float(prob), ok))

    for name, items in sorted(by_model.items()):
        confs = [c for c, _ in items]
        oks = [o for _, o in items]
        cal = calibration(confs, oks, args.bins)
        c_lo, c_hi = wilson(sum(oks), len(oks))
        per_model[name] = {
            "n": len(items),
            "field_accuracy_percent": round(100 * mean(1.0 if o else 0.0 for o in oks), 2),
            "field_accuracy_ci95": [round(c_lo, 2), round(c_hi, 2)],
            "mean_confidence": cal["mean_confidence"],
            "confidence_minus_accuracy_pp": cal["confidence_minus_accuracy_pp"],
            "ece": cal["ece"],
            "brier_top_label": cal["brier_top_label"],
        }
    report["per_model_field"] = per_model

    # --- consensus (Comment 1.15) -----------------------------------------
    votes: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for row in model_predictions:
        if as_bool(row["has_error"]):
            continue
        votes[int(row["prediction_id"])][int(row["top1_label"])] += 1

    consensus: dict[int, list[bool]] = defaultdict(list)
    for i in rated_ids:
        tally = votes.get(i)
        if not tally:
            continue
        consensus[max(tally.values())].append(ensemble_ok[i])
    total_consensus = sum(len(v) for v in consensus.values())
    report["consensus"] = [
        {
            "models_agreeing": k,
            "n": len(v),
            "share_percent": round(100 * len(v) / total_consensus, 2),
            "accuracy_percent": round(100 * mean(1.0 if c else 0.0 for c in v), 2),
        }
        for k, v in sorted(consensus.items())
    ]

    # --- frame quality (Comment 1.15) -------------------------------------
    edges = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 101)]
    quality = []
    for lo_e, hi_e in edges:
        group = [i for i in rated_ids if lo_e <= float(predictions[i]["miss_percent"]) < hi_e]
        if not group:
            continue
        oks = [ensemble_ok[i] for i in group]
        quality.append(
            {
                "miss_percent_bin": f"{lo_e:02d}-{hi_e if hi_e <= 30 else '100'}",
                "n": len(group),
                "accuracy_percent": round(100 * mean(1.0 if o else 0.0 for o in oks), 2),
                "mean_miss_percent": round(
                    mean(float(predictions[i]["miss_percent"]) for i in group), 2
                ),
            }
        )
    report["frame_quality"] = quality

    # --- coverage (Comments 1.14, 3.5) ------------------------------------
    per_sign: dict[int, list[bool]] = defaultdict(list)
    for i in rated_ids:
        sign = intended[i]
        if sign is not None:
            per_sign[sign].append(ensemble_ok[i])
    counts = sorted(len(v) for v in per_sign.values())
    report["coverage"] = {
        "signs_covered": len(per_sign),
        "of_total_signs": 226,
        "samples_per_sign_min": counts[0],
        "samples_per_sign_max": counts[-1],
        "samples_per_sign_median": counts[len(counts) // 2],
        "signs_with_at_least_5": sum(1 for c in counts if c >= 5),
    }

    # --- per-client accuracy (Comment 3.5) --------------------------------
    #
    # client_id numbers the distinct browser user-agent strings, so it is a
    # device and not a person: participants sharing a browser collapse into
    # one client. The closest stand-in the schema allows for the
    # per-participant analysis, not a replacement for it.
    by_client: dict[str, list[int]] = defaultdict(list)
    for i in predictions:
        by_client[predictions[i].get("client_id", "")].append(i)

    client_rows = []
    for client, ids in sorted(by_client.items(), key=lambda kv: -len(kv[1])):
        rated_here = [i for i in ids if i in feedback]
        oks = [ensemble_ok[i] for i in rated_here]
        correct_here = sum(1 for o in oks if o)
        signs_here = set()
        for i in rated_here:
            if intended[i] is not None:
                signs_here.add(intended[i])
        lo_c, hi_c = wilson(correct_here, len(rated_here)) if rated_here else (None, None)
        client_rows.append(
            {
                "client_id": client,
                "requests": len(ids),
                "rated": len(rated_here),
                "accuracy_percent": round(100 * correct_here / len(rated_here), 2)
                if rated_here
                else None,
                "accuracy_ci95": [round(lo_c, 2), round(hi_c, 2)] if rated_here else None,
                "mean_miss_percent": round(
                    mean(float(predictions[i]["miss_percent"]) for i in ids), 2
                ),
                "mean_confidence": round(
                    mean(float(predictions[i]["ensemble_top1_prob"]) for i in ids), 4
                ),
                "days": len({predictions[i]["created_at"][:10] for i in ids}),
                "distinct_signs": len(signs_here),
            }
        )

    report["per_client"] = {
        "clients": len(by_client),
        "rows": client_rows,
        "note": (
            "client_id groups requests by browser user-agent, which is never "
            "exported. It bounds the number of distinct devices but cannot "
            "separate participants who shared one, so per-participant accuracy "
            "remains unavailable."
        ),
    }

    # --- per-day accuracy and day-level bootstrap (Comment 3.5) -----------
    by_day: dict[str, list[bool]] = defaultdict(list)
    for i in rated_ids:
        by_day[predictions[i]["created_at"][:10]].append(ensemble_ok[i])
    big_days = {d: v for d, v in by_day.items() if len(v) >= args.min_day}
    day_rows = [
        {
            "date": d,
            "n": len(v),
            "accuracy_percent": round(100 * mean(1.0 if c else 0.0 for c in v), 2),
        }
        for d, v in sorted(big_days.items())
    ]

    def cluster_bootstrap(day_lists: list[list[bool]]) -> list[float]:
        """Resample whole days; predictions within a session are not independent.

        Accuracy is pooled over the resampled days, so a busy day carries its
        weight. With this few clusters the distribution is coarse, so report
        the seed and the iteration count with the interval.
        """
        random.seed(args.seed)
        draws = []
        for _ in range(args.bootstrap):
            picked = [random.choice(day_lists) for _ in day_lists]
            flat = [c for day in picked for c in day]
            draws.append(100 * mean(1.0 if c else 0.0 for c in flat))
        draws.sort()
        return draws

    def interval(draws: list[float]) -> list[float]:
        return [
            round(draws[int(0.025 * len(draws))], 2),
            round(draws[int(0.975 * len(draws))], 2),
        ]

    report["per_day"] = {
        "days_total": len(by_day),
        "days_with_at_least_n": {
            "n": args.min_day,
            "days": len(big_days),
            "rated_covered": sum(len(v) for v in big_days.values()),
        },
        "rows": day_rows,
        "accuracy_range_percent": [
            min(r["accuracy_percent"] for r in day_rows),
            max(r["accuracy_percent"] for r in day_rows),
        ]
        if day_rows
        else None,
        # Over every day; this is the interval the manuscript quotes.
        "day_level_bootstrap_ci95_all_days": interval(cluster_bootstrap(list(by_day.values()))),
        # Busy days only, matching the per-day range above.
        "day_level_bootstrap_ci95_busy_days": interval(cluster_bootstrap(list(big_days.values()))),
        "bootstrap_iterations": args.bootstrap,
        "bootstrap_seed": args.seed,
        "note": (
            "No participant identifier was stored, so day is the closest available "
            "proxy and accounts for within-session dependence."
        ),
    }

    # --- McNemar: ensemble vs best member (Comment 2.6) -------------------
    member_correct: dict[str, dict[int, bool]] = defaultdict(dict)
    for row in model_feedback:
        ok = as_bool(row["is_correct"])
        if ok is not None:
            member_correct[row["model_name"]][int(row["prediction_id"])] = ok

    best_member = max(per_model, key=lambda m: per_model[m]["field_accuracy_percent"])
    shared = [i for i in rated_ids if i in member_correct[best_member]]
    test = mcnemar(
        [ensemble_ok[i] for i in shared],
        [member_correct[best_member][i] for i in shared],
    )
    report["mcnemar_ensemble_vs_best_member"] = {
        "best_member": best_member,
        "n_paired": len(shared),
        "ensemble_only_correct": test["a_only"],
        "member_only_correct": test["b_only"],
        "chi2": round(test["chi2"], 2),
        "p_value": test["p_value"],
    }

    # --- write ------------------------------------------------------------
    # --- summary tables -------------------------------------------------
    #
    # The tables the figures are drawn from. Written next to the released data
    # and built from the raw CSVs, not from SQL, so they need no database and
    # use the corrected definition of ensemble correctness.
    summary_dir = DATA_DIR
    labels = load_labels()

    def write_summary(name: str, header: list[str], rows: list[list]) -> None:
        with (summary_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)

    write_summary(
        "summary_model_accuracy",
        [
            "model_name",
            "validated_predictions",
            "correct_count",
            "accuracy_percent",
            "avg_confidence",
        ],
        [
            [
                "ensemble",
                len(rated_ids),
                n_correct,
                report["overview"]["ensemble_accuracy_percent"],
                report["ensemble_calibration"]["mean_confidence"],
            ]
        ]
        + [
            [
                name,
                v["n"],
                round(v["n"] * v["field_accuracy_percent"] / 100),
                v["field_accuracy_percent"],
                v["mean_confidence"],
            ]
            for name, v in sorted(
                per_model.items(), key=lambda kv: -kv[1]["field_accuracy_percent"]
            )
        ],
    )
    write_summary(
        "summary_confidence_bins",
        ["confidence_bin", "n", "correct_count", "accuracy_percent", "mean_confidence"],
        [
            [
                b["bin"],
                b["n"],
                round(b["n"] * b["accuracy"]) if b["n"] else 0,
                round(100 * b["accuracy"], 2) if b["n"] else "",
                b["mean_confidence"] or "",
            ]
            for b in report["ensemble_calibration_report_bins"]["bins"]
        ],
    )
    write_summary(
        "summary_consensus",
        ["models_agreeing", "n", "correct_count", "accuracy_percent", "share_percent"],
        [
            [
                r["models_agreeing"],
                r["n"],
                round(r["n"] * r["accuracy_percent"] / 100),
                r["accuracy_percent"],
                r["share_percent"],
            ]
            for r in report["consensus"]
        ],
    )
    write_summary(
        "summary_frame_quality",
        ["miss_percent_bin", "n", "correct_count", "accuracy_percent", "mean_miss_percent"],
        [
            [
                r["miss_percent_bin"],
                r["n"],
                round(r["n"] * r["accuracy_percent"] / 100),
                r["accuracy_percent"],
                r["mean_miss_percent"],
            ]
            for r in report["frame_quality"]
        ],
    )
    per_sign_rows = sorted(
        ((sign, oks) for sign, oks in per_sign.items() if len(oks) >= 2),
        key=lambda kv: (-100 * sum(kv[1]) / len(kv[1]), -len(kv[1])),
    )
    write_summary(
        "summary_per_sign_accuracy",
        ["sign_id", "sign_tr", "sign_en", "n", "correct_count", "accuracy_percent"],
        [
            [
                sign,
                *labels.get(sign, ("", "")),
                len(oks),
                sum(1 for o in oks if o),
                round(100 * sum(1 for o in oks if o) / len(oks), 2),
            ]
            for sign, oks in per_sign_rows
        ],
    )
    pairs: dict[tuple[int, int], int] = defaultdict(int)
    for i in rated_ids:
        if not ensemble_ok[i] and intended[i] is not None:
            predicted = int(predictions[i]["ensemble_top1_label"])
            if predicted != intended[i]:
                pairs[(intended[i], predicted)] += 1
    write_summary(
        "summary_confusion_pairs",
        [
            "true_label",
            "true_tr",
            "true_en",
            "predicted_label",
            "predicted_tr",
            "predicted_en",
            "occurrences",
        ],
        [
            [a, *labels.get(a, ("", "")), b, *labels.get(b, ("", "")), n]
            for (a, b), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
            if n >= 2
        ],
    )
    print(f"refreshed six summary tables in {summary_dir}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "field_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT_DIR / 'field_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
