"""Package a headline config as a standalone, documented model artifact.

TRIPOD+AI item 22 ("full model specification for reuse"): a joblib dump of a
Pipeline alone is not reusable by someone who was not in this codebase --
they need the exact feature list, the units/derivation of each feature, what
counts as valid input, the performance this model actually achieved and
under what caveats, and how to call it. This module refits the chosen
config/model on ALL of a cohort's patients (the model intended for reuse,
not one of the repeated-CV folds) and writes one self-contained directory:

    model.joblib       {"model": fitted sklearn Pipeline, "features": [...]}
    model_card.json    machine-readable metadata (see build_card below)
    MODEL_CARD.md       human-readable version of the same

Usage:
    python -m scd_oct.package_model --features results/features.csv \
        --config "eye_fovea_plus_ST/location_thickness" --cohort cohort1 \
        --out-dir results/package/cohort1 \
        --auc 0.822 --auc-ci 0.721 0.891 --brier 0.167 --threshold 0.671 \
        --n-patients 52 --n-abnormal 33
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import joblib

from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from .evaluate import configurations, load, select_and_fit
from .train import FEATURE_SETS, model_grid

FEATURE_NOTES = {
    "segment_id": "1=OD fovea, 2=OD superotemporal, 3=OS fovea, 4=OS superotemporal (Hoyek et al. Table 2 convention)",
    "thick_mean": "mean retinal thickness across the ROI, micrometres",
    "thick_median": "median retinal thickness across the ROI, micrometres",
    "thick_p10": "10th percentile retinal thickness (thinnest decile), micrometres",
    "thick_std": "standard deviation of retinal thickness within the ROI",
    "thick_temporal_half": "mean thickness, temporal half of the ROI",
    "thick_nasal_half": "mean thickness, nasal half of the ROI",
    "temporal_nasal_ratio": "thick_temporal_half / thick_nasal_half",
    "roi_thick": "thickness at the specific anatomical point (fovea or ST point)",
}


def build_card(cohort: str, config: str, model_name: str, features: list[str],
                n_patients: int, n_abnormal: int, auc: float | None, auc_ci,
                brier: float | None, threshold: float | None, caveats: list[str]) -> dict:
    return {
        "name": f"scd_oct_thinning_{cohort}_{config.replace('/', '__')}",
        "version": date.today().isoformat(),
        "task": "Binary classification: normal vs maculopathy-related retinal thinning on a single OCT scan, "
                "following Hoyek et al., RETINA 2026;46:179-186",
        "cohort_trained_on": cohort,
        "config": config,
        "model_type": model_name,
        "n_training_patients": n_patients,
        "n_training_patients_abnormal": n_abnormal,
        "input_features": [{"name": f, "note": FEATURE_NOTES.get(f, "see src/scd_oct/features.py or cropped_bscan.py")}
                            for f in features],
        "input_contract": "All features are physical-unit (um) thickness statistics computed by this "
                           "project's own extraction pipeline (features.py for full ETDRS reports, "
                           "cropped_bscan.py for cropped B-scan exports). Do not feed in raw pixel values "
                           "or features computed by a different pipeline -- scale and definition must match.",
        "performance": {
            "AUC": auc, "AUC_95CI": list(auc_ci) if auc_ci else None, "Brier_score": brier,
            "youden_threshold": threshold,
            "threshold_caveat": "This threshold is NOT a locked clinical cutoff. It was chosen on the same "
                                 "pooled out-of-fold predictions used to report performance, so it is "
                                 "optimistic; see scd_oct.calibration module docstring.",
        },
        "limitations": caveats,
        "how_to_use": "joblib.load('model.joblib') returns {'model': sklearn Pipeline, 'features': [...]}. "
                       "Build a 1-row DataFrame with exactly those columns in that order, call "
                       "model.predict_proba(X)[:, 1] for the probability of abnormal/thinning.",
    }


DEFAULT_CAVEATS = [
    "Trained on a convenience sample, not a sample-size-powered study (TRIPOD+AI item 10 not done).",
    "Ground truth is per-eye-visit Normal/Abnormal grading, not per-location grading (not available for this data).",
    "Cross-cohort validation (train one cohort, test the other) gave AUC 0.76-0.77 in both directions; a "
    "formal heterogeneity test found the two cohorts statistically indistinguishable (I^2=0%), but each "
    "cohort individually is still a small, single-hospital sample.",
    "Not validated for deployment as a clinical decision tool; intended for research use.",
]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--config", required=True, help='e.g. "eye_fovea_plus_ST/location_thickness"')
    p.add_argument("--cohort", required=True, help="label used in the artifact name, e.g. cohort1")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--model", choices=["logistic", "knn", "random_forest"], default=None,
                   help="force this model type (must match the headline metrics being recorded); "
                        "default lets select_and_fit auto-pick by CV AUC, which can differ run to run")
    p.add_argument("--auc", type=float, default=None, help="headline AUC to record in the model card (from calibration/fairness runs)")
    p.add_argument("--auc-ci", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"))
    p.add_argument("--brier", type=float, default=None)
    p.add_argument("--threshold", type=float, default=None)
    args = p.parse_args(argv)

    df = load(args.features)
    match = None
    for label, t, feats in configurations(df):
        if label == args.config:
            match = (t, feats)
            break
    if match is None:
        print(f"config {args.config!r} not found for this features file", file=sys.stderr)
        return 1
    t, feats = match

    X, y, g = t[feats].to_numpy(float), t.y.to_numpy(int), t.subject_id.to_numpy()
    if args.model is None:
        fit = select_and_fit(X, y, g, args.seed, args.n_splits)
        if fit is None:
            print("could not fit a model (not enough class/group diversity)", file=sys.stderr)
            return 1
        model_name, _cv_auc, est, _params = fit
    else:
        model_name = args.model
        pipe, grid = model_grid(model_name, False, args.seed)
        import numpy as np
        k = int(min(args.n_splits, np.bincount(y).min(), len(set(g))))
        gs = GridSearchCV(pipe, grid, cv=StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=args.seed),
                           scoring="roc_auc", n_jobs=1)
        gs.fit(X, y, groups=g)
        est = gs.best_estimator_

    n_patients = int(len(set(g)))
    n_abnormal = int(t.groupby("subject_id")["y"].max().sum())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": est, "features": feats, "config": args.config},
                args.out_dir / "model.joblib")

    card = build_card(args.cohort, args.config, model_name, feats, n_patients, n_abnormal,
                       args.auc, args.auc_ci, args.brier, args.threshold, DEFAULT_CAVEATS)
    (args.out_dir / "model_card.json").write_text(json.dumps(card, indent=2) + "\n")

    md = [f"# Model card: {card['name']}", "", card["task"], "",
          f"- Cohort trained on: {card['cohort_trained_on']} (refit on ALL {n_patients} patients, {n_abnormal} abnormal)",
          f"- Config: `{card['config']}`  Model: {card['model_type']}", ""]
    if args.auc is not None:
        md.append(f"- AUC: {args.auc:.3f}" + (f" (95% CI {args.auc_ci[0]:.3f}-{args.auc_ci[1]:.3f})" if args.auc_ci else ""))
    if args.brier is not None:
        md.append(f"- Brier score: {args.brier:.3f}")
    if args.threshold is not None:
        md.append(f"- Youden threshold: {args.threshold:.3f} (not a locked clinical cutoff -- see caveat below)")
    md += ["", "## Input features", ""]
    for f in card["input_features"]:
        md.append(f"- `{f['name']}`: {f['note']}")
    md += ["", "## Input contract", "", card["input_contract"], "",
           "## How to use", "", card["how_to_use"], "",
           "## Limitations", ""]
    for c in DEFAULT_CAVEATS:
        md.append(f"- {c}")
    (args.out_dir / "MODEL_CARD.md").write_text("\n".join(md) + "\n")

    print(f"Wrote {args.out_dir}/model.joblib, model_card.json, MODEL_CARD.md "
          f"({model_name}, {len(feats)} features, refit on {n_patients} patients)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
