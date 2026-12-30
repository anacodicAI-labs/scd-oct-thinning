"""Calibration curve, Brier score, and a decision threshold for the headline model.

Not a classic locked-threshold validation: there is no held-out cohort held
back from every analysis so far, so the threshold below is chosen (by
Youden's J) on the same pooled, patient-level-split test predictions used to
report the reliability curve and Brier score. That makes the reported
accuracy/sensitivity/specificity at the threshold optimistic -- a genuinely
pre-specified threshold needs a cohort not yet used for anything else.
What this DOES give honestly: whether the predicted probabilities track real
risk (calibration), which a bare AUC number does not tell you, using the
same locked, leak-audited protocol (B_patient_split) as the rest of this
project.

Usage:
    python -m scd_oct.calibration --features results/features.csv \
        --config eye_fovea_plus_ST/location_thickness --model logistic \
        --out-dir results/calibration/cohort1 --repeats 30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_curve

from .ab_test import fit_predict, split_indices
from .evaluate import configurations, load
from .train import bootstrap_auc_ci, metrics_row


def pooled_oof(df: pd.DataFrame, config: str, model: str, repeats: int) -> pd.DataFrame:
    """Pool (patient_id, y_true, prob) over repeated patient-level test folds."""
    tables = {label: (t, feats) for label, t, feats in configurations(df)}
    if config not in tables:
        raise SystemExit(f"config {config!r} not available; have: {sorted(tables)}")
    t, feats = tables[config]
    X, y, g = t[feats].to_numpy(float), t.y.to_numpy(int), t.subject_id.to_numpy()

    rows = []
    for seed in range(repeats):
        src, tr, te = split_indices("B_patient_split", y, g, seed)
        Xa, ya, ga = X[src], y[src], g[src]
        if len(np.unique(ya[tr])) < 2 or len(np.unique(ya[te])) < 2:
            continue
        prob = fit_predict("B_patient_split", model, Xa[tr], ya[tr], ga[tr], Xa[te], seed)
        rows.append(pd.DataFrame({"seed": seed, "subject_id": ga[te], "y": ya[te], "prob": prob}))
    return pd.concat(rows, ignore_index=True)


def reliability_curve(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if m.sum() == 0:
            continue
        rows.append({"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
                      "mean_predicted": float(prob[m].mean()), "observed_rate": float(y[m].mean())})
    return pd.DataFrame(rows)


def youden_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, prob)
    j = tpr - fpr
    return float(thr[np.argmax(j)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--config", required=True, help='e.g. "eye_fovea_plus_ST/location_thickness"')
    ap.add_argument("--model", required=True, choices=["logistic", "knn", "random_forest"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    df = load(args.features)
    pooled = pooled_oof(df, args.config, args.model, args.repeats)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(args.out_dir / "pooled_oof.csv", index=False)

    y, prob, g = pooled.y.to_numpy(), pooled.prob.to_numpy(), pooled.subject_id.to_numpy()
    brier = brier_score_loss(y, prob)
    rel = reliability_curve(y, prob)
    rel.to_csv(args.out_dir / "reliability_curve.csv", index=False)

    thr = youden_threshold(y, prob)
    m = metrics_row(y, prob, thr=thr)
    lo, hi = bootstrap_auc_ci(y, prob, g)

    summary = {
        "config": args.config, "model": args.model, "repeats": args.repeats,
        "n_pooled_test_rows": len(y), "n_unique_patients": int(len(np.unique(g))),
        "brier_score": brier, "AUC": m["AUC"], "AUC_95CI_low": lo, "AUC_95CI_high": hi,
        "youden_threshold": thr, "Accuracy_at_threshold": m["Accuracy"],
        "Sensitivity_at_threshold": m["Recall(Sensitivity)"], "Specificity_at_threshold": m["Specificity"],
        "TP": m["TP"], "TN": m["TN"], "FP": m["FP"], "FN": m["FN"],
    }
    pd.DataFrame([summary]).to_csv(args.out_dir / "summary.csv", index=False)
    print(pd.Series(summary).to_string())
    print()
    print("reliability curve (predicted vs observed, by bin):")
    print(rel.to_string(index=False))
    print()
    print("CAVEAT: threshold chosen on the same pooled predictions reported above "
          "(no separate held-out dev set exists yet) -- treat accuracy/sensitivity/"
          "specificity at this threshold as optimistic, not a locked clinical cutoff.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
