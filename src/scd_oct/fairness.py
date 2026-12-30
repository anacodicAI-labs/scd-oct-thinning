"""Subgroup (fairness) performance check for cohort 1 (the only cohort with
age/sex/genotype).

Reuses the pooled out-of-fold predictions scd_oct.calibration already
produces for the headline model (same locked B_patient_split protocol, no
new model fit), joins in gender/genotype/age-at-imaging from Ashley's label
sheet, and reports AUC + Brier score per subgroup with a patient-level
bootstrap 95% CI.

Caveat: this cohort has 55 patients; most subgroups below are small, so a
CI that is wide or includes 0.5 means "not enough data to tell," not
necessarily "the model is unfair here." Read these as hypothesis-generating,
not confirmatory.

Usage:
    python -m scd_oct.fairness --pooled-oof results/calibration/cohort1/pooled_oof.csv \
        --labels data_from_ashley/labels_template_updated.xlsx --out results/fairness/cohort1.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .train import bootstrap_auc_ci


def subgroup_metrics(y: np.ndarray, prob: np.ndarray, g: np.ndarray) -> dict:
    n_pat = int(len(np.unique(g)))
    if len(np.unique(y)) < 2 or n_pat < 5:
        return {"n_rows": len(y), "n_patients": n_pat, "n_abnormal": int(y.sum()),
                "AUC": float("nan"), "AUC_95CI_low": float("nan"), "AUC_95CI_high": float("nan"),
                "Brier": float("nan"), "note": "too few patients or one class only"}
    lo, hi = bootstrap_auc_ci(y, prob, g)
    return {"n_rows": len(y), "n_patients": n_pat, "n_abnormal": int(y.sum()),
            "AUC": roc_auc_score(y, prob), "AUC_95CI_low": lo, "AUC_95CI_high": hi,
            "Brier": brier_score_loss(y, prob), "note": ""}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pooled-oof", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    oof = pd.read_csv(args.pooled_oof)
    demo = pd.read_excel(args.labels)
    demo = demo[["subject_id", "gender", "Genotype", "Age @ time of imaging"]].drop_duplicates("subject_id")
    df = oof.merge(demo, on="subject_id", how="left")
    missing = df["gender"].isna().sum()
    if missing:
        print(f"WARNING: {missing} pooled rows had no matching demographic row (subject_id not in label sheet)")

    age = df["Age @ time of imaging"]
    df["age_group"] = np.where(age < 18, "under_18", np.where(age < 40, "18_39", "40_plus"))

    rows = []
    rows.append({"subgroup": "ALL", **subgroup_metrics(df.y.to_numpy(), df.prob.to_numpy(), df.subject_id.to_numpy())})
    for col, label in [("gender", "gender"), ("Genotype", "genotype"), ("age_group", "age_group")]:
        for val, d in df.groupby(col, dropna=True):
            rows.append({"subgroup": f"{label}={val}",
                         **subgroup_metrics(d.y.to_numpy(), d.prob.to_numpy(), d.subject_id.to_numpy())})

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
