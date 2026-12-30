"""Side-by-side predictor-distribution comparison between the two cohorts.

TRIPOD+AI item 20c: a reader evaluating an external-validation claim needs
to see whether the two populations' predictor distributions and outcome
rates actually look comparable, not just the final AUC numbers.

Compares the EXTERNAL_TOTAL_ONLY_FEATURES columns (the ones both cohorts
produce under the same name -- see scd_oct.train) plus the outcome rate,
scan count, and patient count. Reports mean/SD per cohort and a Welch's
t-test p-value per feature (descriptive, not a formal equivalence test).
CAVEAT: the t-test treats each scan as independent, but a patient
contributes multiple scans, so these p-values are optimistic (too easily
significant) -- read them as "worth a closer look," not as a confirmed
population difference.

Usage:
    python -m scd_oct.cohort_compare --cohort1 results/features.csv \
        --cohort2 results/cohort2/features.csv --out results/cohort_compare.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_ind

from .evaluate import load
from .train import EXTERNAL_TOTAL_ONLY_FEATURES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort1", type=Path, required=True)
    ap.add_argument("--cohort2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    a, b = load(args.cohort1), load(args.cohort2)
    feats = [f for f in EXTERNAL_TOTAL_ONLY_FEATURES if f != "segment_id"]

    rows = [{"field": "n_scans", "cohort1": len(a), "cohort2": len(b), "p_value": float("nan")},
            {"field": "n_patients", "cohort1": a.subject_id.nunique(), "cohort2": b.subject_id.nunique(),
             "p_value": float("nan")},
            {"field": "outcome_rate (share abnormal)", "cohort1": a.y.mean(), "cohort2": b.y.mean(),
             "p_value": float("nan")}]
    for f in feats:
        va, vb = a[f].dropna(), b[f].dropna()
        p = ttest_ind(va, vb, equal_var=False).pvalue if len(va) > 1 and len(vb) > 1 else float("nan")
        rows.append({"field": f, "cohort1": f"{va.mean():.1f} +/- {va.std():.1f}",
                     "cohort2": f"{vb.mean():.1f} +/- {vb.std():.1f}", "p_value": p})

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
