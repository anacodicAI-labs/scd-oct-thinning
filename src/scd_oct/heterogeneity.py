"""Formal heterogeneity check between the two cohorts' headline AUCs.

TRIPOD+AI items 12d/23b ask whether performance is reported AND whether
heterogeneity across clusters (here: the two hospital sites) is examined,
not just reported side by side. This does two things:

1. A patient-level bootstrap difference test: resample each cohort's pooled
   out-of-fold predictions (scd_oct.calibration's output) independently many
   times, compute AUC each draw, and report the 95% CI of (AUC_1 - AUC_2)
   and a two-sided bootstrap p-value. If that CI excludes 0, the two
   cohorts' AUCs are statistically distinguishable, not just numerically
   different.
2. Cochran's Q and I^2 (standard meta-analysis heterogeneity statistics),
   treating each cohort as one "study" with its AUC and an approximate
   standard error derived from its 95% CI width.

Usage:
    python -m scd_oct.heterogeneity --pooled-oof1 results/calibration/cohort1/pooled_oof.csv \
        --pooled-oof2 results/calibration/cohort2/pooled_oof.csv --out results/heterogeneity.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .train import bootstrap_auc_ci


def bootstrap_auc_dist(y, prob, groups, n=2000, seed=0):
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    by_g = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        idx = np.concatenate([by_g[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], prob[idx]))
    return np.array(vals)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pooled-oof1", type=Path, required=True)
    ap.add_argument("--pooled-oof2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    d1 = pd.read_csv(args.pooled_oof1)
    d2 = pd.read_csv(args.pooled_oof2)

    auc1 = roc_auc_score(d1.y, d1.prob)
    auc2 = roc_auc_score(d2.y, d2.prob)
    lo1, hi1 = bootstrap_auc_ci(d1.y.to_numpy(), d1.prob.to_numpy(), d1.subject_id.to_numpy())
    lo2, hi2 = bootstrap_auc_ci(d2.y.to_numpy(), d2.prob.to_numpy(), d2.subject_id.to_numpy())

    dist1 = bootstrap_auc_dist(d1.y.to_numpy(), d1.prob.to_numpy(), d1.subject_id.to_numpy(), n=args.n_boot, seed=1)
    dist2 = bootstrap_auc_dist(d2.y.to_numpy(), d2.prob.to_numpy(), d2.subject_id.to_numpy(), n=args.n_boot, seed=2)
    n = min(len(dist1), len(dist2))
    diff = dist1[:n] - dist2[:n]
    diff_lo, diff_hi = np.percentile(diff, [2.5, 97.5])
    p_boot = 2 * min((diff > 0).mean(), (diff < 0).mean())

    # Cochran's Q / I^2, SE approximated from each 95% CI's half-width / 1.96
    se1, se2 = (hi1 - lo1) / (2 * 1.96), (hi2 - lo2) / (2 * 1.96)
    w1, w2 = 1 / se1**2, 1 / se2**2
    pooled = (w1 * auc1 + w2 * auc2) / (w1 + w2)
    q = w1 * (auc1 - pooled) ** 2 + w2 * (auc2 - pooled) ** 2
    i2 = max(0.0, (q - 1) / q) * 100 if q > 0 else 0.0

    summary = {
        "cohort1_AUC": auc1, "cohort1_95CI_low": lo1, "cohort1_95CI_high": hi1,
        "cohort2_AUC": auc2, "cohort2_95CI_low": lo2, "cohort2_95CI_high": hi2,
        "AUC_diff": auc1 - auc2, "AUC_diff_95CI_low": diff_lo, "AUC_diff_95CI_high": diff_hi,
        "bootstrap_p_value": p_boot, "cochrans_Q": q, "I_squared_pct": i2,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(args.out, index=False)
    print(pd.Series(summary).to_string())
    print()
    verdict = "statistically distinguishable" if diff_lo > 0 or diff_hi < 0 else "not statistically distinguishable"
    print(f"Verdict: the two cohorts' AUCs are {verdict} at the 95% level "
          f"(I^2={i2:.0f}%, 0%=no heterogeneity beyond chance, 100%=all heterogeneity).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
