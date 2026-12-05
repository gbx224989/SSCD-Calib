"""Fit Retraining-Free Calibration strictly on validation scores and evaluate on test splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from calibration import (  # noqa: E402
    apply_calibration,
    compute_sscd_metrics,
    decode_direct_max_score,
    estimate_laplace_log_prior,
    fit_calibration,
    permutation_partial_match_baseline,
)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Direct Max-Score and Retraining-Free Calibration rules.")
    p.add_argument("--val_npz", type=Path, required=True, help="Validation score archive (.npz with scores, gt_t1, gt_t2).")
    p.add_argument("--test_npz", type=Path, nargs="+", required=True, help="One or more test score archives.")
    p.add_argument("--train_npz", type=Path, default=None, help="Optional train labels (.npz) for Bidirectional LA prior.")
    p.add_argument("--num_classes", type=int, default=10)
    p.add_argument("--out_json", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    C = args.num_classes
    val_z = np.load(args.val_npz)
    val_scores, val_y1, val_y2 = val_z["scores"], val_z["gt_t1"], val_z["gt_t2"]

    if args.train_npz is not None:
        tr_z = np.load(args.train_npz)
        log_prior = estimate_laplace_log_prior(tr_z["gt_t1"], tr_z["gt_t2"], C, alpha=1.0)
    else:
        log_prior = estimate_laplace_log_prior(val_y1, val_y2, C, alpha=1.0)

    # Strictly fit on validation split only
    locks = {
        "score_bias": fit_calibration("score_bias", val_scores, val_y1, val_y2, C, split_name="val"),
        "bidirectional_la": fit_calibration("bidirectional_la", val_scores, val_y1, val_y2, C, log_prior=log_prior, split_name="val"),
        "two_stage_softmax": fit_calibration("two_stage_softmax", val_scores, val_y1, val_y2, C, split_name="val"),
    }

    report = {
        "locks": {k: {"params": v.params, "val_change_f1": round(100.0 * v.val_change_f1, 2)} for k, v in locks.items()},
        "test_splits": {},
    }

    for tp in args.test_npz:
        tz = np.load(tp)
        tsc, ty1, ty2 = tz["scores"], tz["gt_t1"], tz["gt_t2"]
        split_res = {}

        raw_pred = decode_direct_max_score(tsc, C)
        split_res["direct_max_score"] = compute_sscd_metrics(raw_pred, ty1, ty2, C)
        split_res["partial_match_diagnostic"] = permutation_partial_match_baseline(raw_pred, ty1, ty2, C, n_perm=10000)

        for name, res in locks.items():
            pred = apply_calibration(tsc, res, C, log_prior=log_prior)
            split_res[name] = compute_sscd_metrics(pred, ty1, ty2, C)

        report["test_splits"][tp.stem] = split_res
        print(
            f"[{tp.stem}] Direct Max-Score F1={split_res['direct_max_score']['change_f1']:.2f} "
            f"(CPA={split_res['direct_max_score']['cpa']:.2f}) | "
            f"Bias={split_res['score_bias']['change_f1']:.2f} | "
            f"LA={split_res['bidirectional_la']['change_f1']:.2f} | "
            f"TS={split_res['two_stage_softmax']['change_f1']:.2f} "
            f"(CPA={split_res['two_stage_softmax']['cpa']:.2f})"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
