"""Evaluation metrics, partial-match miss diagnostics, and bootstrap/permutation tests."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from numpy.typing import ArrayLike


def compute_sscd_metrics(
    pred_indices: ArrayLike,
    gt_t1: ArrayLike,
    gt_t2: ArrayLike,
    num_classes: int,
) -> Dict[str, float]:
    """Compute binary Change F1/P/R, CPA, Joint Kappa, and unchanged-positive F1_U."""
    pred = np.asarray(pred_indices, dtype=np.int64).reshape(-1)
    y1 = np.asarray(gt_t1, dtype=np.int64).reshape(-1)
    y2 = np.asarray(gt_t2, dtype=np.int64).reshape(-1)
    p1 = pred // num_classes
    p2 = pred % num_classes

    gt_chg = y1 != y2
    pred_chg = p1 != p2

    tp = int(np.sum(gt_chg & pred_chg))
    fp = int(np.sum(~gt_chg & pred_chg))
    fn = int(np.sum(gt_chg & ~pred_chg))
    tn = int(np.sum(~gt_chg & ~pred_chg))

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    # Changed-Pair Accuracy (exact (q1, q2) match among true changed pairs)
    n_chg = int(np.sum(gt_chg))
    y_joint = y1 * num_classes + y2
    cpa = float(np.mean(pred[gt_chg] == y_joint[gt_chg])) if n_chg > 0 else 0.0
    tp_mask = gt_chg & pred_chg
    cond_cpa_tp = float(np.mean(pred[tp_mask] == y_joint[tp_mask])) if tp > 0 else 0.0

    # Unchanged-positive binary convention (F1_U)
    tp_u, fp_u, fn_u = tn, fn, fp
    p_u = tp_u / (tp_u + fp_u) if (tp_u + fp_u) else 0.0
    r_u = tp_u / (tp_u + fn_u) if (tp_u + fn_u) else 0.0
    f1_u = 2.0 * p_u * r_u / (p_u + r_u) if (p_u + r_u) else 0.0

    # Joint Kappa over C^2 classes
    n = len(y_joint)
    k = num_classes * num_classes
    joint_oa = float(np.mean(pred == y_joint))
    hist_gt = np.bincount(y_joint, minlength=k).astype(np.float64)
    hist_pr = np.bincount(pred, minlength=k).astype(np.float64)
    p_e = float(np.dot(hist_gt, hist_pr)) / float(n * n) if n > 0 else 0.0
    jk = (joint_oa - p_e) / (1.0 - p_e) if (1.0 - p_e) > 1e-12 else 0.0

    return {
        "change_f1": 100.0 * f1,
        "change_precision": 100.0 * prec,
        "change_recall": 100.0 * rec,
        "cpa": 100.0 * cpa,
        "cond_cpa_tp": 100.0 * cond_cpa_tp,
        "joint_oa": 100.0 * joint_oa,
        "jk": 100.0 * jk,
        "p_u": 100.0 * p_u,
        "r_u": 100.0 * r_u,
        "f1_u": 100.0 * f1_u,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def partial_match_miss_rate(
    pred_indices: ArrayLike,
    gt_t1: ArrayLike,
    gt_t2: ArrayLike,
    num_classes: int,
) -> Dict[str, float]:
    """Fraction of diagonal false negatives retaining one true endpoint category."""
    pred = np.asarray(pred_indices, dtype=np.int64).reshape(-1)
    y1 = np.asarray(gt_t1, dtype=np.int64).reshape(-1)
    y2 = np.asarray(gt_t2, dtype=np.int64).reshape(-1)
    p1 = pred // num_classes
    p2 = pred % num_classes

    fn_mask = (y1 != y2) & (p1 == p2)
    n_fn = int(np.sum(fn_mask))
    if n_fn == 0:
        return {"n_fn": 0, "partial_match_pct": 0.0}
    matches = (p1[fn_mask] == y1[fn_mask]) | (p1[fn_mask] == y2[fn_mask])
    return {"n_fn": n_fn, "partial_match_pct": 100.0 * float(np.mean(matches))}


def permutation_partial_match_baseline(
    pred_indices: ArrayLike,
    gt_t1: ArrayLike,
    gt_t2: ArrayLike,
    num_classes: int,
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare observed partial-match rate against a frequency-preserving permutation null."""
    pred = np.asarray(pred_indices, dtype=np.int64).reshape(-1)
    y1 = np.asarray(gt_t1, dtype=np.int64).reshape(-1)
    y2 = np.asarray(gt_t2, dtype=np.int64).reshape(-1)
    p1 = pred // num_classes
    p2 = pred % num_classes

    fn_mask = (y1 != y2) & (p1 == p2)
    p_diag = p1[fn_mask]
    y1_fn = y1[fn_mask]
    y2_fn = y2[fn_mask]
    n_fn = len(p_diag)
    if n_fn == 0:
        return {"n_fn": 0, "observed_pct": 0.0, "null_mean_pct": 0.0, "null_sd_pct": 0.0, "p_value": 1.0}

    obs = float(np.mean((p_diag == y1_fn) | (p_diag == y2_fn))) * 100.0
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm, dtype=np.float64)
    for idx in range(n_perm):
        perm = p_diag[rng.permutation(n_fn)]
        nulls[idx] = float(np.mean((perm == y1_fn) | (perm == y2_fn))) * 100.0

    p_val = float(np.sum(nulls >= obs) + 1) / float(n_perm + 1)
    return {
        "n_fn": n_fn,
        "observed_pct": obs,
        "null_mean_pct": float(np.mean(nulls)),
        "null_sd_pct": float(np.std(nulls, ddof=1)),
        "p_value": p_val,
    }


def paired_bootstrap_f1_diff(
    preds_a: Sequence[ArrayLike],
    preds_b: Sequence[ArrayLike],
    gt_t1: ArrayLike,
    gt_t2: ArrayLike,
    num_classes: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Pair-clustered 3-seed paired bootstrap 95% CI for mean(F1_a - F1_b)."""
    y1 = np.asarray(gt_t1, dtype=np.int64).reshape(-1)
    y2 = np.asarray(gt_t2, dtype=np.int64).reshape(-1)
    gt_chg = y1 != y2
    n = len(gt_chg)
    rng = np.random.default_rng(seed)

    a_list = [(np.asarray(p) // num_classes) != (np.asarray(p) % num_classes) for p in preds_a]
    b_list = [(np.asarray(p) // num_classes) != (np.asarray(p) % num_classes) for p in preds_b]

    obs_diffs = []
    for ca, cb in zip(a_list, b_list):
        fa = 100.0 * 2 * np.sum(gt_chg & ca) / max(1, 2 * np.sum(gt_chg & ca) + np.sum(~gt_chg & ca) + np.sum(gt_chg & ~ca))
        fb = 100.0 * 2 * np.sum(gt_chg & cb) / max(1, 2 * np.sum(gt_chg & cb) + np.sum(~gt_chg & cb) + np.sum(gt_chg & ~cb))
        obs_diffs.append(fa - fb)

    boot_diffs = np.zeros(n_boot, dtype=np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    gt_b = gt_chg[idx]
    for ca, cb in zip(a_list, b_list):
        ca_b = ca[idx]
        cb_b = cb[idx]
        tp1 = np.sum(gt_b & ca_b, axis=1)
        fp1 = np.sum(~gt_b & ca_b, axis=1)
        fn1 = np.sum(gt_b & ~ca_b, axis=1)
        tp2 = np.sum(gt_b & cb_b, axis=1)
        fp2 = np.sum(~gt_b & cb_b, axis=1)
        fn2 = np.sum(gt_b & ~cb_b, axis=1)
        f1a = 100.0 * 2.0 * tp1 / np.maximum(1, 2 * tp1 + fp1 + fn1)
        f1b = 100.0 * 2.0 * tp2 / np.maximum(1, 2 * tp2 + fp2 + fn2)
        boot_diffs += (f1a - f1b) / float(len(a_list))

    return {
        "mean_diff": float(np.mean(obs_diffs)),
        "ci_low": float(np.percentile(boot_diffs, 2.5)),
        "ci_high": float(np.percentile(boot_diffs, 97.5)),
    }
