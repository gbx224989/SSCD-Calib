"""Validation-only parameter selection for Retraining-Free Calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
from numpy.typing import ArrayLike

from .decoders import (
    change_mask,
    compute_two_stage_change_prob,
    decode_bidirectional_la,
    decode_direct_max_score,
    decode_score_bias,
    decode_two_stage_softmax,
    to_flat_scores,
)


@dataclass(frozen=True)
class CalibrationResult:
    """Locked calibration parameters selected strictly on validation Change F1."""

    method: str
    params: Dict[str, float]
    val_change_f1: float
    split_name: str = "val"


def _assert_validation_split(split_name: str) -> None:
    norm = split_name.strip().lower()
    if "test" in norm:
        raise ValueError(
            f"Leakage guard: calibration tuning must never run on '{split_name}'. "
            "Pass validation split arrays only."
        )


def _fast_binary_f1(gt_chg: np.ndarray, pred_chg: np.ndarray) -> float:
    tp = int(np.sum(gt_chg & pred_chg))
    fp = int(np.sum(~gt_chg & pred_chg))
    fn = int(np.sum(gt_chg & ~pred_chg))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def estimate_laplace_log_prior(
    gt_t1: ArrayLike,
    gt_t2: ArrayLike,
    num_classes: int,
    alpha: float = 1.0,
) -> np.ndarray:
    """Estimate Laplace-smoothed training prior log pi_train(q1, q2) over C^2 cells."""
    y1 = np.asarray(gt_t1, dtype=np.int64)
    y2 = np.asarray(gt_t2, dtype=np.int64)
    counts = np.bincount(y1 * num_classes + y2, minlength=num_classes * num_classes).astype(np.float64)
    smoothed = counts + float(alpha)
    probs = smoothed / np.sum(smoothed)
    return np.log(probs)


def fit_score_bias(
    val_scores: ArrayLike,
    val_t1: ArrayLike,
    val_t2: ArrayLike,
    num_classes: int,
    split_name: str = "val",
) -> CalibrationResult:
    """Fit exact optimal scalar off-diagonal bias b* on validation Change F1."""
    _assert_validation_split(split_name)
    flat = to_flat_scores(val_scores, num_classes)
    mask_chg = change_mask(num_classes)
    gt_chg = np.asarray(val_t1, dtype=np.int64) != np.asarray(val_t2, dtype=np.int64)

    # Margin m = max(D) - max(O); predicted changed iff m < b.
    margins = np.max(flat[:, ~mask_chg], axis=1) - np.max(flat[:, mask_chg], axis=1)
    order = np.argsort(margins)
    m_sorted = margins[order]
    y_sorted = gt_chg[order].astype(np.int64)

    total_pos = int(np.sum(gt_chg))
    tp_cum = np.cumsum(y_sorted)
    pred_cum = np.arange(1, len(y_sorted) + 1)
    fp_cum = pred_cum - tp_cum
    fn_cum = total_pos - tp_cum
    denom = 2 * tp_cum + fp_cum + fn_cum
    f1s = np.where(denom > 0, 2.0 * tp_cum / np.maximum(denom, 1), 0.0)

    diff_idx = np.flatnonzero(np.diff(m_sorted) > 1e-12)
    best_key = (1.0, float("inf"), 0.0)
    best_b, best_f1 = 0.0, 0.0

    candidates: list[tuple[float, float]] = [
        (float(m_sorted[0] - 1.0), 0.0),
        (float(m_sorted[-1] + 1.0), float(f1s[-1])),
    ]
    for idx in diff_idx:
        b = 0.5 * float(m_sorted[idx] + m_sorted[idx + 1])
        candidates.append((b, float(f1s[idx])))

    # Evaluate b=0 explicitly on exact sorted boundary
    n_lt0 = int(np.searchsorted(m_sorted, 0.0, side="left"))
    f1_zero = float(f1s[n_lt0 - 1]) if n_lt0 > 0 else 0.0
    candidates.append((0.0, f1_zero))

    for b, f1 in candidates:
        key = (-f1, abs(b), b)
        if key < best_key:
            best_key = key
            best_b, best_f1 = b, f1

    return CalibrationResult(method="score_bias", params={"b": best_b}, val_change_f1=best_f1, split_name=split_name)


def fit_bidirectional_la(
    val_scores: ArrayLike,
    val_t1: ArrayLike,
    val_t2: ArrayLike,
    log_prior: ArrayLike,
    num_classes: int,
    tau_grid: Optional[np.ndarray] = None,
    split_name: str = "val",
) -> CalibrationResult:
    """Sweep tau in [-1.5, 1.5] (step 0.02) on validation to maximize Change F1."""
    _assert_validation_split(split_name)
    flat = to_flat_scores(val_scores, num_classes)
    lp = np.asarray(log_prior, dtype=np.float64).reshape(num_classes * num_classes)
    gt_chg = np.asarray(val_t1, dtype=np.int64) != np.asarray(val_t2, dtype=np.int64)
    grid = tau_grid if tau_grid is not None else np.round(np.linspace(-1.5, 1.5, 151), 4)

    best_key = (1.0, float("inf"))
    best_tau, best_f1 = 0.0, -1.0
    for tau in grid:
        pred = decode_bidirectional_la(flat, lp, float(tau), num_classes)
        pred_chg = (pred // num_classes) != (pred % num_classes)
        f1 = _fast_binary_f1(gt_chg, pred_chg)
        key = (-f1, abs(float(tau)))
        if key < best_key:
            best_key = key
            best_tau, best_f1 = float(tau), f1

    return CalibrationResult(
        method="bidirectional_la",
        params={"tau": best_tau},
        val_change_f1=best_f1,
        split_name=split_name,
    )


def fit_two_stage_softmax(
    val_scores: ArrayLike,
    val_t1: ArrayLike,
    val_t2: ArrayLike,
    num_classes: int,
    temperatures: Iterable[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    n_quantiles: int = 199,
    split_name: str = "val",
) -> CalibrationResult:
    """Grid search (T_s, theta*) on validation Change F1 using empirical quantiles."""
    _assert_validation_split(split_name)
    flat = to_flat_scores(val_scores, num_classes)
    gt_chg = np.asarray(val_t1, dtype=np.int64) != np.asarray(val_t2, dtype=np.int64)
    q_levels = np.linspace(0.01, 0.99, n_quantiles)

    best_key = (1.0, float("inf"), float("inf"))
    best_ts, best_theta, best_f1 = 1.0, 0.5, -1.0

    for ts in temperatures:
        p_chg = compute_two_stage_change_prob(flat, float(ts), num_classes)
        thetas = np.unique(np.quantile(p_chg, q_levels))
        for theta in thetas:
            f1 = _fast_binary_f1(gt_chg, p_chg >= float(theta))
            key = (-f1, abs(float(ts) - 1.0), abs(float(theta) - 0.5))
            if key < best_key:
                best_key = key
                best_ts, best_theta, best_f1 = float(ts), float(theta), f1

    return CalibrationResult(
        method="two_stage_softmax",
        params={"T_s": best_ts, "theta": best_theta},
        val_change_f1=best_f1,
        split_name=split_name,
    )


def fit_calibration(
    method: str,
    val_scores: ArrayLike,
    val_t1: ArrayLike,
    val_t2: ArrayLike,
    num_classes: int,
    log_prior: Optional[ArrayLike] = None,
    temperatures: Iterable[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    split_name: str = "val",
) -> CalibrationResult:
    """Unified entry point for fitting a Retraining-Free Calibration rule on validation."""
    m = method.lower()
    if m == "score_bias":
        return fit_score_bias(val_scores, val_t1, val_t2, num_classes, split_name=split_name)
    if m == "bidirectional_la":
        if log_prior is None:
            raise ValueError("log_prior is required for method='bidirectional_la'.")
        return fit_bidirectional_la(val_scores, val_t1, val_t2, log_prior, num_classes, split_name=split_name)
    if m == "two_stage_softmax":
        return fit_two_stage_softmax(
            val_scores, val_t1, val_t2, num_classes, temperatures=temperatures, split_name=split_name
        )
    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibration(
    scores: ArrayLike,
    result: CalibrationResult,
    num_classes: int,
    log_prior: Optional[ArrayLike] = None,
) -> np.ndarray:
    """Apply frozen validation-tuned calibration parameters to unseen scores."""
    m = result.method.lower()
    if m == "raw":
        return decode_direct_max_score(scores, num_classes)
    if m == "score_bias":
        return decode_score_bias(scores, result.params["b"], num_classes)
    if m == "bidirectional_la":
        if log_prior is None:
            raise ValueError("log_prior is required to apply 'bidirectional_la'.")
        return decode_bidirectional_la(scores, log_prior, result.params["tau"], num_classes)
    if m == "two_stage_softmax":
        return decode_two_stage_softmax(
            scores, result.params["T_s"], result.params["theta"], num_classes
        )
    raise ValueError(f"Unknown calibration method: {result.method}")
