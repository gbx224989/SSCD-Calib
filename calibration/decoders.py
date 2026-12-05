"""Decoding rules operating on C x C scene-pair score matrices.

All decoders accept logits/scores shaped either ``[B, C * C]`` (row-major ordered
``(q1, q2)`` pairs) or ``[B, C, C]``, supporting both Joint Transition Scoring
models and additive Independent Bi-Temporal Classification models.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def change_mask(num_classes: int) -> np.ndarray:
    """Return boolean mask of length ``C^2`` marking off-diagonal transitions ``q1 != q2``."""
    return np.array(
        [q1 != q2 for q1 in range(num_classes) for q2 in range(num_classes)],
        dtype=bool,
    )


def to_flat_scores(scores: ArrayLike, num_classes: int) -> np.ndarray:
    """Validate and reshape score array to float64 ``[B, C * C]``."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[1:] == (num_classes, num_classes):
        return arr.reshape(arr.shape[0], num_classes * num_classes)
    if arr.ndim == 2 and arr.shape[1] == num_classes * num_classes:
        return arr
    raise ValueError(
        f"Expected scores shape [B, {num_classes}, {num_classes}] or "
        f"[B, {num_classes * num_classes}], got {arr.shape}."
    )


def _best_within_subsets(scores_flat: np.ndarray, mask_chg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return highest-scoring flat indices inside off-diagonal O and diagonal D."""
    chg_cols = np.flatnonzero(mask_chg)
    unchg_cols = np.flatnonzero(~mask_chg)
    idx_c = chg_cols[np.argmax(scores_flat[:, chg_cols], axis=1)]
    idx_u = unchg_cols[np.argmax(scores_flat[:, unchg_cols], axis=1)]
    return idx_c, idx_u


def decode_direct_max_score(scores: ArrayLike, num_classes: int) -> np.ndarray:
    """Unretouched Direct Max-Score decoding across all ordered pairs D U O."""
    flat = to_flat_scores(scores, num_classes)
    return np.argmax(flat, axis=1)


def decode_score_bias(scores: ArrayLike, bias: float, num_classes: int) -> np.ndarray:
    """Score Bias decoding: S_Bias(q1, q2) = S_{q1, q2} + b * I[q1 != q2]."""
    flat = to_flat_scores(scores, num_classes)
    mask_chg = change_mask(num_classes)
    adjusted = flat + float(bias) * mask_chg[None, :]
    return np.argmax(adjusted, axis=1)


def decode_bidirectional_la(
    scores: ArrayLike,
    log_prior: ArrayLike,
    tau: float,
    num_classes: int,
) -> np.ndarray:
    """Bidirectional Logit Adjustment: S_LA(q1, q2) = S_{q1, q2} - tau * log pi_train."""
    flat = to_flat_scores(scores, num_classes)
    lp = np.asarray(log_prior, dtype=np.float64).reshape(num_classes * num_classes)
    adjusted = flat - float(tau) * lp[None, :]
    return np.argmax(adjusted, axis=1)


def compute_two_stage_change_prob(
    scores: ArrayLike,
    temperature: float,
    num_classes: int,
) -> np.ndarray:
    """Compute Two-Stage Softmax off-diagonal change probability mass P_chg."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    flat = to_flat_scores(scores, num_classes)
    mask_chg = change_mask(num_classes)
    scaled = flat / float(temperature)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    return np.sum(probs[:, mask_chg], axis=1)


def compute_bitemporal_change_prob(
    logits_t1: ArrayLike,
    logits_t2: ArrayLike,
    temperature: float,
) -> np.ndarray:
    """Closed-form O(C) TS probability for Independent Bi-Temporal additive scores.

    When S_{q1, q2} = L1[q1] + L2[q2], P_chg equals 1 - <p1, p2> where
    p_t = softmax(L_t / T_s).
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    l1 = np.asarray(logits_t1, dtype=np.float64) / float(temperature)
    l2 = np.asarray(logits_t2, dtype=np.float64) / float(temperature)
    l1 = l1 - np.max(l1, axis=1, keepdims=True)
    l2 = l2 - np.max(l2, axis=1, keepdims=True)
    p1 = np.exp(l1)
    p1 /= np.sum(p1, axis=1, keepdims=True)
    p2 = np.exp(l2)
    p2 /= np.sum(p2, axis=1, keepdims=True)
    return 1.0 - np.sum(p1 * p2, axis=1)


def decode_two_stage_softmax(
    scores: ArrayLike,
    temperature: float,
    threshold: float,
    num_classes: int,
) -> np.ndarray:
    """Two-Stage Softmax (TS) decoding: pool P_chg, threshold at theta*, then max inside O or D."""
    flat = to_flat_scores(scores, num_classes)
    mask_chg = change_mask(num_classes)
    p_chg = compute_two_stage_change_prob(flat, temperature, num_classes)
    idx_c, idx_u = _best_within_subsets(flat, mask_chg)
    return np.where(p_chg >= float(threshold), idx_c, idx_u)


def decode_explicit_cascade(
    scores: ArrayLike,
    binary_logits: ArrayLike,
    threshold: float,
    num_classes: int,
) -> np.ndarray:
    """Explicit Binary Cascade decoding using external sigmoid gate p_chg >= theta."""
    flat = to_flat_scores(scores, num_classes)
    mask_chg = change_mask(num_classes)
    z = np.clip(np.asarray(binary_logits, dtype=np.float64).reshape(-1), -50.0, 50.0)
    p_bin = 1.0 / (1.0 + np.exp(-z))
    idx_c, idx_u = _best_within_subsets(flat, mask_chg)
    return np.where(p_bin >= float(threshold), idx_c, idx_u)
