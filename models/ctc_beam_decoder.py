"""
CTC Prefix Beam Search Decoder & Sequence Error Metrics (CER / WER).

Replaces multi-threshold static/dynamic routers during sequence evaluation with
exact CTC marginal probability decoding over `<blank> + A-Z + 0-9 + dynamic words`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


def _logsumexp2(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def greedy_ctc_decode(
    log_probs: np.ndarray,
    vocab: Sequence[str],
    blank_id: int = 0,
    min_peak_prob: float = 0.0,
) -> List[str]:
    """Collapses repeated frames and removes `<blank>` per standard CTC rule."""
    arr = np.asarray(log_probs, dtype=np.float32)
    ids = np.argmax(arr, axis=-1).tolist()
    out: List[str] = []
    prev = blank_id
    for t, cid in enumerate(ids):
        if cid != blank_id and cid != prev:
            if min_peak_prob <= 0.0 or float(math.exp(float(arr[t, cid]))) >= min_peak_prob:
                out.append(str(vocab[cid]))
        prev = cid
    return out


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    vocab: Sequence[str],
    beam_width: int = 8,
    blank_id: int = 0,
    top_k_per_step: int = 8,
    token_prior_bias: Optional[np.ndarray] = None,
) -> Tuple[List[str], float]:
    """
    Exact CTC prefix beam search merging blank/non-blank alignments across frames.
    Returns `(decoded_tokens, log_probability)`.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if token_prior_bias is not None:
        lp = lp + np.asarray(token_prior_bias, dtype=np.float64)[None, :]
        # Re-normalize row log-softmax after applying optional mode bias
        row_max = np.max(lp, axis=-1, keepdims=True)
        lp = lp - (row_max + np.log(np.sum(np.exp(lp - row_max), axis=-1, keepdims=True)))

    T, V = lp.shape
    # beams map prefix tuple -> (p_blank, p_non_blank) in log space
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(T):
        next_beams: Dict[Tuple[int, ...], List[float]] = {}

        def _acc(pref: Tuple[int, ...], p_b: float, p_nb: float) -> None:
            if pref not in next_beams:
                next_beams[pref] = [-math.inf, -math.inf]
            if p_b != -math.inf:
                next_beams[pref][0] = _logsumexp2(next_beams[pref][0], p_b)
            if p_nb != -math.inf:
                next_beams[pref][1] = _logsumexp2(next_beams[pref][1], p_nb)

        # Restrict candidate non-blank tokens per timestep for speed
        top_cands = np.argsort(-lp[t])[: min(top_k_per_step, V)].tolist()
        if blank_id not in top_cands:
            top_cands.append(blank_id)

        p_t_blank = float(lp[t, blank_id])
        for prefix, (p_b, p_nb) in beams.items():
            p_total = _logsumexp2(p_b, p_nb)
            # Extend by blank (same prefix)
            _acc(prefix, p_total + p_t_blank, -math.inf)

            last_tok = prefix[-1] if prefix else -1
            for c in top_cands:
                if c == blank_id:
                    continue
                p_tc = float(lp[t, c])
                if c == last_tok:
                    # Same token without blank merges into same prefix from p_nb
                    _acc(prefix, -math.inf, p_nb + p_tc)
                    # Same token separated by blank creates repeated token prefix + (c,)
                    _acc(prefix + (c,), -math.inf, p_b + p_tc)
                else:
                    _acc(prefix + (c,), -math.inf, p_total + p_tc)

        scored = sorted(
            next_beams.items(),
            key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beams = {k: (v[0], v[1]) for k, v in scored}

    best_prefix, (pb, pnb) = max(beams.items(), key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]))
    return [str(vocab[i]) for i in best_prefix], _logsumexp2(pb, pnb)


def edit_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Standard Levenshtein distance between two token or character sequences."""
    la, lb = len(seq_a), len(seq_b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[lb]


def sequence_error_rate(preds: Sequence[Sequence[str]], refs: Sequence[Sequence[str]]) -> float:
    """Computes corpus token error rate (`sum edit_distance / sum len(ref)`)."""
    total_err = 0
    total_len = 0
    for p, r in zip(preds, refs):
        total_err += edit_distance(list(p), list(r))
        total_len += len(r)
    return float(total_err / max(1, total_len))
