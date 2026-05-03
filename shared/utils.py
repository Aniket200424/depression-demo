"""
Shared utilities used across agents.
Placed in /shared/utils.py — not a service, just helpers.
"""

import numpy as np


def align_temporal(a: np.ndarray, v: np.ndarray, max_len: int = 400):
    """
    Align acoustic (T_a, 25) and visual (T_v, 136) to the same T,
    then pad/trim to max_len.

    Strategy:
      - Resample the shorter modality to match the longer one.
      - Clip to max_len.
    """
    T_a, T_v = len(a), len(v)
    T_target = min(max(T_a, T_v), max_len)

    def _resample(seq, target):
        T, D = seq.shape
        if T == target:
            return seq
        old_x = np.linspace(0, T - 1, T)
        new_x = np.linspace(0, T - 1, target)
        out = np.zeros((target, D), dtype=np.float32)
        for d in range(D):
            out[:, d] = np.interp(new_x, old_x, seq[:, d])
        return out

    a = _resample(a, T_target)
    v = _resample(v, T_target)
    return a, v, T_target


def zscore(x: np.ndarray) -> np.ndarray:
    """Per-feature z-score normalisation (matches DVlogSeqDataset)."""
    mu  = x.mean(0, keepdims=True)
    std = x.std(0,  keepdims=True) + 1e-6
    return (x - mu) / std
