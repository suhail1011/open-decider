"""Post-hoc calibration fitted on a held-out calibration split.

Temperature scaling divides logits by one scalar T > 0 chosen to minimise
negative log-likelihood. It never changes the argmax, so accuracy is
unchanged and only confidence moves; that makes it the baseline any
calibration-focused training (Brier loss, RL with a calibration reward)
has to beat.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax


def _choice_nll(log_t: float, logits: list[np.ndarray], y: np.ndarray) -> float:
    t = np.exp(log_t)
    return -float(np.mean([log_softmax(l / t)[yi] for l, yi in zip(logits, y)]))


def _noul_nll(log_t: float, logits: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(expit(logits / np.exp(log_t)), 1e-12, 1 - 1e-12)
    return -float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(logits, y, qtype: str) -> float:
    """Return T minimising NLL. ``logits`` is a list of 1-D arrays (choice,
    ragged allowed) or a 1-D array of yes-logits (noul)."""
    y = np.asarray(y)
    if qtype == "choice":
        logits = [np.asarray(l, dtype=float) for l in logits]
        fn = lambda lt: _choice_nll(lt, logits, y)  # noqa: E731
    elif qtype == "noul":
        logits = np.asarray(logits, dtype=float).reshape(-1)
        fn = lambda lt: _noul_nll(lt, logits, y)  # noqa: E731
    else:
        raise ValueError("temperature scaling applies to choice and noul only")
    res = minimize_scalar(fn, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(preds, temperature: float):
    """Return copies of predictions with probabilities recomputed from logits / T."""
    out = []
    for p in preds:
        if p.logits is None:
            raise ValueError(f"prediction {p.id} has no logits; cannot temperature-scale")
        l = np.asarray(p.logits, dtype=float) / temperature
        if p.type == "choice":
            update = {"probs": np.exp(log_softmax(l)).tolist()}
        elif p.type == "noul":
            update = {"p_yes": float(expit(l[0]))}
        else:
            update = {}
        out.append(p.model_copy(update=update))
    return out
