"""Accuracy and calibration metrics for typed decisions.

All functions take plain numpy arrays so they can be tested against known
values and reused by any adapter. Conventions:

* ``probs``: (n, k) array, rows sum to 1 (choice), or (n,) array of P(yes) (noul).
* ``y``: (n,) integer gold labels.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import spearmanr

EPS = 1e-12


# ---------------------------------------------------------------- helpers
def as_two_class(p_yes: np.ndarray) -> np.ndarray:
    """Turn P(yes) into an (n, 2) distribution [P(no), P(yes)]."""
    p_yes = np.clip(np.asarray(p_yes, dtype=float), 0.0, 1.0)
    return np.stack([1.0 - p_yes, p_yes], axis=1)


def _ragged_to_matrix(probs) -> np.ndarray:
    """Choice items can have different option counts; pad with zeros."""
    if isinstance(probs, np.ndarray) and probs.ndim == 2:
        return probs.astype(float)
    k = max(len(p) for p in probs)
    out = np.zeros((len(probs), k))
    for i, p in enumerate(probs):
        out[i, : len(p)] = p
    return out


# ---------------------------------------------------------------- accuracy
def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(probs, axis=1) == y))


def macro_f1(probs: np.ndarray, y: np.ndarray) -> float:
    pred = np.argmax(probs, axis=1)
    f1s = []
    for c in np.unique(np.concatenate([y, pred])):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


# ---------------------------------------------------------------- calibration
def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Brier score: mean over items of sum_k (p_k - 1[y=k])^2.

    For two classes this is twice the common binary Brier score
    mean((p_yes - y)^2); use ``binary_brier`` for that convention.
    """
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def binary_brier(p_yes: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p_yes, dtype=float) - y) ** 2))


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0))))


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15, adaptive: bool = True) -> float:
    """Top-label expected calibration error.

    ``adaptive=True`` uses equal-mass bins, which is less sensitive to the
    empty high-confidence-bin problem than equal-width bins.
    """
    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == y).astype(float)
    n = len(conf)
    if n == 0:
        return float("nan")
    if adaptive:
        order = np.argsort(conf, kind="stable")
        bins = np.array_split(order, min(n_bins, n))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
        bins = [np.where(idx == b)[0] for b in range(n_bins)]
    total = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        total += len(b) / n * abs(conf[b].mean() - correct[b].mean())
    return float(total)


def reliability_curve(probs: np.ndarray, y: np.ndarray, n_bins: int = 10):
    """Equal-width bins: returns (mean confidence, accuracy, count) per bin."""
    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return rows


# ---------------------------------------------------------------- noul thresholds
def threshold_sweep(p_yes: np.ndarray, y: np.ndarray, grid: np.ndarray | None = None):
    """Accuracy at each threshold; returns (best_threshold, best_acc, acc_at_0.5)."""
    p_yes = np.asarray(p_yes, dtype=float)
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    accs = np.array([np.mean((p_yes >= t).astype(int) == y) for t in grid])
    best = int(np.argmax(accs))
    return float(grid[best]), float(accs[best]), float(np.mean((p_yes >= 0.5).astype(int) == y))


# ---------------------------------------------------------------- selective prediction
def risk_coverage(probs: np.ndarray, y: np.ndarray):
    """Answer the most confident items first. Returns (coverage, accuracy) arrays
    and the area under the accuracy-coverage curve (higher is better)."""
    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == y).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(y) + 1)
    coverage = np.arange(1, len(y) + 1) / len(y)
    return coverage, cum_acc, float(np.mean(cum_acc))


# ---------------------------------------------------------------- score metrics
def mae(pred: np.ndarray, gold: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(gold))))


def spearman(pred: np.ndarray, gold: np.ndarray) -> float:
    if np.std(pred) == 0 or np.std(gold) == 0:
        return float("nan")
    return float(spearmanr(pred, gold).statistic)


def interval_coverage(mean: np.ndarray, std: np.ndarray, gold: np.ndarray, level: float = 0.9) -> float:
    """Fraction of gold values inside the Gaussian central interval at ``level``."""
    from scipy.stats import norm

    z = norm.ppf(0.5 + level / 2)
    mean, std, gold = map(np.asarray, (mean, std, gold))
    return float(np.mean(np.abs(gold - mean) <= z * std))


# ---------------------------------------------------------------- uncertainty
def bootstrap_ci(
    metric: Callable[..., float],
    *arrays: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap CI, resampling items."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    point = metric(*arrays)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats.append(metric(*(a[idx] for a in arrays)))
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


# ---------------------------------------------------------------- task report
def task_report(items, preds, n_boot: int = 1000) -> dict:
    """Compute every metric that applies to one task's items and predictions."""
    by_id = {p.id: p for p in preds}
    missing = [it.id for it in items if it.id not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} items have no prediction, e.g. {missing[:3]}")
    qtype = items[0].type
    if any(it.type != qtype for it in items):
        raise ValueError("task_report expects items of a single question type")
    report: dict = {"type": qtype, "n": len(items)}

    if qtype in ("choice", "noul"):
        y = np.array([int(it.gold) for it in items])
        if qtype == "choice":
            probs = _ragged_to_matrix([by_id[it.id].probs for it in items])
        else:
            p_yes = np.array([by_id[it.id].p_yes for it in items])
            probs = as_two_class(p_yes)
            t, acc_t, acc_half = threshold_sweep(p_yes, y)
            report.update(
                best_threshold=t,
                acc_at_best_threshold=acc_t,
                acc_at_0_5=acc_half,
                binary_brier=binary_brier(p_yes, y),
            )
        for name, fn in [("accuracy", accuracy), ("ece", ece), ("brier", brier), ("nll", nll)]:
            pt, lo, hi = bootstrap_ci(fn, probs, y, n_boot=n_boot)
            report[name] = {"value": pt, "ci95": [lo, hi]}
        report["macro_f1"] = macro_f1(probs, y)
        report["aurc_accuracy"] = risk_coverage(probs, y)[2]
    else:
        gold = np.array([float(it.gold) for it in items])
        pred = np.array([by_id[it.id].score for it in items])
        for name, fn in [("mae", mae), ("spearman", spearman)]:
            pt, lo, hi = bootstrap_ci(fn, pred, gold, n_boot=n_boot)
            report[name] = {"value": pt, "ci95": [lo, hi]}
        stds = [by_id[it.id].score_std for it in items]
        if all(s is not None for s in stds):
            report["coverage_90"] = interval_coverage(pred, np.array(stds), gold, 0.9)

    lat = [by_id[it.id].latency_ms for it in items if by_id[it.id].latency_ms is not None]
    if lat:
        report["latency_ms_p50"] = float(np.percentile(lat, 50))
        report["latency_ms_p95"] = float(np.percentile(lat, 95))
    cost = [by_id[it.id].cost_usd for it in items if by_id[it.id].cost_usd is not None]
    if cost:
        report["cost_usd_total"] = float(np.sum(cost))
    return report
