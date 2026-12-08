import numpy as np
import pytest

from open_decider import metrics as M
from open_decider.calibration import fit_temperature


def test_accuracy_and_brier_known_values():
    probs = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]])
    y = np.array([0, 1, 1])
    assert M.accuracy(probs, y) == pytest.approx(2 / 3)
    # per-item: (0.3^2*2)=0.18, (0.2^2*2)=0.08, (0.6^2*2)=0.72 -> mean 0.3266..
    assert M.brier(probs, y) == pytest.approx((0.18 + 0.08 + 0.72) / 3)
    assert M.binary_brier(probs[:, 1], y) == pytest.approx(M.brier(probs, y) / 2)
    assert M.nll(probs, y) == pytest.approx(-np.mean(np.log([0.7, 0.8, 0.4])))


def test_ece_zero_for_perfectly_calibrated_bins():
    # 10 items at 0.8 confidence, 8 correct -> calibrated in its bin
    probs = np.tile([0.8, 0.2], (10, 1))
    y = np.array([0] * 8 + [1] * 2)
    assert M.ece(probs, y, n_bins=1) == pytest.approx(0.0)
    assert M.ece(probs, y, n_bins=5, adaptive=False) == pytest.approx(0.0)


def test_ece_overconfident():
    probs = np.tile([0.9, 0.1], (10, 1))
    y = np.array([0] * 5 + [1] * 5)  # 50% accurate at 90% confidence
    assert M.ece(probs, y, n_bins=1) == pytest.approx(0.4)


def test_macro_f1_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([1, 1, 1], 200)
    y = rng.integers(0, 3, 200)
    assert M.macro_f1(probs, y) == pytest.approx(sk.f1_score(y, probs.argmax(1), average="macro"))


def test_threshold_sweep_finds_shifted_threshold():
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.6, 0.7])
    y = np.array([0, 0, 1, 1, 1, 1])
    t, acc, acc_half = M.threshold_sweep(p, y)
    assert acc == 1.0 and 0.2 < t <= 0.3
    assert acc_half == pytest.approx(4 / 6)


def test_risk_coverage_perfect_ranking():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4]])
    y = np.array([0, 0, 1])
    cov, acc, area = M.risk_coverage(probs, y)
    assert list(acc) == pytest.approx([1.0, 1.0, 2 / 3])


def test_interval_coverage():
    gold = np.zeros(1000)
    rng = np.random.default_rng(0)
    mean = rng.normal(0, 1, 1000)
    assert M.interval_coverage(mean, np.ones(1000), gold, 0.9) == pytest.approx(0.9, abs=0.03)


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(1)
    probs = rng.dirichlet([2, 1], 300)
    y = rng.integers(0, 2, 300)
    pt, lo, hi = M.bootstrap_ci(M.accuracy, probs, y, n_boot=200)
    assert lo <= pt <= hi


def test_temperature_recovers_known_scale():
    # Draw labels from softmax(z); then show the model logits 3*z. The NLL-optimal T is ~3.
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, (4000, 4))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=row) for row in p])
    t = fit_temperature(list(3 * z), y, "choice")
    assert t == pytest.approx(3.0, rel=0.1)

    zb = rng.normal(0, 2, 4000)
    yb = (rng.random(4000) < 1 / (1 + np.exp(-zb))).astype(int)
    assert fit_temperature(0.5 * zb, yb, "noul") == pytest.approx(0.5, rel=0.1)
