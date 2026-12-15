"""Tests for the estimators and allocation code.  Run: python -m pytest tests -q"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import allocation_methods as AM  # noqa: E402
import gradient_estimator as GE  # noqa: E402
import variance_estimators as VE  # noqa: E402
from verify_rewards import score_response  # noqa: E402


@pytest.fixture(scope="module")
def ns():
    return AM.nb()  # also runs the notebook's own asserts


def finite_softmax_model():
    emb = np.array([[1., 0.], [0., 1.], [-1., -1.], [0.5, 2.]])
    logits = emb @ np.array([0.2, -0.4])
    probs = np.exp(logits - logits.max()); probs /= probs.sum()
    rewards = np.array([0., 1., 1., 0.])
    scores = emb - probs @ emb
    p = probs @ rewards
    d = (probs[:, None] * rewards[:, None] * scores).sum(0)
    EQ = probs @ (scores ** 2).sum(1)
    psi = probs @ ((rewards - p) ** 2 * (scores ** 2).sum(1)) - d @ d
    kappa = p * (1 - p) * EQ + d @ d
    return probs, rewards, scores, psi, kappa


def test_loo_matches_notebook(ns):
    rng = np.random.default_rng(0)
    for G in (2, 3, 5):
        r = rng.integers(0, 2, G).astype(float); S = rng.normal(size=(G, 4))
        assert np.allclose(GE.loo_direct(r, S), ns["loo_direct"](r, S))
        assert np.allclose(GE.loo_direct(r, S), ns["pair_direct"](r, S))


def test_within_variance_matches_notebook(ns):
    assert np.allclose(AM.within_variance(0.3, 0.7, np.arange(2, 9)), ns["within_variance"](0.3, 0.7, np.arange(2, 9)))


def test_prop31_exact_enumeration():
    probs, rewards, scores, psi, kappa = finite_softmax_model()
    d = (probs[:, None] * rewards[:, None] * scores).sum(0)
    for G in (2, 3, 4):
        mse = 0.; mean = 0.
        for seq in itertools.product(range(4), repeat=G):
            idx = np.array(seq); w = np.prod(probs[idx])
            est = GE.loo_direct(rewards[idx], scores[idx])
            mean = mean + w * est; mse += w * np.sum((est - d) ** 2)
        assert np.allclose(mean, d, atol=1e-12)
        assert np.isclose(mse, AM.within_variance(psi, kappa, G), atol=1e-12)


def test_unbiased_coefficients_exact_expectation():
    """Exact expectation over all n-tuples of the U-statistics equals psi, kappa."""
    probs, rewards, scores, psi, kappa = finite_softmax_model()
    n = 4
    E = np.zeros(2)
    for seq in itertools.product(range(4), repeat=n):
        idx = np.array(seq); w = np.prod(probs[idx])
        c = VE.unbiased_coefficients(rewards[idx], VE.gram(scores[idx]))
        E += w * np.array([c["psi"], c["kappa"]])
    assert np.allclose(E, [psi, kappa], atol=1e-12)


def test_bernoulli_coefficients_match_notebook(ns):
    """U-statistics on a large Bernoulli sample are close to binary_moments from the notebook."""
    rng = np.random.default_rng(1)
    p, a = 0.3, np.array([2., -1.])
    r = rng.binomial(1, p, 4000).astype(float)
    S = (r - p)[:, None] * a
    c = VE.unbiased_coefficients(r, VE.gram(S))
    _, psi, kappa = ns["binary_moments"](p, a)
    assert abs(c["psi"] - psi) < 0.05 * kappa + 0.01 and abs(c["kappa"] - kappa) < 0.05 * kappa


def test_plugin_all_failure_zero():
    S = np.random.default_rng(0).normal(size=(4, 3))
    c = VE.plugin_coefficients(np.zeros(4), VE.gram(S))
    assert c["psi"] == 0 and c["kappa"] == 0
    c2 = VE.improved_coefficients(np.zeros(4), VE.gram(S), Qbar_batch=1.0)
    assert c2["psi"] > 0 and c2["kappa"] > 0


def test_greedy_matches_notebook_and_bruteforce(ns):
    rng = np.random.default_rng(3)
    for _ in range(20):
        psi, kappa = rng.random(4), rng.random(4)
        budget = 14
        mine = AM.allocate_greedy(psi, kappa, budget, cap=6, fair=False)[0]
        theirs = ns["allocate_integer"](psi, kappa, budget, cap=6)[0]
        assert np.array_equal(mine, theirs)
        fair = AM.allocate_greedy(psi, kappa, budget, cap=6, rng=rng)[0]
        best = min(AM.conditional_loss(np.array(g), psi, kappa)
                   for g in itertools.product(range(2, 7), repeat=4) if sum(g) == budget)
        assert np.isclose(AM.conditional_loss(fair, psi, kappa), best)


def test_greedy_floor_cap_budget():
    rng = np.random.default_rng(4)
    for floor, cap in [(2, 8), (3, 16), (4, 32)]:
        psi, kappa = rng.random((5, 16)), rng.random((5, 16))
        budget = 16 * floor + 20
        c = AM.allocate_greedy(psi, kappa, budget, floor=floor, cap=cap, rng=rng)
        assert AM.check_allocation(c, budget, floor, cap)
    with pytest.raises(ValueError):
        AM.allocate_greedy(np.ones(16), np.ones(16), 48, floor=4)


def test_fair_ties_spread_evenly():
    """With all gains tied the notebook greedy fills the first prompts, the fair one spreads out."""
    z = np.zeros(16)
    orig = AM.allocate_greedy(z, z, 112, fair=False)[0]
    fair = AM.allocate_greedy(z, z, 112, rng=np.random.default_rng(0))[0]
    assert orig[0] == 16 and orig[-1] == 2
    assert fair.max() - fair.min() <= 1


def test_restricted_dp_and_threshold(ns):
    p = np.array([0.0, 0.5, 0.3, 1.0] * 4)
    c = AM.threshold_allocation(p, 64)[0]
    assert c.sum() == 64 and set(c) <= {2, 4, 8}
    assert AM.restricted_feasible(16, 112) and not AM.restricted_feasible(16, 113)


def test_uniform_allocation():
    c = AM.uniform_allocation(16, 100, np.random.default_rng(0))
    assert c.sum() == 100 and c.max() - c.min() <= 1


def test_disjoint_variance_unbiased():
    rng = np.random.default_rng(5)
    probs, rewards, scores, psi, kappa = finite_softmax_model()
    est = []
    for _ in range(3000):
        idx = rng.choice(4, 32, p=probs)
        est.append(GE.disjoint_variance(rewards[idx], scores[idx], 4, rng, n_perm=1))
    se = np.std(est) / np.sqrt(len(est))
    assert abs(np.mean(est) - AM.within_variance(psi, kappa, 4)) < 4 * se


def test_verifier():
    assert score_response("thus \\boxed{1,234.0}", "#### 1234")["reward"] == 1
    assert score_response("thus \\boxed{12}", "#### 13")["reward"] == 0
