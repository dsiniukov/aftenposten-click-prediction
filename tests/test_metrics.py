"""Cross-checks of the stratified AUC and the paired article bootstrap against independent computations with known
answers; interpretation cases (section 10); protocol test 10 (prior correction and refused training weights)."""
import itertools

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from apc.bootstrap import CONTRASTS, interpret, paired_cluster_bootstrap
from apc.metrics import SAUCEngine, per_stratum, population_metrics, prior_correct, sauc


def brute_sauc(y, p, s, w=None):
    """O(n^2) definition: pairs only within a stratum, pair weight w_i * w_j, ties 1/2."""
    w = np.ones(len(y)) if w is None else w
    num = den = 0.0
    for i, j in itertools.product(range(len(y)), repeat=2):
        if s[i] != s[j] or y[i] != 1 or y[j] != 0:
            continue
        ww = w[i] * w[j]
        den += ww
        num += ww * (1.0 if p[i] > p[j] else 0.5 if p[i] == p[j] else 0.0)
    return num / den if den else float("nan")


# ---------------------------------------------------------------------------------------------------------------
# Stratified AUC
# ---------------------------------------------------------------------------------------------------------------

def test_sauc_hand_examples():
    # one stratum: pairs (0.9,0.1)=1, (0.9,0.4)=1, (0.4,0.1)=1, (0.4,0.4)=1/2 -> 3.5/4
    assert sauc([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.4], [0, 0, 0, 0]) == pytest.approx(0.875)
    # two strata: A has 1 correct pair of 1, B has 1 correct of 2 -> 2/3; the pooled AUC would be different
    y, p, s = [1, 0, 1, 0, 0], [0.2, 0.1, 0.9, 0.95, 0.3], [0, 0, 1, 1, 1]
    assert sauc(y, p, s) == pytest.approx(2 / 3)
    assert roc_auc_score(y, p) != pytest.approx(2 / 3)
    # a one-class stratum contributes no pairs
    assert sauc([1, 0, 1, 1], [0.7, 0.2, 0.1, 0.05], [0, 0, 1, 1]) == pytest.approx(1.0)
    # weights: pair weight w_i w_j. Positive 0.9 (w=2) beats negative 0.5 (w=3); positive 0.3 (w=1) loses -> 6/9
    assert sauc([1, 1, 0], [0.9, 0.3, 0.5], [0, 0, 0], [2.0, 1.0, 3.0]) == pytest.approx(6 / 9)
    # no pairs at all
    assert np.isnan(sauc([1, 1], [0.1, 0.2], [0, 1]))


def test_sauc_matches_sklearn_single_stratum():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = rng.integers(20, 300)
        y = rng.integers(0, 2, n)
        p = np.round(rng.random(n), 1)              # many ties
        w = rng.choice([1.0, 20.0], n)
        assert sauc(y, p, np.zeros(n)) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
        assert sauc(y, p, np.zeros(n), w) == pytest.approx(roc_auc_score(y, p, sample_weight=w), abs=1e-12)


def test_sauc_matches_brute_force_and_engine():
    rng = np.random.default_rng(1)
    for _ in range(15):
        n = int(rng.integers(10, 60))
        y = rng.integers(0, 2, n)
        p = np.round(rng.random(n), 1)
        s = rng.integers(0, 3, n)
        w = rng.integers(0, 4, n).astype(float)
        ref = brute_sauc(y, p, s, w)
        assert sauc(y, p, s, w) == pytest.approx(ref, abs=1e-12)
        assert SAUCEngine(y, p, s)(w) == pytest.approx(ref, abs=1e-12)
        # integer weights are the same as duplicating rows
        rep = np.repeat(np.arange(n), w.astype(int))
        assert sauc(y[rep], p[rep], s[rep]) == pytest.approx(ref, abs=1e-12)
        # pair weights of per_stratum sum to 1 and recombine to sAUC
        rows = [r for r in per_stratum(y, p, s, w) if r["pairs"] > 0]
        assert sum(r["pair_weight"] for r in rows) == pytest.approx(1.0)
        assert sum(r["pair_weight"] * r["auc"] for r in rows) == pytest.approx(ref, abs=1e-12)


def test_sauc_invariant_to_monotone_transform_and_row_order():
    rng = np.random.default_rng(2)
    n = 500
    y, p, s = rng.integers(0, 2, n), rng.random(n), rng.integers(0, 6, n)
    perm = rng.permutation(n)
    assert sauc(y, p, s) == pytest.approx(sauc(y, np.log(p / (1 - p)), s))
    assert sauc(y, p, s) == pytest.approx(sauc(y[perm], p[perm], s[perm]))


# ---------------------------------------------------------------------------------------------------------------
# Paired article-cluster bootstrap
# ---------------------------------------------------------------------------------------------------------------

def _toy(seed=3, n_art=40):
    rng = np.random.default_rng(seed)
    art = np.repeat(np.arange(n_art), rng.integers(3, 9, n_art))
    n = len(art)
    stratum = rng.integers(0, 3, n)
    y = (rng.random(n) < 0.35).astype(int)
    signal = y + rng.normal(0, 1.2, n)
    preds = {"Dm": signal + rng.normal(0, 0.8, n), "Dc": signal + rng.normal(0, 0.5, n),
             "Dc_sh": [signal + rng.normal(0, 0.8, n) for _ in range(2)]}
    return preds, y, stratum, art


def test_bootstrap_matches_independent_implementation():
    preds, y, stratum, art = _toy()
    seen = np.isin(art, np.arange(0, 40, 2))
    slices = {"all": np.ones(len(y), bool), "seen": seen}
    contrasts = {"cos": ("Dc", "Dm"), "cos_swap": ("Dc", "Dc_sh")}
    B, seed = 150, 20181102
    out = paired_cluster_bootstrap(preds, y, stratum, art, slices, B, seed, contrasts)

    # independent re-implementation of protocol 9.1 with the brute-force O(n^2) sAUC
    arts, row_art = np.unique(art, return_inverse=True)
    rng = np.random.default_rng(seed)

    def auc(arm, m, w):
        p = preds[arm]
        ps = p if isinstance(p, list) else [p]
        return float(np.mean([brute_sauc(y[m], q[m], stratum[m], w[m]) for q in ps]))

    def contrast_vals(w):
        res = {}
        for name, m in slices.items():
            a = {k: auc(k, m, w) for k in preds}
            res[f"cos|{name}"] = a["Dc"] - a["Dm"]
            res[f"cos_swap|{name}"] = a["Dc"] - a["Dc_sh"]
        return res

    point = contrast_vals(np.ones(len(y)))
    reps = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, len(arts), len(arts)), minlength=len(arts))
        reps.append(contrast_vals(mult[row_art].astype(float)))
    for key in point:
        v = np.array([r[key] for r in reps])
        got = out[key]
        assert got["estimate"] == pytest.approx(point[key], abs=1e-12)
        assert got["ci_low"] == pytest.approx(np.percentile(v, 2.5), abs=1e-12)
        assert got["ci_high"] == pytest.approx(np.percentile(v, 97.5), abs=1e-12)
        assert got["se"] == pytest.approx(np.std(v, ddof=1), abs=1e-12)
        assert got["share_le_0"] == pytest.approx(np.mean(v <= 0))
        assert got["dropped"] == 0 and got["B"] == B and got["seed"] == seed


def test_bootstrap_known_answers():
    preds, y, stratum, art = _toy(seed=5)
    n = len(y)
    perfect = y.astype(float)
    const = np.full(n, 0.3)
    p = {"Dc": perfect, "Dm": const, "D": preds["Dm"], "C": preds["Dm"].copy()}
    out = paired_cluster_bootstrap(p, y, stratum, art, {"all": np.ones(n, bool)}, 200, 7,
                                   {"cos": ("Dc", "Dm"), "pers": ("D", "C")})
    # perfect ranking vs constant: +0.5 in every replicate
    c = out["cos|all"]
    assert c["estimate"] == pytest.approx(0.5) and c["ci_low"] == pytest.approx(0.5) and c["ci_high"] == pytest.approx(0.5)
    assert c["se"] == pytest.approx(0.0, abs=1e-15) and c["share_le_0"] == 0.0
    # identical arms: exactly zero
    z = out["pers|all"]
    assert z["estimate"] == 0.0 and z["ci_low"] == 0.0 and z["ci_high"] == 0.0 and z["share_le_0"] == 1.0
    assert out["auc:Dc|all"]["estimate"] == pytest.approx(1.0)


def test_bootstrap_drops_replicates_without_pairs():
    # a slice with only two articles: one all-positive, one all-negative; replicates that draw the same article twice
    # have no pairs in that slice and are dropped for that slice only
    y = np.array([1, 1, 0, 0, 1, 0])
    art = np.array([0, 0, 1, 1, 2, 2])
    stratum = np.zeros(6, int)
    p = {"Dc": np.array([0.9, 0.8, 0.1, 0.2, 0.6, 0.4]), "Dm": np.array([0.5, 0.4, 0.3, 0.6, 0.2, 0.1])}
    slices = {"all": np.ones(6, bool), "small": art < 2}
    out = paired_cluster_bootstrap(p, y, stratum, art, slices, 300, 11, {"cos": ("Dc", "Dm")})
    rng = np.random.default_rng(11)
    dropped = 0
    for _ in range(300):
        mult = np.bincount(rng.integers(0, 3, 3), minlength=3)
        if mult[0] == 0 or mult[1] == 0:
            dropped += 1
    assert out["cos|small"]["dropped"] == dropped > 0
    assert out["cos|all"]["dropped"] < dropped


def test_contrast_table_matches_protocol():
    assert CONTRASTS["cos"] == ("Dc", "Dm") and CONTRASTS["pers"] == ("D", "C")
    assert CONTRASTS["cos_swap"] == ("Dc", "Dc_sh") and CONTRASTS["swap"] == ("D", "Dsh")


# ---------------------------------------------------------------------------------------------------------------
# Interpretation (section 10): seven exhaustive, mutually exclusive cases
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("L,U,case", [
    (0.006, 0.02, "gain above the research threshold"),
    (0.001, 0.02, "gain; whether it reaches the research threshold is unresolved"),
    (0.005, 0.02, "gain; whether it reaches the research threshold is unresolved"),   # L = delta_min
    (0.001, 0.004, "gain below the research threshold"),
    (0.001, 0.005, "gain below the research threshold"),                           # U = delta_min
    (-0.004, 0.004, "no gain at the research threshold"),
    (0.0, 0.004, "no gain at the research threshold"),                             # L = 0
    (-0.005, 0.004, "inconclusive at this sample size"),                           # L = -delta_min
    (-0.004, 0.005, "inconclusive at this sample size"),                           # U = delta_min
    (-0.02, 0.03, "inconclusive at this sample size"),
    (-0.004, -0.001, "small loss below the research threshold; no benefit"),
    (-0.005, -0.001, "worsens discrimination (negative result)"),
    (-0.03, -0.01, "worsens discrimination (negative result)"),
])
def test_interpretation_cases(L, U, case):
    assert interpret(L, U, 0.005) == case


def test_interpretation_exhaustive_grid():
    grid = np.round(np.arange(-0.02, 0.0201, 0.001), 6)
    seen = set()
    for L in grid:
        for U in grid[grid >= L]:
            seen.add(interpret(float(L), float(U), 0.005))
    assert len(seen) == 7


# ---------------------------------------------------------------------------------------------------------------
# Test 10: prior correction
# ---------------------------------------------------------------------------------------------------------------

def test_10_prior_correction_recovers_population_probability(scfg):
    from apc.models import fit_lr
    rng = np.random.default_rng(10)
    n = 600_000
    x = rng.normal(0, 1, n)
    a, b = -3.0, 1.2
    p_true = 1 / (1 + np.exp(-(a + b * x)))
    y = (rng.random(n) < p_true).astype(int)
    keep = (y == 1) | (rng.random(n) < 0.05)          # 5 % independent negative retention
    m, _ = fit_lr(x[keep, None], y[keep], 1e6, scfg)
    grid = np.linspace(-2, 2, 41)
    p_s = m.predict_proba(grid[:, None])[:, 1]
    p_hat = prior_correct(p_s, 0.05)
    p_ref = 1 / (1 + np.exp(-(a + b * grid)))
    assert np.max(np.abs(p_hat - p_ref) / p_ref) < 0.08
    # without the correction the sample-scale probability is far off
    assert np.max(np.abs(p_s - p_ref) / p_ref) > 3


def test_10_training_refuses_weights(scfg):
    from apc.models import fit_hgb, fit_lr, train_mlp
    X = np.random.default_rng(0).normal(size=(50, 2))
    y = np.arange(50) % 2
    with pytest.raises(ValueError):
        fit_lr(X, y, 1.0, scfg, sample_weight=np.ones(50))
    with pytest.raises(ValueError):
        fit_lr(X, y, 1.0, scfg, class_weight="balanced")
    with pytest.raises(ValueError):
        fit_hgb(X, y, np.zeros(2, bool), {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 5}, 5, scfg,
                sample_weight=np.ones(50))
    with pytest.raises(ValueError):
        train_mlp(X, y, {"hidden": (4,), "learning_rate": 1e-3, "dropout": 0.0}, 101, 1, scfg,
                  class_weight={0: 1, 1: 20})


def test_population_metrics_on_calibrated_scores():
    rng = np.random.default_rng(12)
    n = 400_000
    x = rng.normal(0, 1, n)
    p_true = 1 / (1 + np.exp(-(-3.0 + x)))
    y = (rng.random(n) < p_true).astype(int)
    pop_rate = y.mean()
    keep = (y == 1) | (rng.random(n) < 0.05)
    y, x, p_true = y[keep], x[keep], p_true[keep]
    omega = np.where(y == 1, 1.0, 20.0)
    # sample-scale scores that the prior correction maps back exactly to p_true
    z = np.log(p_true / (1 - p_true)) + np.log(20.0)
    p_s = 1 / (1 + np.exp(-z))
    pm = population_metrics(y, p_s, np.zeros(len(y), int), omega, 0.05)
    assert pm["calibration_intercept"] == pytest.approx(0.0, abs=0.05)
    assert pm["calibration_slope"] == pytest.approx(1.0, abs=0.03)
    assert pm["base_rate_population"] == pytest.approx(pop_rate, rel=0.03)
    for r in pm["reliability"]:
        assert r["mean_pred"] == pytest.approx(r["obs_rate"], abs=0.02)
