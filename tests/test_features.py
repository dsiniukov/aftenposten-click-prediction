"""Protocol tests 1 (future-information invariance), 2 (popularity arithmetic), 6 (time zone), 7 (history correction)
and 8 (swap donors)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from apc.config import with_overrides
from apc.data import COLUMNS, Table
from apc.features import (FeatureStore, Frozen, Prep, cosine, donor_maps, frozen_constants, hist_n,
                          logit, popularity, profile_digest)
from apc.splits import fit_rows, fold_specs
from helpers import (assert_same_inputs, build, differing_uids, locate as _locate, profile, rebuild,
                     rows_to_table)

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------------------
# Shared: every input of a row, from the production feature code
# ---------------------------------------------------------------------------------------------------------------

def _raw_cols(tab):
    return {k: tab.cols[k].copy() for k in COLUMNS + ["uid"]}


def _append(cols, src_cols, src_idx, t, y, uid0):
    for k in cols:
        add = src_cols[k][src_idx].copy()
        cols[k] = np.concatenate([cols[k], add])
    n_add = len(src_idx)
    cols["t"][-n_add:] = t
    cols["y"][-n_add:] = y
    cols["uid"][-n_add:] = uid0 + np.arange(n_add)
    return cols


# ---------------------------------------------------------------------------------------------------------------
# Test 1: future-information invariance
# ---------------------------------------------------------------------------------------------------------------

def _edge_table(tab, cfg, tau):
    """Base table plus edge rows of one busy article at tau-301, tau-300 (positive), tau (three rows in the same
    second, one positive) and tau+1 (positive control)."""
    blk = tab["block"]

    pend_blocks = [b for b in range(15) if cfg.clock.closing_of_block(b) >= tau and cfg.clock.start(b) < tau - 300]
    cand = np.isin(blk, pend_blocks) & (tab["has_older"] == 1)
    arts, counts = np.unique(tab["article"][cand], return_counts=True)
    a = int(arts[np.argmax(counts)])
    src = np.flatnonzero((tab["article"] == a) & (tab["has_older"] == 1))[:6]
    assert len(src) >= 6, "synthetic table too small for the edge rows"
    cols = _raw_cols(tab)
    uid0 = int(tab["uid"].max()) + 1
    times = [tau - 301, tau - 300, tau, tau, tau, tau + 1]
    labels = [0, 1, 0, 1, 0, 0]
    cols = _append(cols, cols, src, np.array(times), np.array(labels), uid0)
    out = rebuild(Table(cols), cfg)
    edge = {"pos_at_tau_minus_300": uid0 + 1}
    return out, a, edge


def _perturb(tab, cfg, tau, rng, force_flip=(), force_delete=()):
    """Change only what is not available before any row with t <= tau: (a) flip labels of, delete and add rows with
    t_j >= tau - 300; (b) among rows with t_j < tau - 300 and A_j >= tau, delete and add negatives."""
    t, y, A = tab["t"], tab["y"], tab["A"]
    fut = np.flatnonzero(t >= tau - 300)
    pend_neg = np.flatnonzero((t < tau - 300) & (A >= tau) & (y == 0))
    cols = _raw_cols(tab)
    uid_pos = {int(u): i for i, u in enumerate(tab["uid"])}
    flip = rng.choice(fut, size=max(1, len(fut) // 4), replace=False)
    flip = np.union1d(flip, [uid_pos[u] for u in force_flip]).astype(np.int64)
    assert np.all(t[flip] >= tau - 300)
    cols["y"][flip] = 1 - cols["y"][flip]
    keep = np.ones(tab.n, dtype=bool)
    keep[rng.choice(fut, size=max(1, len(fut) // 5), replace=False)] = False
    keep[rng.choice(pend_neg, size=max(1, len(pend_neg) // 3), replace=False)] = False
    fd = np.array([uid_pos[u] for u in force_delete], dtype=np.int64)
    assert np.all(np.isin(fd, pend_neg))
    keep[fd] = False
    uid0 = int(tab["uid"].max()) + 1
    src_all = _raw_cols(tab)
    cols = {k: v[keep] for k, v in cols.items()}
    # (a) added rows at or after tau - 300 (copies of rows of the same articles, random labels)
    n_fut = max(5, len(fut) // 5)
    src = rng.choice(np.flatnonzero(t >= tau - 7200), size=n_fut)
    t_new = rng.integers(tau - 300, tau + 7200, n_fut)
    cols = _append(cols, src_all, src, t_new, rng.integers(0, 2, n_fut), uid0)
    # (b) added negatives in the not-yet-closed batches before tau - 300
    lo = min(int(cfg.clock.start(b)) for b in range(15) if cfg.clock.closing_of_block(b) >= tau)
    if lo < tau - 300:
        n_b = max(5, len(pend_neg) // 3)
        src = rng.choice(np.flatnonzero((t >= lo - 7200) & (t < tau)), size=n_b)
        cols = _append(cols, src_all, src, rng.integers(lo, tau - 300, n_b), np.zeros(n_b, dtype=np.int64),
                       uid0 + n_fut)
    return rebuild(Table(cols), cfg)


@pytest.mark.parametrize("tau_kind", ["closing_time", "mid_block"])
def test_01_future_information_invariance(scfg, synth, tau_kind):
    cfg = scfg
    base = synth[0]
    clk = cfg.clock
    tau = clk.closing_of_block(7) if tau_kind == "closing_time" else clk.start(5) + 3333
    tab, a, edge = _edge_table(base, cfg, tau)
    frozen = frozen_constants(tab, cfg)          # held fixed as parameters
    s0 = build(tab, cfg, frozen)
    rng = np.random.default_rng(3 if tau_kind == "closing_time" else 4)
    pend_a = np.flatnonzero((tab["t"] < tau - 300) & (tab["A"] >= tau) & (tab["y"] == 0) & (tab["article"] == a))
    assert len(pend_a) >= 2
    for trial in range(3):
        # always: flip the positive at exactly tau - 300 and delete one pending negative of the edited article
        tab2 = _perturb(tab, cfg, tau, rng, force_flip=[edge["pos_at_tau_minus_300"]],
                        force_delete=[int(tab["uid"][pend_a[trial % len(pend_a)]])])
        s2 = build(tab2, cfg, frozen)
        common = np.intersect1d(tab["uid"][tab["t"] <= tau], tab2["uid"])
        assert len(common) > 100
        # rows in the same second as tau and at exactly tau - 300 are among the compared rows
        assert np.sum(tab["t"][_locate(tab, common)] == tau) >= 1
        assert_same_inputs(s0, s2, common, f"{tau_kind} trial {trial}")
        # positive control: some later row of the edited article sees the deletions (exposure or donor pool)
        later = np.intersect1d(tab["uid"][(tab["t"] > tau) & (tab["article"] == a)], tab2["uid"])
        changed = differing_uids(s0, s2, later, ["pop:pop_cb_imp_sum", "donor:window_pool", "pop:pop_clk_count"])
        assert len(changed) > 0, "perturbation never reached any later row: the test would not detect leakage"


# ---------------------------------------------------------------------------------------------------------------
# Test 2: popularity arithmetic
# ---------------------------------------------------------------------------------------------------------------

def test_02_popularity_arithmetic(cfg):
    clk = cfg.clock
    T0 = clk.t0
    t = clk.start(6) + 4000
    a = {"published": T0 - 86400}
    b = {"published": T0 - 80000}
    rows = [
        # article a, block 4 (used only by the row at start(6)+300)
        a | {"t": clk.start(4) + 100, "y": 1}, a | {"t": clk.start(4) + 200, "y": 0},
        # article a, block 5: three negatives (omega 20), two positives
        a | {"t": clk.start(5) + 10, "y": 0}, a | {"t": clk.start(5) + 20, "y": 0}, a | {"t": clk.start(5) + 30, "y": 0},
        a | {"t": clk.start(5) + 40, "y": 1}, a | {"t": clk.start(5) + 7000, "y": 1},
        # article a, block 6 positives around the window edges, one negative
        a | {"t": t - 3901, "y": 1}, a | {"t": t - 3900, "y": 1}, a | {"t": t - 1000, "y": 1},
        a | {"t": t - 301, "y": 1}, a | {"t": t - 300, "y": 1}, a | {"t": t - 500, "y": 0},
        # scored rows of article a
        a | {"t": t, "y": 0, "uid": 100}, a | {"t": clk.start(6) + 300, "y": 0, "uid": 101},
        a | {"t": clk.start(6) + 301, "y": 0, "uid": 102},
        # article b: one positive in the window, nothing closed
        b | {"t": t - 1000, "y": 1}, b | {"t": t, "y": 0, "uid": 200},
    ]
    tab = rows_to_table(rows, cfg)
    fr = Frozen(p_bar=0.04, tercile_cuts=(2.0, 5.0))
    pop = popularity(tab, cfg, fr)
    m = float(cfg["features"]["prior_strength"])
    at = {int(u): i for i, u in enumerate(tab["uid"])}

    def check(uid, clk_count, imp, ysum, closed):
        i = at[uid]
        assert pop["pop_clk_count"][i] == clk_count, uid
        assert pop["pop_cb_imp_sum"][i] == pytest.approx(imp)
        assert pop["pop_cb_y_sum"][i] == pytest.approx(ysum)
        assert pop["pop_cb_ctr"][i] == pytest.approx(float(logit((ysum + m * 0.04) / (imp + m))))
        assert pop["pop_cb_empty"][i] == int(imp == 0)
        assert pop["closed_block"][i] == closed

    # t-3900 and t-301 and t-1000 count; t-3901 (before t-300-W) and t-300 (not strictly before t-300) do not
    check(100, 3, 3 * 20 + 2, 2, 5)
    # batch 5 closes at start(6)+300: a row in that second still sees only batch 4
    check(101, 1, 20 + 1, 1, 4)
    check(102, 1, 3 * 20 + 2, 2, 5)
    check(200, 1, 0, 0, 5)
    # the FeatureStore applies the protocol transformations to exactly these values
    st = FeatureStore(tab, cfg, fr)
    i = at[100]
    assert st.cols["pop_clk"][i] == pytest.approx(np.log1p(3))
    assert st.cols["pop_cb_imp"][i] == pytest.approx(np.log1p(62))
    assert st.cols["pop_cb_empty"][at[200]] == 1.0
    # window W is a parameter: with W = 1800 only t-1000 and t-301 remain
    assert popularity(tab, cfg, fr, window=1800)["pop_clk_count"][i] == 2


# ---------------------------------------------------------------------------------------------------------------
# Test 6: time-zone independence
# ---------------------------------------------------------------------------------------------------------------

_TZ_SCRIPT = r"""
import hashlib, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
from apc.config import load_config
from apc.features import FeatureStore, Prep, donor_maps, frozen_constants
from apc.splits import fit_rows, fold_specs, window_specs
from helpers import small_config, synthetic_table
cfg = small_config(load_config())
tab, _, _ = synthetic_table(cfg, seed=5)
fr = frozen_constants(tab, cfg)
st = FeatureStore(tab, cfg, fr, donor_maps(tab, cfg, fr))
h = hashlib.sha256()
h.update(repr([(f["origin"], w["origin"]) for f, w in zip(fold_specs(cfg), window_specs(cfg))]).encode())
FIT = fit_rows(tab, cfg, fold_specs(cfg)[0]["origin"])
ALL = np.arange(tab.n)
for arm, rep in [("S", None), ("A", None), ("B", None), ("C", None), ("Dm", None), ("Dc", None), ("D", None),
                 ("Dc_sh", 1), ("Dsh", 2)]:
    for kind in ("linear", "tree"):
        p = Prep(cfg, arm, kind).fit(st, FIT, rep)
        h.update(p.params_hash().encode())
        h.update(np.ascontiguousarray(p.transform(st, ALL, rep)).tobytes())
print(time.tzname[0], h.hexdigest())
"""


def test_06_time_zone_independence():
    out = {}
    for tz in ("UTC", "Asia/Tokyo"):
        env = dict(os.environ, TZ=tz, PYTHONPATH=str(REPO / "src"))
        r = subprocess.run([sys.executable, "-c", _TZ_SCRIPT, str(REPO / "tests")], env=env, capture_output=True,
                           text=True, check=True)
        out[tz] = r.stdout.split()
    assert out["UTC"][0] != out["Asia/Tokyo"][0], "TZ was not applied in the child process"
    assert out["UTC"][1] == out["Asia/Tokyo"][1]


# ---------------------------------------------------------------------------------------------------------------
# Test 7: history correction
# ---------------------------------------------------------------------------------------------------------------

def _check_hist(tab, cfg):
    hn = hist_n(tab, cfg)
    assert np.all(hn >= 0)
    assert np.all(hn[tab["has_click"] == 0] == 0)
    prof = (tab["has_older"] == 1) | (tab["has_recent"] == 1)
    assert np.all(hn[prof] >= 1)


def test_07_history_correction_synthetic(scfg, synth):
    _check_hist(synth[0], scfg)


def test_07_history_correction_hand_rows(cfg):
    clk = cfg.clock
    t = clk.start(3)
    H3 = int(cfg["data"]["history_split_seconds"])
    rows = [
        {"t": t, "history_length": 2},                                                     # no history: 2 phantom
        {"t": t, "last_click": t - 10, "first_click": t - 10, "history_length": 2},        # one recent click
        {"t": t, "last_click": t - H3 - 5, "first_click": t - H3 - 9, "history_length": 2},  # one older click
        {"t": t, "last_click": t - 10, "first_click": t - H3 - 9, "history_length": 4},    # both buckets
        {"t": t, "last_click": t - H3, "first_click": t - H3, "history_length": 2},        # exactly H/3: both tokens
    ]
    tab = rows_to_table(rows, cfg)
    assert list(hist_n(tab, cfg)) == [0, 1, 1, 2, 0]


@pytest.mark.realdata
def test_07_history_correction_real(cfg, real_dataset):
    _check_hist(real_dataset.table, cfg)


# ---------------------------------------------------------------------------------------------------------------
# Test 8: swap donors
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def swap_store(scfg, synth):
    tab = synth[0]
    fr = frozen_constants(tab, scfg)
    return build(tab, scfg, fr), fr


def test_08_donor_map_deterministic(scfg, synth, swap_store):
    store, fr = swap_store
    tab = synth[0]
    again = donor_maps(tab, scfg, fr)
    np.testing.assert_array_equal(again.donor, store.donors.donor)
    other = donor_maps(tab, with_overrides(scfg, swap=dict(scfg["swap"], seed=1)), fr)
    assert np.any(other.donor != store.donors.donor)


def test_08_donor_pair_properties(scfg, synth, swap_store):
    store, fr = swap_store
    tab, d = synth[0], store.donors
    clk = scfg.clock
    c = clk.last_closed_block(tab["t"])
    pattern = tab["has_older"] * 2 + tab["has_recent"]
    pdig = profile_digest(tab)
    real = np.flatnonzero(d.real_donor)
    assert len(real) > 100
    ys = set()
    for ri in range(len(d.reps)):
        j = d.donor[ri, real]
        i = real
        assert np.all(tab["article"][j] == tab["article"][i])
        assert np.all(tab["A"][j] < tab["t"][i])
        win = ~d.extended[i]
        assert np.all(tab["block"][j][win] == c[i][win])
        assert np.all(tab["block"][j][~win] <= c[i][~win])
        assert np.all(d.window_pool[i][~win] == 0)
        assert np.all(pattern[j] == pattern[i])
        assert np.all(tab["first_click"][j] != tab["first_click"][i])
        assert np.all((pdig[j] != pdig[i]).any(1))
        ys |= set(np.unique(tab["y"][j]).tolist())
        # rows without a donor and rows without a profile keep their own profile
        none = np.flatnonzero(~d.real_donor)
        assert np.all(d.donor[ri, none] == none)
    assert ys == {0, 1}, "positives and negatives both occur as donors"
    assert not np.any(d.real_donor & ~d.recipient)


def test_08_cosines_use_recipient_article_and_same_map(scfg, synth, swap_store):
    store, _ = swap_store
    tab, d = synth[0], store.donors
    for r in d.reps:
        j = d.donor[d.rep_index(r)]
        exp_o = cosine(tab["art_vec"], tab["older_vec"][j], tab["has_older"])
        exp_r = cosine(tab["art_vec"], tab["recent_vec"][j], tab["has_recent"])
        np.testing.assert_array_equal(store.swappable("cos_older", r), exp_o)
        np.testing.assert_array_equal(store.swappable("cos_recent", r), exp_r)
    FIT = fit_rows(tab, scfg, fold_specs(scfg)[2]["origin"])
    ALL = np.arange(tab.n)
    for r in d.reps:
        pc = Prep(scfg, "Dc_sh", "linear").fit(store, FIT, r)
        ps = Prep(scfg, "Dsh", "linear").fit(store, FIT, r)
        pd = Prep(scfg, "D", "linear").fit(store, FIT, None)
        Xc, Xs, Xd = (p.transform(store, ALL, rr) for p, rr in ((pc, r), (ps, r), (pd, None)))
        cos_cols_c = [k for k, nm in enumerate(pc.columns) if nm.startswith("cos_")]
        cos_cols_s = [k for k, nm in enumerate(ps.columns) if nm.startswith("cos_")]
        # Dc_sh and Dsh use the same donor map: identical swapped cosine columns
        np.testing.assert_array_equal(Xc[:, cos_cols_c], Xs[:, cos_cols_s])
        # recipient activity, profile shape, context, popularity and article inputs are unchanged by the swap
        same = [k for k, nm in enumerate(ps.columns)
                if not nm.startswith(("cos_", "older_topic", "recent_topic"))]
        assert ps.columns == pd.columns
        np.testing.assert_array_equal(Xs[:, same], Xd[:, same])
        # labels and articles are untouched: donor maps never edit the table
    assert np.array_equal(store.tab["y"], tab["y"]) and np.array_equal(store.tab["article"], tab["article"])


def test_08_draw_frequencies_follow_omega(cfg):
    """One article; donor pool in batch 5 with 2 positives (omega 1) and 3 negatives (omega 20); 2500 recipients in
    batch 6 that share tercile and recency bucket with every donor."""
    clk = cfg.clock
    rng = np.random.default_rng(8)
    rows = []
    for k, y in enumerate([1, 1, 0, 0, 0]):
        t = clk.start(5) + 100 + 50 * k
        rows.append({"t": t, "y": y, "uid": k, "last_click": t - 20000, "first_click": T(cfg) - 1000 * (k + 1),
                     "history_length": 3, "older_vec": profile(rng), "recent_vec": profile(rng)})
    n_rec = 2500
    for i in range(n_rec):
        t = clk.start(6) + 400 + i
        rows.append({"t": t, "y": 0, "uid": 100 + i, "last_click": t - 20000, "first_click": T(cfg) - 900000 - i,
                     "history_length": 3, "older_vec": profile(rng), "recent_vec": profile(rng)})
    tab = rows_to_table(rows, cfg)
    cfg5 = with_overrides(cfg, swap=dict(cfg["swap"], replicates=5))
    d = donor_maps(tab, cfg5, Frozen(p_bar=0.04, tercile_cuts=(2.0, 5.0)))
    rec = np.flatnonzero(tab["uid"] >= 100)
    assert d.real_donor[rec].all() and np.all(d.match_level[rec] == 0) and np.all(d.final_pool[rec] == 5)
    drawn = tab["uid"][d.donor[:, rec]].ravel()
    counts = np.bincount(drawn, minlength=5)[:5]
    expect = np.array([1, 1, 20, 20, 20]) / 62.0 * len(drawn)
    chi2 = float(np.sum((counts - expect) ** 2 / expect))
    assert chi2 < 18.47, (counts, expect)   # chi-square, 4 df, p = 0.001
    assert counts[:2].sum() > 0


def T(cfg):
    return cfg.clock.t0


def test_08_donor_unchanged_by_unavailable_rows(scfg, synth):
    """Adding or deleting rows that are unavailable before t_i leaves row i's drawn donor unchanged (also covered by
    test 1 for every input)."""
    tab = synth[0]
    fr = frozen_constants(tab, scfg)
    d0 = donor_maps(tab, scfg, fr)
    tau = scfg.clock.closing_of_block(9)
    keep = ~((tab["t"] >= tau - 300) & (np.arange(tab.n) % 3 == 0))
    tab2 = rebuild(Table({k: tab.cols[k][keep] for k in COLUMNS + ["uid"]}), scfg)
    d1 = donor_maps(tab2, scfg, fr)
    early = np.flatnonzero((tab["t"] <= tau) & keep)
    pos2 = {int(u): i for i, u in enumerate(tab2["uid"])}
    i2 = np.array([pos2[int(u)] for u in tab["uid"][early]])
    for ri in range(len(d0.reps)):
        np.testing.assert_array_equal(tab["uid"][d0.donor[ri, early]], tab2["uid"][d1.donor[ri, i2]])
