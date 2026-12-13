"""Tests of the exploratory follow-up (synthetic data only): development-only input path, temporal boundaries,
future-event invariance of the follow-up features, fold-local preprocessing, missing profiles, deterministic seeds,
identical scored rows and exclusion of the assessment blocks."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from apc.data import COLUMNS, Table, deduplicate, derive
from apc.features import Prep, frozen_constants
from apc.followup import devdata
from apc import inputs
from apc.followup.devdata import (BoundaryViolation, assert_development_only, cutoff_time, decode_development,
                                  find_cutoff_row, load_development, member_array)
from apc.followup.experiment import Ctx, choose, ianet_grid, load_fcfg
from apc.followup.features import FollowupStore, click_counts, followup_config, std_column_mask
from apc.followup.nets import build_ianet, layout_from_columns, train_net
from apc.splits import fit_rows

PKG = Path(__file__).resolve().parents[1] / "src" / "apc" / "followup"


@pytest.fixture(scope="module")
def fcfg():
    return load_fcfg()


@pytest.fixture(scope="module")
def fullsyn(scfg, synth):
    """Full synthetic table (all 15 blocks) in file order with its derived columns; test-only."""
    return synth[0]


def write_dir(d, tab):
    """An apc-input/1 directory holding `tab` (raw columns, source order) and an empty article snapshot."""
    arts = {"published": np.zeros(0, dtype=np.int64), "updated": np.zeros(0, dtype=np.int64)}
    return inputs.write_inputs(d, {k: tab[k] for k in COLUMNS}, arts, {0: "section0"})


@pytest.fixture(scope="module")
def input_dir(tmp_path_factory, fullsyn):
    return write_dir(tmp_path_factory.mktemp("fx"), fullsyn.raw())


def dev_of(tab, cfg):
    return devdata.from_table(tab, cfg).table


# --------------------------------------------------------------------------------------------------------------
# Restricted input path
# --------------------------------------------------------------------------------------------------------------

def test_member_maps_match_the_full_reader(input_dir):
    full = inputs.read_impressions(input_dir)
    for k in COLUMNS:
        np.testing.assert_array_equal(member_array(input_dir / inputs.IMPRESSIONS, k), full[k])


def test_cutoff_search_reads_only_up_to_the_first_assessment_chunk(fullsyn, scfg):
    cut = cutoff_time(scfg)
    t = fullsyn.raw()["t"]
    k, seen = find_cutoff_row(t, cut, chunk=64)
    assert k == int(np.argmax(t >= cut)) and t[k] >= cut and t[k - 1] < cut
    assert k < seen <= k + 64
    bad = np.array(t)
    i = int(np.flatnonzero(np.diff(bad[:k]) > 0)[0])
    bad[[i, i + 1]] = bad[[i + 1, i]]               # one swapped pair before the cutoff
    with pytest.raises(inputs.InputError):
        find_cutoff_row(bad, cut, chunk=64)


def test_decoder_stops_at_cutoff_and_keeps_boundary_rows_out(input_dir, fullsyn, scfg):
    cut = cutoff_time(scfg)
    dec = decode_development(input_dir / inputs.IMPRESSIONS, cut)
    t_all = fullsyn["t"]
    assert dec.raw.n == int(np.sum(t_all < cut))
    assert int(dec.raw["t"].max()) < cut
    assert dec.stop_record == int(np.argmax(t_all >= cut))
    assert np.sum(t_all == cut) > 0, "synthetic data should place views exactly on the 18:00:00 boundary"
    for k in COLUMNS:
        np.testing.assert_array_equal(dec.raw[k], fullsyn.raw()[k][: dec.raw.n])
    ds = load_development(scfg, data_dir=input_dir, source="synthetic")
    assert ds.raw_rows == dec.raw.n and ds.stop_record == dec.stop_record
    assert_development_only(ds.table, scfg)


def test_decoder_never_reads_past_the_first_assessment_record(tmp_path, fullsyn, scfg):
    """Rows after the cutoff carry values the full reader refuses (labels 7, NaN vectors, bad tags, unsorted view
    times): the development decoder must not touch them, and must return the same development rows."""
    cut = cutoff_time(scfg)
    raw = fullsyn.raw()
    stop = int(np.argmax(raw["t"] >= cut))
    cols = {k: np.array(raw[k]) for k in COLUMNS}
    tail = slice(stop + 1, None)
    cols["y"][tail] = 7
    cols["art_vec"][tail] = np.nan
    cols["tags"][tail] = -9
    cols["t"][tail] = cols["t"][tail][::-1] + 7 * 86400
    d = tmp_path / "bad"
    inputs.write_inputs(d, cols, {"published": np.zeros(0, np.int64), "updated": np.zeros(0, np.int64)},
                        {0: "section0"})
    dec = load_development(scfg, data_dir=d, source="synthetic")
    assert dec.raw_rows == stop and dec.stop_record == stop
    with pytest.raises(inputs.InputError):     # the full reader refuses the same directory
        inputs.read_impressions(d)


def test_boundary_guards(fullsyn, scfg):
    with pytest.raises(BoundaryViolation):
        assert_development_only(fullsyn, scfg)
    dev = dev_of(fullsyn, scfg)
    assert_development_only(dev, scfg)
    assert int(dev["block"].max()) == 8
    assert not np.any(dev["t"] == cutoff_time(scfg))


def test_development_dedup_equals_full_dedup_restricted(fullsyn, scfg):
    raw = fullsyn.raw()
    full, kept, _ = deduplicate(raw)
    cut = cutoff_time(scfg)
    dev, _, _ = deduplicate(raw.take(np.flatnonzero(raw["t"] < cut)))
    m = full["t"] < cut
    for k in COLUMNS:
        np.testing.assert_array_equal(full[k][m], dev[k])


def test_followup_package_never_calls_the_full_loader():
    src = "\n".join(p.read_text() for p in PKG.glob("*.py"))
    assert not re.search(r"load_dataset\s*\(|import[^\n]*\bload_dataset\b", src)
    assert not re.search(r"decode_extract\s*\(|import[^\n]*\bdecode_extract\b", src)
    assert not re.search(r"read_impressions\s*\(|read_table\s*\(|\bvalidate\s*\(", src)
    assert "/decoded/" not in src and '"decoded"' not in src


# --------------------------------------------------------------------------------------------------------------
# Features: future-event invariance and missingness
# --------------------------------------------------------------------------------------------------------------

def _store(tab, cfg, fcfg):
    c = followup_config(cfg, fcfg)
    return FollowupStore(tab, c, frozen_constants(tab, c), fcfg), c


NAMES = ["pop_clk", "pop_cb_imp", "pop_cb_ctr", "pop_cb_empty", "pop_clk10", "pop_clk30", "pop_trend", "ix_older",
         "ix_recent", "cos_older", "cos_recent", "log_recency"]


def test_development_features_equal_on_full_and_restricted_tables(fullsyn, scfg, fcfg):
    full, _ = _store(fullsyn, scfg, fcfg)
    dev_tab = dev_of(fullsyn, scfg)
    dev, _ = _store(dev_tab, scfg, fcfg)
    m = np.flatnonzero(fullsyn["t"] < cutoff_time(scfg))
    for nm in NAMES:
        np.testing.assert_array_equal(np.asarray(full.get(nm))[m], np.asarray(dev.get(nm)), err_msg=nm)


def test_assessment_labels_do_not_move_development_features(fullsyn, scfg, fcfg):
    cols = dict(fullsyn.cols)
    later = fullsyn["block"] >= 9
    cols["y"] = np.where(later, 1 - fullsyn["y"], fullsyn["y"])
    flipped = derive(Table({k: cols[k] for k in COLUMNS + ["uid"]}), scfg)
    a, _ = _store(fullsyn, scfg, fcfg)
    b, _ = _store(flipped, scfg, fcfg)
    m = ~later
    for nm in NAMES:
        np.testing.assert_array_equal(np.asarray(a.get(nm))[m], np.asarray(b.get(nm))[m], err_msg=nm)


def test_click_horizons_use_only_settled_positives(fullsyn, scfg):
    """Flipping labels of rows viewed at or after t_i - 300 never changes row i's 10- and 30-minute counts."""
    rng = np.random.default_rng(3)
    tab = dev_of(fullsyn, scfg)
    for i in rng.choice(tab.n, 25, replace=False):
        base = [click_counts(tab, 300, w)[i] for w in (600, 1800)]
        cols = dict(tab.cols)
        late = (tab["article"] == tab["article"][i]) & (tab["t"] >= tab["t"][i] - 300)
        cols["y"] = np.where(late, 1 - tab["y"], tab["y"])
        t2 = Table(cols)
        assert [click_counts(t2, 300, w)[i] for w in (600, 1800)] == base


def test_trend_definition(fullsyn, scfg, fcfg):
    st, _ = _store(dev_of(fullsyn, scfg), scfg, fcfg)
    n10, n30 = st.extra_counts[600], st.extra_counts[1800]
    assert np.all(n30 >= n10)
    np.testing.assert_allclose(st.cols["pop_trend"], n10 / 10 - (n30 - n10) / 20)


def test_interactions_preserve_missingness(fullsyn, scfg, fcfg):
    tab = dev_of(fullsyn, scfg)
    st, c = _store(tab, scfg, fcfg)
    ho = tab["has_older"].astype(bool)
    assert (~ho).any() and ho.any()
    assert np.isnan(st.cols["ix_older"][~ho]).all()
    assert not np.isnan(st.cols["ix_older"][ho]).any()
    np.testing.assert_allclose(st.cols["ix_older"][ho], (tab["art_vec"] * tab["older_vec"])[ho], rtol=1e-6)
    FIT = fit_rows(tab, c, c.clock.start(6))
    prep = Prep(c, "DPI", "linear").fit(st, FIT)
    X = prep.transform(st, np.flatnonzero(~ho)[:50])
    cols = [j for j, n in enumerate(prep.columns) if n.startswith("ix_older_")]
    assert np.all(X[:, cols] == 0.0)
    tp = Prep(c, "DPI", "tree").fit(st, FIT)
    tree = tp.transform(st, np.flatnonzero(~ho)[:50])
    tcols = [j for j, n in enumerate(tp.columns) if n.startswith("ix_older_")]
    assert len(tcols) == 100 and np.isnan(tree[:, tcols]).all()


def test_d_columns_are_the_registered_ones(scfg, fcfg):
    c = followup_config(scfg, fcfg)
    assert c["arms"]["arms"]["D"] == scfg["arms"]["arms"]["D"]


# --------------------------------------------------------------------------------------------------------------
# Preprocessing, networks, selection
# --------------------------------------------------------------------------------------------------------------

def test_preprocessing_is_fold_local(fullsyn, scfg, fcfg):
    tab = dev_of(fullsyn, scfg)
    st, c = _store(tab, scfg, fcfg)
    FIT = fit_rows(tab, c, c.clock.start(6))
    p1 = Prep(c, "DPI", "linear").fit(st, FIT)
    ev = np.flatnonzero(tab["block"] == 6)
    for nm in ("pop_trend", "ix_older", "art_topic"):
        st.cols[nm] = np.array(st.cols[nm], copy=True)
        st.cols[nm][ev] = st.cols[nm][ev] * 7 + 3
    p2 = Prep(c, "DPI", "linear").fit(st, FIT)
    assert p1.params_hash() == p2.params_hash()


def test_clip_mask_marks_only_standardized_columns(fullsyn, scfg, fcfg):
    tab = dev_of(fullsyn, scfg)
    st, c = _store(tab, scfg, fcfg)
    prep = Prep(c, "DP", "linear").fit(st, fit_rows(tab, c, c.clock.start(6)))
    m = std_column_mask(prep, st)
    named = dict(zip(prep.columns, m))
    assert named["pop_trend"] and named["cos_older"] and named["art_topic_0"]
    assert not named["pop_clk"] and not named["pop_clk10"] and not named["has_older"] and not named["slot_level_0"]


def _small_net_data(fullsyn, scfg, fcfg):
    tab = dev_of(fullsyn, scfg)
    st, c = _store(tab, scfg, fcfg)
    FIT = fit_rows(tab, c, c.clock.start(6))[:3000]
    prep = Prep(c, "DP", "linear").fit(st, FIT)
    return tab, prep, prep.transform(st, FIT), tab["y"][FIT]


def test_ianet_ignores_profile_values_when_missing(fullsyn, scfg, fcfg):
    import torch
    _, prep, X, _ = _small_net_data(fullsyn, scfg, fcfg)
    lay = layout_from_columns(prep.columns)
    torch.manual_seed(0)
    net = build_ianet(torch, lay, 8, (16,), 0.0).eval()
    Xm = X.copy()
    Xm[:, lay["flag_older"]] = 0.0
    Xp = Xm.copy()
    Xp[:, lay["older"]] = np.random.default_rng(1).normal(size=(len(X), 100))
    with torch.no_grad():
        a = net(torch.tensor(Xm, dtype=torch.float32))
        b = net(torch.tensor(Xp, dtype=torch.float32))
    assert torch.equal(a, b)


def test_networks_are_deterministic_per_seed(fullsyn, scfg, fcfg):
    _, prep, X, y = _small_net_data(fullsyn, scfg, fcfg)
    lay = layout_from_columns(prep.columns)
    mk = lambda torch: build_ianet(torch, lay, 8, (16,), 0.2)
    runs = [train_net(mk, X, y, s, 2, 1e-3, 1e-5, 256, 1, X_eval=X[:200], record=[2])[1][2] for s in (101, 101, 202)]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])


def test_selection_rule_cheapest_within_eps():
    configs = [{"proj_dim": 16, "head": (64,), "learning_rate": 1e-3}, {"proj_dim": 32, "head": (64,),
                                                                         "learning_rate": 1e-3}]
    scores = {(0, 5): {"pooled": 0.700}, (1, 3): {"pooled": 0.7015}, (0, 8): {"pooled": 0.699}}
    (ci, ck), best = choose("ianet", scores, configs, 0.002)
    assert (ci, ck) == (0, 5) and best == 0.7015


def test_ianet_grid_complexity_order(fcfg):
    g = ianet_grid(fcfg)
    assert len(g) == 8 and g[0]["proj_dim"] == 16 and g[0]["head"] == (64,) and g[0]["learning_rate"] == 1e-3


# --------------------------------------------------------------------------------------------------------------
# Context: identical scored rows, V3 lock
# --------------------------------------------------------------------------------------------------------------

def test_context_refuses_assessment_rows_and_locks_v3(fullsyn, scfg, fcfg):
    class DS:
        table = fullsyn
    with pytest.raises(BoundaryViolation):
        Ctx(scfg, fcfg, DS, None, None)
    DS.table = dev_of(fullsyn, scfg)
    ctx = Ctx(scfg, fcfg, DS, None, None)
    with pytest.raises(BoundaryViolation):
        ctx.rows(3)
    ctx.allow_v3 = True
    FIT, EV = ctx.rows(3)
    assert set(np.unique(ctx.block[EV])) == {8} and int(ctx.block[FIT].max()) == 6


def test_families_score_identical_rows(fullsyn, scfg, fcfg):
    class DS:
        table = dev_of(fullsyn, scfg)
    ctx = Ctx(scfg, fcfg, DS, None, None)
    _, _, ev1 = ctx.fit_score("lr", "D", {"C": 1.0}, 1)
    _, _, ev2 = ctx.fit_score("hgb", "DPI", {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 20},
                              1, cps=[10])
    _, _, ev3 = ctx.fit_score("ianet", "DP", dict(ianet_grid(fcfg)[0], head=(8,), proj_dim=4), 1, seed=101, cps=[1])
    np.testing.assert_array_equal(ev1, ev2)
    np.testing.assert_array_equal(ev1, ev3)
    _, _, ev_lc = ctx.fit_score("lr", "D", {"C": 1.0}, 1, recent_blocks=1)
    np.testing.assert_array_equal(ev1, ev_lc)
