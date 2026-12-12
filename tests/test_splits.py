"""Protocol tests 3 (admission and roles) and 4 (fit-only-on-fitting-rows)."""
import copy

import numpy as np
import pytest

from apc.features import SWAPPABLE, FeatureStore, Prep, donor_maps, frozen_constants
from apc.splits import (LABEL_HORIZON, assessment_rows, block_rows, fit_mask, fit_rows, fold_specs, index_hash,
                        role_summary, validation_rows, window_specs)


def _check_roles(tab, cfg):
    clk = cfg.clock
    A = set(assessment_rows(tab, cfg).tolist())
    V = set(validation_rows(tab, cfg).tolist())
    assert not (A & V)
    for spec in fold_specs(cfg) + window_specs(cfg):
        tau = spec["origin"]
        b_tau = int(clk.block_of(np.array([tau]))[0])
        assert tau == clk.start(spec["block"]) and b_tau == spec["block"]
        FIT = fit_rows(tab, cfg, tau)
        EV = block_rows(tab, spec["block"])
        assert len(FIT) and len(EV)
        assert tab["A"][FIT].max() < tau                          # every fitting row's batch closed before tau
        assert tab["block"][FIT].max() == b_tau - 2               # fitting rows end with block b(tau) - 2
        assert tab["block"][FIT].min() == 1 and np.all(tab["t"][FIT] > clk.dev0)
        assert tuple(spec["fit_blocks"]) == (1, b_tau - 2)            # config records first and last fitting block
        assert spec["gap"] == b_tau - 1
        assert not (set(FIT.tolist()) & set(EV.tolist()))
        gap = set(block_rows(tab, b_tau - 1).tolist())
        assert not (gap & set(FIT.tolist())) and not (gap & set(EV.tolist()))
        if "fold" in spec:
            assert not (set(FIT.tolist()) & A) and not (set(EV.tolist()) & A)
    # the manifest record: per-origin fitting-row hash
    rs = role_summary(tab, cfg)
    assert len(rs) == len(fold_specs(cfg)) + len(window_specs(cfg))
    for r in rs:
        assert r["fit_rows_sha256"] == index_hash(fit_rows(tab, cfg, r["origin"]))
        assert r["fit_latest_closing"] < r["origin"]


def test_03_admission_and_roles_synthetic(scfg, synth):
    _check_roles(synth[0], scfg)


@pytest.mark.realdata
def test_03_admission_and_roles_real(cfg, real_dataset):
    _check_roles(real_dataset.table, cfg)


def test_03_closed_batch_vs_label_horizon(scfg, synth):
    """The previous design (S-AVAIL only) admits rows of the block just before the origin; the protocol does not."""
    tab = synth[0]
    clk = scfg.clock
    tau = clk.start(9)
    old = fit_mask(tab, scfg, tau, LABEL_HORIZON)
    new = fit_mask(tab, scfg, tau)
    assert np.any(old & (tab["block"] == 8)) and not np.any(new & (tab["block"] >= 8))


def _perturbed_store(store, rows, rng):
    """Copy of the store whose feature values, sections, articles and profiles are scrambled on `rows`."""
    s2 = copy.copy(store)
    s2.cols = {k: v.copy() for k, v in store.cols.items()}
    for k, v in s2.cols.items():
        if v.dtype.kind == "f":
            v[rows] = rng.normal(5.0, 3.0, size=v[rows].shape)
        elif k in ("section", "daypart"):
            v[rows] = rng.integers(50, 60, size=len(rows))
    tab_cols = dict(store.tab.cols)
    tab_cols["article"] = store.tab["article"].copy()
    tab_cols["article"][rows] = 10_000 + rng.integers(0, 50, len(rows))
    s2.tab = type(store.tab)(tab_cols)
    s2._swap_cache = {}
    for nm in SWAPPABLE:
        for rep in (None,) + tuple(store.donors.reps):
            v = store.swappable(nm, rep).copy()
            v[rows] = rng.normal(0.3, 2.0, size=v[rows].shape)
            s2._swap_cache[(nm, rep)] = v
    return s2


def test_04_fit_only_on_fitting_rows(scfg, synth):
    tab = synth[0]
    fr = frozen_constants(tab, scfg)
    store = FeatureStore(tab, scfg, fr, donor_maps(tab, scfg, fr))
    rng = np.random.default_rng(4)
    for spec in fold_specs(scfg) + window_specs(scfg)[:2]:
        FIT = fit_rows(tab, scfg, spec["origin"])
        other = np.setdiff1d(np.arange(tab.n), FIT)
        s2 = _perturbed_store(store, other, rng)
        for arm, rep in [("A", None), ("C", None), ("Dm", None), ("Dc", None), ("D", None), ("Dsh", 1)]:
            for kind in ("linear", "tree"):
                p1 = Prep(scfg, arm, kind).fit(store, FIT, rep)
                p2 = Prep(scfg, arm, kind).fit(s2, FIT, rep)
                assert p1.params_hash() == p2.params_hash(), (arm, kind, spec)
                assert p1.columns == p2.columns
                # the fitted transformation of the fitting rows is unchanged as well
                np.testing.assert_array_equal(p1.transform(store, FIT, rep), p2.transform(s2, FIT, rep))
        # sanity: the same perturbation applied to fitting rows does change the learned preprocessing
        s3 = _perturbed_store(store, FIT[: len(FIT) // 2], rng)
        assert Prep(scfg, "D", "linear").fit(store, FIT).params_hash() != \
            Prep(scfg, "D", "linear").fit(s3, FIT).params_hash()
