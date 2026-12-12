"""Real-extract checks (need APC_DATA_DIR, mounted read-only): protocol test 12 (audit reproduces the measured
values), test 11 on the real extract, the U13 check and one future-information trial (test 1) on real rows.
No assessment outcome is computed here."""
import numpy as np
import pytest

from apc.data import COLUMNS, Table, deduplicate, full_row_keys
from apc.features import frozen_constants
from helpers import assert_same_inputs, build, rebuild

pytestmark = pytest.mark.realdata


@pytest.mark.slow
def test_12_audit_reproduces_measured_values(cfg, real_dataset):
    from apc.audit import EXPLAINED_BY, run_audit
    res = run_audit(real_dataset, cfg, cfg.data_dir())
    assert res["passed"], res["unexplained_mismatches"]
    assert set(res["explained_mismatches"]) <= set(EXPLAINED_BY)
    assert len(res["comparison"]) >= 120


def test_11_real_deduplication(cfg, real_dataset):
    ds = real_dataset
    assert len(ds.removed) == 85
    keys = full_row_keys(ds.table)
    assert len(set(keys)) == len(keys)
    again = deduplicate(Table({k: ds.raw.cols[k] for k in COLUMNS}))
    assert np.array_equal(again[2], ds.removed)


def test_u13_check(cfg):
    from apc.audit import u13_check
    u = u13_check(cfg, cfg.data_dir())
    assert u["published_in_window"] > 0
    assert 0 <= u["updated_after_reference"] <= u["published_in_window"]
    assert u["share_updated_after_reference"] == round(u["updated_after_reference"] / u["published_in_window"], 4)


@pytest.mark.slow
def test_01_future_information_invariance_real(cfg, real_dataset):
    """One trial on the real extract: delete every third row with t >= tau - 300 and flip the labels of the rest;
    delete half of the negatives with t < tau - 300 and A >= tau. Every input of every row with t <= tau is
    unchanged."""
    tab = real_dataset.table
    cols = {k: tab.cols[k] for k in COLUMNS}
    cols["uid"] = np.arange(tab.n, dtype=np.int64)
    tab = rebuild(Table(cols), cfg)
    clk = cfg.clock
    tau = clk.closing_of_block(9)
    frozen = frozen_constants(tab, cfg)
    s0 = build(tab, cfg, frozen)
    t, y, A = tab["t"], tab["y"], tab["A"]
    fut = t >= tau - 300
    pend_neg = (t < tau - 300) & (A >= tau) & (y == 0)
    idx = np.arange(tab.n)
    keep = ~((fut & (idx % 3 == 0)) | (pend_neg & (idx % 2 == 0)))
    c2 = {k: v[keep].copy() for k, v in tab.cols.items() if k in COLUMNS + ["uid"]}
    flip = fut[keep]
    c2["y"][flip] = 1 - c2["y"][flip]
    tab2 = rebuild(Table(c2), cfg)
    s2 = build(tab2, cfg, frozen)
    early = tab["uid"][(t <= tau) & keep]
    assert len(early) > 100_000
    assert_same_inputs(s0, s2, early, "real extract")
