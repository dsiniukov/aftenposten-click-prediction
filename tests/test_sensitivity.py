"""Exploratory sensitivity analyses of protocol 12.3: planned fit counts, variant definitions, the S-FRESH and
S-STATIC scoring rules, hash-checked reproductions of registered window models, the previous open-window popularity
denominator (S-AVAIL), and the zero-fit aggregates (reliability bins, F5 exclusion, split timeline)."""
import numpy as np
import pytest

from apc.audit import _popularity_variants
from apc.bootstrap import paired_cluster_bootstrap
from apc.features import POP_OPEN_WINDOW, arm_features, popularity
from apc.manifest import config_id
from apc.metrics import population_metrics
from apc.selection import Context, assess
from apc.sensitivity import (ANALYSES, CORE, LR_ARMS_ALL, SENS_ARMS, SWAP_ARMS, calibration_bins_ci,
                             compare_categories, evaluate_sensitivity, f5_exclusion, planned_new_fits,
                             prediction_extremes, run_sensitivity, split_timeline, variant_config, _frame)
from apc.splits import assessment_rows, block_rows


def test_planned_counts_on_frozen_config(cfg):
    """Protocol 12.1 / 12.3: 154 sensitivity fits, all LR."""
    n = planned_new_fits(cfg)
    assert n == {"S-FRESH": 4, "S-AVAIL": 24, "S-POP": 24, "S-W30": 24, "S-W120": 24, "S-HOT": 24, "S-MATCH": 30,
                 "S-STATIC": 0}
    assert sum(n.values()) == 154


def test_variant_configs(cfg):
    base = {a: arm_features(cfg, a)[0] for a in ("A", "B", "C", "Dm", "Dc", "D")}
    pop = variant_config(cfg, "S-POP")
    assert pop["arms"]["groups"]["popularity"] == ["pop_clk"]
    assert cfg["arms"]["groups"]["popularity"] == ["pop_clk", "pop_cb_imp", "pop_cb_ctr", "pop_cb_empty"]
    for a in SENS_ARMS:
        names = arm_features(pop, a)[0]
        assert "pop_clk" in names and not {"pop_cb_imp", "pop_cb_ctr", "pop_cb_empty"} & set(names)
    hot = variant_config(cfg, "S-HOT")
    for a in SENS_ARMS:
        assert arm_features(hot, a)[0] == base[a] + ["hotness", "lifetime"]
    for a in ("A", "B"):
        assert arm_features(hot, a)[0] == base[a]
    assert variant_config(cfg, "S-W30")["features"]["popularity_window_seconds"] == 1800
    assert variant_config(cfg, "S-W120")["features"]["popularity_window_seconds"] == 7200
    assert cfg["features"]["popularity_window_seconds"] == 3600
    assert variant_config(cfg, "S-MATCH")["swap"]["activity_matching"] is False
    assert cfg["swap"]["activity_matching"] is True
    hp = {"C": 0.01}
    ids = {an: config_id("lr", "Dc", hp, variant_config(cfg, an)) for an in ANALYSES}
    ids["registered"] = config_id("lr", "Dc", hp, cfg)
    assert len(set(ids.values())) == len(ids)
    with pytest.raises(ValueError):
        variant_config(cfg, "S-UNKNOWN")


def test_open_window_popularity_is_the_audited_previous_denominator(scfg, synth):
    tab = synth[0]
    ctx = Context(scfg, None, table=tab, donors=False)
    closed = popularity(tab, scfg, ctx.frozen)
    opened = popularity(tab, scfg, ctx.frozen, mode=POP_OPEN_WINDOW)
    A = np.zeros(tab.n, bool)
    A[assessment_rows(tab, scfg)] = True
    audited = _popularity_variants(tab, scfg, ctx.frozen, A)["prev_open_window_empty"]
    assert int(opened["pop_cb_empty"][A].sum()) == audited
    assert np.array_equal(opened["pop_clk_count"], closed["pop_clk_count"])
    assert np.array_equal(ctx.store.pop["pop_cb_imp_sum"], closed["pop_cb_imp_sum"])   # registered default unchanged
    assert not np.array_equal(opened["pop_cb_imp_sum"], closed["pop_cb_imp_sum"])
    with pytest.raises(ValueError):
        popularity(tab, scfg, ctx.frozen, mode="other")


@pytest.fixture(scope="module")
def registered(scfg, synth):
    """Registered LR assessment predictions and model hashes on the small synthetic extract."""
    ctx = Context(scfg, None, table=synth[0])
    R = int(scfg["swap"]["replicates"])
    sel = {f"lr_{a}": {"hp": {"C": 1.0 if a == "S" else 0.1}} for a in LR_ARMS_ALL}
    sel.update({f"lr_{a}": {"hp": {"C": 0.1}, "replicates": R} for a in SWAP_ARMS})
    preds, hashes = {}, {}
    for a in LR_ARMS_ALL:
        res = assess(ctx, "lr", a, sel[f"lr_{a}"]["hp"])
        preds[f"lr_{a}"], hashes[f"lr_{a}"] = res["pred"], res["windows"]
    for a in SWAP_ARMS:
        for r in range(1, R + 1):
            res = assess(ctx, "lr", a, sel[f"lr_{a}"]["hp"], rep=r)
            preds[f"lr_{a}_r{r}"], hashes[f"lr_{a}_r{r}"] = res["pred"], res["windows"]
    return ctx, sel, preds, hashes


@pytest.fixture(scope="module")
def sens(registered):
    ctx, sel, preds, hashes = registered
    return run_sensitivity(ctx, sel, preds, hashes)


def test_fit_counts_and_reproductions(scfg, registered, sens):
    ctx, sel, preds, hashes = registered
    recs = sens["records"]
    R = int(scfg["swap"]["replicates"])
    planned = planned_new_fits(scfg)
    for an in ANALYSES:
        assert sum(r["kind"] == "new" and r["analysis"] == an for r in recs) == planned[an], an
    rep = [r for r in recs if r["kind"] == "reproduction"]
    assert sum(r["analysis"] == "S-STATIC" for r in rep) == len(LR_ARMS_ALL) + 2 * R
    assert sum(r["analysis"] == "S-FRESH" for r in rep) == len(SENS_ARMS) * (len(ctx.windows) - 1)
    assert all(r["hash_match"] for r in rep)
    assert not any("failure" in r for r in recs)
    assert all(np.all(np.isfinite(p)) for p in sens["preds"].values())


def test_s_static_scores_every_window_with_the_window1_model(registered, sens):
    ctx, sel, preds, hashes = registered
    tab = ctx.tab
    A = assessment_rows(tab, ctx.cfg)
    blk = tab["block"][A]
    w1 = ctx.windows[0]["block"]
    for k in [f"lr_{a}" for a in LR_ARMS_ALL] + ["lr_Dc_sh_r1", "lr_Dsh_r2"]:
        p = sens["preds"][f"S-STATIC/{k}"]
        assert np.array_equal(p[blk == w1], preds[k][blk == w1])
        assert not np.allclose(p[blk != w1], preds[k][blk != w1])
    assert sens["notes"]["S-STATIC"]["window1_max_abs_diff_vs_registered"] == 0.0


def test_s_fresh_switches_after_the_previous_batch_closes(registered, sens):
    ctx, sel, preds, hashes = registered
    cfg, tab = ctx.cfg, ctx.tab
    clk = cfg.clock
    A = assessment_rows(tab, cfg)
    pos = {int(r): j for j, r in enumerate(A)}
    recs = [r for r in sens["records"] if r["analysis"] == "S-FRESH" and r["arm"] == "Dc"]
    assert sorted(r["origin"] for r in recs) == [clk.start(w["block"] + 1) for w in ctx.windows]
    p = sens["preds"]["S-FRESH/lr_Dc"]
    for w in ctx.windows:
        b = w["block"]
        EV = block_rows(tab, b)
        early = np.array([pos[int(i)] for i in EV if tab["t"][i] <= clk.start(b) + clk.gap], dtype=int)
        late = np.array([pos[int(i)] for i in EV if tab["t"][i] > clk.start(b) + clk.gap], dtype=int)
        assert np.array_equal(p[early], preds["lr_Dc"][early])
        assert len(late) and not np.allclose(p[late], preds["lr_Dc"][late])
    new = [r for r in recs if r["kind"] == "new"]
    assert len(new) == 1 and new[0]["origin"] == clk.start(clk.last_block + 1)
    assert new[0]["fit_latest_closing"] < new[0]["origin"]   # closed-batch rule: b14 is not fitted


def test_variant_fits_use_their_rules(registered, sens):
    ctx, sel, preds, hashes = registered
    clk = ctx.cfg.clock
    avail = [r for r in sens["records"] if r["analysis"] == "S-AVAIL"]
    assert {r["fit_rule"] for r in avail} == {"label-horizon"}
    assert any(r["fit_latest_closing"] >= r["origin"] for r in avail)   # future-informed fitting sets
    reg_rows = {(r["origin"], r["fit_rows_sha256"]) for r in sens["records"] if r["analysis"] == "S-POP"}
    assert len(reg_rows) == len(ctx.windows)
    assert not {(r["origin"], r["fit_rows_sha256"]) for r in avail} & reg_rows
    hot = [r for r in sens["records"] if r["analysis"] == "S-HOT" and r["arm"] == "C"]
    pop = [r for r in sens["records"] if r["analysis"] == "S-POP" and r["arm"] == "C"]
    assert hot[0]["n_columns"] - pop[0]["n_columns"] == 2 + 3   # +hotness, lifetime; -3 popularity fields
    match = [r for r in sens["records"] if r["analysis"] == "S-MATCH"]
    assert {r["arm"] for r in match} == {"Dc_sh"} and sens["notes"]["S-MATCH"]["real_donor_unchanged"]
    assert set(sens["notes"]["S-MATCH"]["match_level_variant"]) <= {"-1", "2"}
    for an in ("S-POP", "S-W30", "S-W120", "S-HOT", "S-AVAIL"):
        assert not np.allclose(sens["preds"][f"{an}/lr_Dc"], preds["lr_Dc"]), an
    assert clk.gap == 300


def test_evaluation_reproduces_registered_contrasts(scfg, registered, sens):
    ctx, sel, preds, hashes = registered
    B, seed = 40, int(scfg["bootstrap"]["seed"])
    ev = evaluate_sensitivity(ctx, preds, sens["preds"], B, seed)
    A, y, blk, art, omega, slices = _frame(ctx)
    ref = paired_cluster_bootstrap({a: preds[f"lr_{a}"] for a in ("C", "Dm", "Dc", "D")}, y, blk, art, slices, B,
                                   seed, CORE)
    for k in ("cos|all", "pers|unseen", "cos|real_donor"):
        assert ev["bootstrap"][k] == ref[k]
    for an in ("S-FRESH", "S-AVAIL", "S-POP", "S-W30", "S-W120", "S-HOT"):
        assert f"{an}/cos|all" in ev["bootstrap"] and f"{an}/pers|unseen" in ev["readings"]
    assert "S-MATCH/cos_swap|real_donor" in ev["bootstrap"] and "S-STATIC/content|all" in ev["readings"]
    assert set(ev["per_window"]) >= {f"S-STATIC|w{w['window']}" for w in ctx.windows}
    assert ev["failed_arms"] == {}


def test_compare_categories():
    top, unres, below = ("gain above the research threshold",
                         "gain; whether it reaches the research threshold is unresolved",
                         "gain below the research threshold")
    assert compare_categories(top, top) == "same category"
    assert compare_categories(top, unres) == "weaker gain"
    assert compare_categories(below, top) == "stronger gain"
    assert compare_categories(top, "inconclusive at this sample size") == "no longer a demonstrated gain"
    assert compare_categories("inconclusive at this sample size", below) == "gain where the registered result had none"


def test_reliability_bins_equal_population_metrics(scfg, registered):
    ctx, sel, preds, hashes = registered
    A, y, blk, art, omega, slices = _frame(ctx)
    ret = float(scfg["data"]["negative_retention"])
    pm = population_metrics(y, preds["lr_D"], blk, omega, ret)["reliability"]
    cb = calibration_bins_ci(y, preds["lr_D"], omega, art, ret, 50, 1)
    assert len(pm) == len(cb)
    for a, b in zip(pm, cb):
        for k in ("bin", "p_low", "p_high", "mean_pred", "obs_rate", "weight_sum", "n_rows", "n_pos"):
            assert a[k] == b[k]
        assert b["ci_low"] <= b["obs_rate"] <= b["ci_high"] or b["n_pos"] < 5


def test_extremes_f5_and_timeline(scfg, registered):
    ctx, sel, preds, hashes = registered
    A, y, blk, art, omega, slices = _frame(ctx)
    ex = prediction_extremes(y, {"D": preds["lr_D"], "S": preds["lr_S"]}, art, 0.05, "assessment")
    assert abs(ex[0]["threshold_population_scale"] - 1 / (1 + np.exp(-(np.log(99) - np.log(20))))) < 1e-12
    assert ex[0]["n_above"] == ex[0]["n_pos_above"] + ex[0]["n_neg_above"]
    f5 = f5_exclusion(ctx, preds)
    e = f5["estimates"]
    if f5["n_articles_excluded"] == 0:
        assert e["excluded|all"] == e["registered|all"]
    assert set(e) == {"registered|all", "excluded|all", "registered|unseen", "excluded|unseen"}
    tl = split_timeline(ctx)
    assert len(tl["blocks"]) == scfg.clock.last_block + 1 and tl["blocks"][-1]["closed_end"]
    assert sum(b["rows"] for b in tl["blocks"]) == ctx.tab.n
    w = [o for o in tl["origins"] if o["role"] == "window"]
    assert sum(o["scored_rows"] for o in w) == len(A)
    assert sum(o["unseen_rows"] for o in w) == int((~slices["seen"]).sum())
    assert tl["blocks"][ctx.windows[0]["block"]]["window1"] == "score"
    assert tl["blocks"][ctx.windows[0]["gap"]]["window1"] == "gap"
