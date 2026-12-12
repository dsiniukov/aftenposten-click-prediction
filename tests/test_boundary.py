"""Protocol tests 13 (late click at a batch boundary changes eligibility) and 14 (worked example of section 3.3), on raw
synthetic event streams passed through the reference collector and the production feature, split and model code."""
import numpy as np
import pytest

from apc.data import Table, deduplicate, derive, table_sha256
from apc.features import FeatureStore, Frozen, Prep
from apc.selection import KIND, Context, assess, fit_predict, model_hash
from apc.splits import LABEL_HORIZON, assessment_rows, fit_mask, fit_rows, fold_specs, seen_in_fit
from apc.synthetic import collect_stream, generate_stream
from helpers import (add_article, assert_same_inputs, build, history_articles, locate, new_reader, new_view_id,
                     rebuild, row_inputs)

FROZEN = Frozen(p_bar=0.04, tercile_cuts=(2.0, 5.0))   # held fixed as parameters (R3)
DAY = 86400


def extract(stream, cfg, batches=None, retention=None, keep_ids=(), seed=5):
    """Collector -> raw extract (file order) -> deduplicated table with uid = view id."""
    raw, side = collect_stream(stream, cfg, retention=retention, seed=seed, batches=batches, keep_ids=keep_ids)
    tab, kept, removed = deduplicate(raw)
    cols = dict(tab.cols)
    cols["uid"] = side["v_id"][kept]
    assert len(np.unique(cols["uid"])) == len(kept)
    return derive(Table(cols), cfg), {k: v[kept] for k, v in side.items()}, raw, side


def with_profile(stream, reader, before, k, pattern=3, skip=()):
    """History clicks giving `reader` the availability pattern 3 (older and recent) or 1 (recent only) at views up
    to ~2 days after `before`; article choice and times vary with k so first-click times and profiles differ."""
    arts = history_articles(stream, before - 7 * DAY, 40, skip)
    a1, a2 = arts[(2 * k) % len(arts)], arts[(2 * k + 1) % len(arts)]
    clicks = [(before - 1 * DAY - 37 * k, reader, a1)]
    if pattern == 3:
        clicks.append((before - 5 * DAY - 53 * k, reader, a2))
    return clicks


# ---------------------------------------------------------------------------------------------------------------
# Test 13
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def t13(scfg):
    cfg = scfg
    clk = cfg.clock
    e = clk.start(8)                                   # end of batch 7 (the changed batch; not b0, after DEV0)
    s = generate_stream(cfg, seed=31, n_views=8000)
    s, a = add_article(s, published=clk.start(6) - 3600, section=1, seed=3)
    r0 = new_reader(s)
    v0 = new_view_id(s)
    views, clicks = [], []
    # background views of article a in batches 6-8 by readers with histories (some positive)
    times = list(range(clk.start(6) + 200, clk.start(9) - 100, 431))
    for k, tv in enumerate(times):
        r = r0 + 10 + k
        clicks += with_profile(s, r, tv, k, pattern=3 if k % 4 else 1)
        views.append((tv, r, a, 3 + k % 9, v0 + 10 + k))
        if k % 3 == 0:
            clicks.append((tv + 40, r, a))
    rX, r2, r3 = r0, r0 + 1, r0 + 2
    vX, v2, v3 = v0, v0 + 1, v0 + 2
    clicks += with_profile(s, rX, e - 600, 101) + with_profile(s, r2, e + 301, 102) + with_profile(s, r3, e, 103)
    views += [(e - 600, rX, a, 4, vX), (e + 301, r2, a, 5, v2), (e, r3, a, 6, v3)]
    base = s.with_events(views=views, clicks=clicks)
    return dict(cfg=cfg, e=e, a=a, rX=rX, vX=vX, v2=v2, v3=v3, base=base,
                late=base.with_events(clicks=[(e + 240, rX, a)]))


def _ex13(stream, cfg):
    return extract(stream, cfg, batches=[6, 7, 8], retention=1.0)


def test_13_late_click_changes_eligibility(t13):
    cfg, e, vX, v2 = t13["cfg"], t13["e"], t13["vX"], t13["v2"]
    clk = cfg.clock
    tab1, side1, _, _ = _ex13(t13["base"], cfg)
    tab2, side2, _, _ = _ex13(t13["late"], cfg)
    # (a) X is a negative row in the first extract and absent from the second
    iX = locate(tab1, [vX])[0]
    assert tab1["y"][iX] == 0 and tab1["t"][iX] == e - 600 and tab1["block"][iX] == 7
    assert vX not in set(tab2["uid"].tolist())
    assert tab2.n == tab1.n - 1
    # (b) + (c) fitting sets: identical for every origin <= e + 300; first difference at the next block start
    starts = [clk.start(b) for b in range(1, 16)]
    differs = [tau for tau in starts
               if set(tab1["uid"][fit_rows(tab1, cfg, tau)].tolist()) != set(tab2["uid"][fit_rows(tab2, cfg, tau)].tolist())]
    assert all(tau > e + 300 for tau in differs)
    assert differs and min(differs) == clk.start(9)
    # (b) + (f) every input derived from other rows, drawn donors and donor-based cosines of rows with t <= e + 300
    s1, s2 = build(tab1, cfg, FROZEN), build(tab2, cfg, FROZEN)
    early = np.setdiff1d(tab1["uid"][tab1["t"] <= e + 300], [vX])
    assert len(early) > 200
    assert_same_inputs(s1, s2, early, "test 13 (b)/(f)")
    seen1 = dict(zip(tab1["uid"].tolist(), seen_in_fit(tab1, cfg, fold_specs(cfg)).tolist()))
    seen2 = dict(zip(tab2["uid"].tolist(), seen_in_fit(tab2, cfg, fold_specs(cfg)).tolist()))
    assert all(seen1[int(u)] == seen2[int(u)] for u in early)
    # (d) the previous label-horizon rule (S-AVAIL) changes the fitting set at origin e: the test detects the problem
    old1 = set(tab1["uid"][fit_mask(tab1, cfg, e, LABEL_HORIZON)].tolist())
    old2 = set(tab2["uid"][fit_mask(tab2, cfg, e, LABEL_HORIZON)].tolist())
    assert old1 - old2 == {vX}
    # (e) positive control: a row of article a at e + 301 sees the change in exposure and donor pool
    i1, i2 = locate(tab1, [v2])[0], locate(tab2, [v2])[0]
    assert s1.pop["closed_block"][i1] == 7
    assert s1.pop["pop_cb_imp_sum"][i1] - s2.pop["pop_cb_imp_sum"][i2] == tab1["omega"][iX] == 20.0
    assert s1.donors.window_pool[i1] - s2.donors.window_pool[i2] == 1


def test_13_variants_click_at_e_plus_300_and_301(t13):
    cfg, e, a, rX = t13["cfg"], t13["e"], t13["a"], t13["rX"]
    tab_base = _ex13(t13["base"], cfg)[0]
    tab_240 = _ex13(t13["late"], cfg)[0]
    tab_300 = _ex13(t13["base"].with_events(clicks=[(e + 300, rX, a)]), cfg)[0]
    tab_301 = _ex13(t13["base"].with_events(clicks=[(e + 301, rX, a)]), cfg)[0]
    assert table_sha256(tab_300) == table_sha256(tab_240) != table_sha256(tab_base)   # inside the fetched range
    assert table_sha256(tab_301) == table_sha256(tab_base)                          # outside: extract unchanged


def test_13_variant_late_click_after_positive(t13):
    cfg, e = t13["cfg"], t13["e"]
    W, d = int(cfg["features"]["popularity_window_seconds"]), int(cfg["features"]["popularity_label_delay_seconds"])
    base = t13["base"]
    tab1, side1, _, _ = _ex13(base, cfg)
    pos = np.flatnonzero((tab1["y"] == 1) & (tab1["block"] == 7) & (tab1["t"] < e - 900))
    P = int(pos[0])
    tp, ap, rp, uP = int(tab1["t"][P]), int(_stream_article(base, side1, P)), int(side1["reader"][P]), int(tab1["uid"][P])
    r_new = new_reader(base, 50)
    v_new = new_view_id(base, 50)
    extra_views = [(tp + 300, r_new, ap, 2, v_new), (tp + 301, r_new + 1, ap, 2, v_new + 1)]
    s_a = base.with_events(views=extra_views)
    s_b = s_a.with_events(clicks=[(tp + 400, rp, ap)])           # reader of P clicks again after t_P + 300
    ta, sa, _, _ = _ex13(s_a, cfg)
    tb, sb, _, _ = _ex13(s_b, cfg)
    ia, ib = locate(ta, [uP])[0], locate(tb, [uP])[0]
    for k in ("t", "y", "last_click", "first_click", "history_length", "older_vec", "recent_vec"):
        np.testing.assert_array_equal(ta[k][ia], tb[k][ib])       # the positive row is unchanged
    st = FeatureStore(tb, cfg, FROZEN)
    for v, should_count in ((v_new, False), (v_new + 1, True)):
        i = locate(tb, [v])[0]
        t = int(tb["t"][i])
        same = (tb["article"] == tb["article"][i]) & (tb["y"] == 1)
        ref = same & (tb["t"] >= t - d - W) & (tb["t"] < t - d)
        assert st.pop["pop_clk_count"][i] == int(ref.sum())
        assert bool(ref[ib]) == should_count                       # P enters pop_clk only for t >= t_P + 301


def _stream_article(stream, side, i):
    j = np.flatnonzero(stream.v_id == side["v_id"][i])[0]
    return stream.v_art[j]


def test_13_variant_view_at_exactly_e(t13):
    cfg, v3 = t13["cfg"], t13["v3"]
    clk = cfg.clock
    tab, side, raw, raw_side = _ex13(t13["base"], cfg)
    copies = np.flatnonzero(raw_side["v_id"] == v3)
    assert len(copies) == 2 and list(raw_side["batch"][copies]) == [7, 8]   # fetched by both batches
    i = locate(tab, [v3])[0]
    assert side["batch"][i] == 7                                   # deduplication keeps the earlier batch's copy
    assert tab["block"][i] == 8 and tab["A"][i] == clk.start(9) + 300  # ... assigned to the later block
    assert not fit_mask(tab, cfg, clk.start(9))[i] and fit_mask(tab, cfg, clk.start(10))[i]


# ---------------------------------------------------------------------------------------------------------------
# Test 14: worked example (section 3.3), all arms
# ---------------------------------------------------------------------------------------------------------------

ARMS = [("lr", "S", None), ("lr", "A", None), ("lr", "B", None), ("lr", "C", None), ("lr", "Dm", None),
        ("lr", "Dc", None), ("lr", "D", None), ("lr", "Dc_sh", 1), ("lr", "Dsh", 1),
        ("hgb", "C", None), ("hgb", "Dm", None), ("hgb", "Dc", None), ("hgb", "D", None), ("mlp", "D", None)]
HP = {"lr": {"C": 1.0}, "hgb": {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 20},
      "mlp": {"hidden": (8,), "learning_rate": 1e-3, "dropout": 0.0}}
CK = {"lr": None, "hgb": 20, "mlp": 2}
SEED = {"lr": None, "hgb": None, "mlp": 101}


def hms(clk, h, m, s=0):
    return clk.t0 + h * 3600 + m * 60 + s


@pytest.fixture(scope="module")
def t14(scfg):
    cfg = scfg
    clk = cfg.clock
    s = generate_stream(cfg, seed=41, n_views=15000)
    s, a = add_article(s, published=hms(clk, 15, 0), section=2, seed=4)
    r = new_reader(s)
    v = new_view_id(s)
    ev = {  # name: (time, reader, pattern, click time or None)
        "b7_neg1": (hms(clk, 15, 20), r + 10, 3, None), "b7_pos": (hms(clk, 15, 30), r + 11, 3, hms(clk, 15, 31)),
        "b7_neg2": (hms(clk, 15, 40), r + 12, 3, None), "b8_neg": (hms(clk, 16, 30), r + 13, 3, None),
        "b8_pos": (hms(clk, 17, 10), r + 14, 3, hms(clk, 17, 11)),
        "X": (hms(clk, 17, 50), r, 1, None),                       # reader r, recent profile only
        "Y": (hms(clk, 17, 56), r + 1, 3, hms(clk, 17, 58, 20)),
        "Z": (hms(clk, 18, 2), r + 2, 3, None), "Zp": (hms(clk, 18, 6), r + 3, 3, None),
    }
    views, clicks, ids = [], [], {}
    for k, (name, (t, rr, pat, tc)) in enumerate(ev.items()):
        ids[name] = v + k
        views.append((t, rr, a, 4 + k, v + k))
        clicks += with_profile(s, rr, t, 200 + k, pattern=pat)
        if tc is not None:
            clicks.append((tc, rr, a))
    keep = [ids[n] for n in ("b7_neg1", "b7_neg2", "b8_neg", "X", "Z", "Zp")]
    no_click = s.with_events(views=views, clicks=clicks)
    with_click = no_click.with_events(clicks=[(hms(clk, 18, 4), r, a)])
    out = {"cfg": cfg, "ids": ids, "a": a}
    for name, stream in (("no_click", no_click), ("click", with_click)):
        tab = extract(stream, cfg, keep_ids=keep)[0]
        out[name] = Context(cfg, None, table=tab, frozen=FROZEN)
    return out


def test_14_worked_example_setup(t14):
    cfg, ids = t14["cfg"], t14["ids"]
    clk = cfg.clock
    a0, a1 = t14["no_click"].tab, t14["click"].tab
    assert set(a0["uid"].tolist()) - set(a1["uid"].tolist()) == {ids["X"]}     # 18:04 click drops X, nothing else
    assert set(a1["uid"].tolist()) <= set(a0["uid"].tolist())
    iZ, iZp = locate(a0, [ids["Z"], ids["Zp"]])
    assert a0["block"][iZ] == a0["block"][iZp] == 9
    assert a0["t"][iZ] == hms(clk, 18, 2) and a0["t"][iZp] == hms(clk, 18, 6)
    assert a0["y"][locate(a0, [ids["Y"]])[0]] == 1 and a0["y"][locate(a0, [ids["X"]])[0]] == 0


@pytest.mark.parametrize("family,arm,rep", ARMS, ids=[f"{f}-{a}" for f, a, _ in ARMS])
def test_14_same_window1_model_for_z_and_z_prime(t14, family, arm, rep):
    """(a) both predictions come from the same window-1 model, fitted on b1-b7 and identical whether or not the
    18:04 click happened; (d) Z's prediction does not change."""
    cfg, ids = t14["cfg"], t14["ids"]
    clk = cfg.clock
    res = {}
    for scen in ("no_click", "click"):
        ctx = t14[scen]
        r = assess(ctx, family, arm, HP[family], checkpoint=CK[family], seed=SEED[family], rep=rep)
        A = assessment_rows(ctx.tab, cfg)
        jZ, jZp = (np.flatnonzero(A == i)[0] for i in locate(ctx.tab, [ids["Z"], ids["Zp"]]))
        assert r["origin"][jZ] == r["origin"][jZp] == clk.start(9)
        w1 = r["windows"][0]
        assert w1["window"] == 1 and w1["origin"] == clk.start(9) and w1["fit_latest_closing"] == clk.closing_of_block(7)
        FIT = fit_rows(ctx.tab, cfg, clk.start(9))
        assert ctx.tab["block"][FIT].min() == 1 and ctx.tab["block"][FIT].max() == 7
        # refit the window-1 model: same hash, and it alone reproduces both predictions
        prep = Prep(cfg, arm, KIND[family]).fit(ctx.store, FIT, rep)
        ZZ = locate(ctx.tab, [ids["Z"], ids["Zp"]])
        out, _, m = fit_predict(ctx, family, HP[family], prep.transform(ctx.store, FIT, rep), ctx.y[FIT],
                                prep.transform(ctx.store, ZZ, rep), prep, SEED[family],
                                checkpoints=None if family == "lr" else [CK[family]])
        assert model_hash(family, m) == w1["model_sha256"] and prep.params_hash() == w1["prep_sha256"]
        # same fitted model (hash above); predicting 2 rows instead of the whole block may change BLAS summation
        # order in the last bit, hence a 1e-12 relative tolerance here only
        np.testing.assert_allclose(out[CK[family]], r["pred"][[jZ, jZp]], rtol=1e-12, atol=0)
        res[scen] = (w1, r["pred"][jZ], r["pred"][jZp], prep, ZZ)
    w0, w1 = res["no_click"][0], res["click"][0]
    assert w0["model_sha256"] == w1["model_sha256"] and w0["prep_sha256"] == w1["prep_sha256"]
    assert w0["fit_rows"] == w1["fit_rows"]
    assert res["no_click"][1] == res["click"][1]                    # Z unchanged by the 18:04 click
    # every model input of Z is identical; Z' differs at most in the closed-batch exposure columns
    p0, p1 = res["no_click"][3], res["click"][3]
    X0 = p0.transform(t14["no_click"].store, res["no_click"][4], rep)
    X1 = p1.transform(t14["click"].store, res["click"][4], rep)
    np.testing.assert_array_equal(X0[0], X1[0])
    # NaN-aware: a daypart level absent from the fitting rows is an unknown (missing) HGB category (field table 4.2)
    neq = ~((X0[1] == X1[1]) | (np.isnan(X0[1]) & np.isnan(X1[1])))
    diff_cols = {p0.columns[k] for k in np.flatnonzero(neq)}
    assert diff_cols <= {"pop_cb_imp", "pop_cb_ctr"}
    if "pop_cb_imp" in p0.columns:
        assert diff_cols == {"pop_cb_imp", "pop_cb_ctr"}


def test_14_inputs_of_z_and_z_prime(t14):
    cfg, ids = t14["cfg"], t14["ids"]
    W, d = int(cfg["features"]["popularity_window_seconds"]), int(cfg["features"]["popularity_label_delay_seconds"])
    c0, c1 = t14["no_click"], t14["click"]
    tab, st = c0.tab, c0.store
    iZ, iZp, iY, iX = locate(tab, [ids["Z"], ids["Zp"], ids["Y"], ids["X"]])
    art = tab["article"][iZ]
    # (b) both real-time click counts include Y
    for i in (iZ, iZp):
        ref = (tab["article"] == art) & (tab["y"] == 1) & (tab["t"] >= tab["t"][i] - d - W) & (tab["t"] < tab["t"][i] - d)
        assert ref[iY] and st.pop["pop_clk_count"][i] == int(ref.sum())
    # (c) Z's closed-batch features and donor pool use b7, Z''s use b8
    assert st.pop["closed_block"][iZ] == 7 and st.pop["closed_block"][iZp] == 8
    for i, b in ((iZ, 7), (iZp, 8)):
        m = (tab["article"] == art) & (tab["block"] == b)
        assert st.pop["pop_cb_imp_sum"][i] == pytest.approx(tab["omega"][m].sum())
        assert st.donors.real_donor[i] and not st.donors.extended[i]
        for ri in range(len(st.donors.reps)):
            assert tab["block"][st.donors.donor[ri, i]] == b
    # (d) removing the 18:04 click changes no input of Z; Z' changes only in its exposure, by X's weight
    assert_same_inputs(c0.store, c1.store, [ids["Z"]], "Z")
    r0 = row_inputs(c0.store, locate(c0.tab, [ids["Zp"]]))
    r1 = row_inputs(c1.store, locate(c1.tab, [ids["Zp"]]))
    changed = {k for k in r0 if not np.array_equal(r0[k], r1[k], equal_nan=True)}
    assert changed == {"pop:pop_cb_imp_sum", "col:pop_cb_imp", "pop:pop_cb_ctr", "col:pop_cb_ctr"}
    assert r0["pop:pop_cb_imp_sum"][0] - r1["pop:pop_cb_imp_sum"][0] == tab["omega"][iX] == 20.0
    # (e) the same feature code computes fitting-row and scored-row inputs: a point-in-time rebuild from rows with
    # t <= t_Z gives Z the same inputs as the whole-extract build, and the transformation is row-wise
    keep = np.flatnonzero(tab["t"] <= tab["t"][iZ])
    trunc = rebuild(tab.take(keep), cfg)
    assert_same_inputs(st, build(trunc, cfg, FROZEN), [ids["Z"]], "point-in-time rebuild")
    FIT = fit_rows(tab, cfg, cfg.clock.start(9))
    for arm in ("Dm", "Dc", "D"):
        for kind in ("linear", "tree"):
            p = Prep(cfg, arm, kind).fit(st, FIT)
            both = p.transform(st, np.concatenate([FIT, [iZ, iZp]]))
            np.testing.assert_array_equal(both[-2:], p.transform(st, np.array([iZ, iZp])))
            np.testing.assert_array_equal(both[:-2], p.transform(st, FIT))
