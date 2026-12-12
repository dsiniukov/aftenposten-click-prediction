"""Selection rules (protocol 7.1-7.4), protocol tests 5 (negative control, synthetic) and 9 (prediction once), the
Dc/Dm identity requirement and the real-data guard of this phase."""
import numpy as np
import pytest

from apc.features import Prep
from apc.models import complexity_key, grid, hgb_grid, lr_grid, mlp_grid
from apc.pipeline import choose_family
from apc.selection import Context, assess, choose, develop, permute_within_blocks
from apc.splits import assessment_rows, block_rows, fit_rows, fold_specs, index_hash, window_specs


@pytest.fixture(scope="module")
def ctx(scfg, synth):
    return Context(scfg, None, table=synth[0])


# ---------------------------------------------------------------------------------------------------------------
# Complexity order and the within-family / across-family rules
# ---------------------------------------------------------------------------------------------------------------

def test_grid_orders_follow_protocol(cfg):
    assert [g["C"] for g in lr_grid(cfg)] == sorted(g["C"] for g in lr_grid(cfg))
    h = hgb_grid(cfg)
    assert h[0]["max_leaf_nodes"] == min(cfg["models"]["hgb"]["max_leaf_nodes"])
    assert h[0]["min_samples_leaf"] == max(cfg["models"]["hgb"]["min_samples_leaf"])
    assert h[0]["learning_rate"] == max(cfg["models"]["hgb"]["learning_rate"])
    m = mlp_grid(cfg)
    assert m[0]["hidden"] == (64,) and m[0]["dropout"] == 0.2 and m[0]["learning_rate"] == 1e-3
    assert m[-1]["hidden"] == (128, 32)


def test_choose_lr_cheapest_within_eps(cfg):
    configs = [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}]
    scores = {(0, None): 0.700, (1, None): 0.7015, (2, None): 0.703}
    assert choose("lr", scores, configs, cfg)[0] == (1, None)     # 0.7015 >= 0.703 - 0.002; smaller C wins
    scores = {(0, None): 0.700, (1, None): 0.7009, (2, None): 0.703}
    assert choose("lr", scores, configs, cfg)[0] == (2, None)
    # exact ties go to the earlier candidate in complexity order
    assert choose("lr", {(2, None): 0.7, (0, None): 0.7}, configs, cfg, eps=0.0)[0] == (0, None)


def test_choose_hgb_and_mlp_complexity(cfg):
    hg = hgb_grid(cfg)
    scores = {(ci, k): 0.7 for ci in range(len(hg)) for k in (50, 100)}
    ci, k = choose("hgb", scores, hg, cfg)[0]
    assert k == 50 and hg[ci] == hg[0]
    key = complexity_key("hgb", cfg)
    assert key(({"max_leaf_nodes": 7, "min_samples_leaf": 50, "learning_rate": 0.03}, 400)) < \
        key(({"max_leaf_nodes": 15, "min_samples_leaf": 200, "learning_rate": 0.1}, 25))
    assert key(({"max_leaf_nodes": 7, "min_samples_leaf": 200, "learning_rate": 0.03}, 25)) < \
        key(({"max_leaf_nodes": 7, "min_samples_leaf": 50, "learning_rate": 0.1}, 25))
    assert key(({"max_leaf_nodes": 7, "min_samples_leaf": 50, "learning_rate": 0.1}, 500)) < \
        key(({"max_leaf_nodes": 7, "min_samples_leaf": 50, "learning_rate": 0.03}, 25))
    mg = mlp_grid(cfg)
    scores = {(ci, e): 0.7 for ci in range(len(mg)) for e in (3, 8)}
    ci, e = choose("mlp", scores, mg, cfg)[0]
    assert e == 3 and mg[ci] == {"hidden": (64,), "learning_rate": 1e-3, "dropout": 0.2}


def test_choose_family_track_s(cfg):
    assert choose_family({"lr": 0.700, "hgb": 0.704, "mlp": 0.706}, cfg) == "hgb"
    assert choose_family({"lr": 0.7011, "hgb": 0.704, "mlp": 0.706}, cfg) == "lr"
    assert choose_family({"lr": 0.69, "hgb": 0.70, "mlp": 0.7051}, cfg) == "mlp"
    assert choose_family({"lr": 0.70, "hgb": 0.70}, cfg) == "lr"


def test_failed_configuration_is_excluded(scfg, ctx, monkeypatch):
    import apc.selection as sel_mod
    from apc.models import FitFailure
    real = sel_mod.fit_predict

    def flaky(c, family, hp, *a, **k):
        if family == "lr" and hp["C"] == 0.1:
            raise FitFailure("forced")
        return real(c, family, hp, *a, **k)
    monkeypatch.setattr(sel_mod, "fit_predict", flaky)
    scores, configs, failed, _ = develop(ctx, "lr", "B")
    assert list(failed) == [0] and all(ci != 0 for ci, _ in scores)
    assert choose("lr", scores, configs, scfg)[0] == (1, None)


# ---------------------------------------------------------------------------------------------------------------
# Dc and Dm: identical rows, splits, targets and shared feature values; exactly two extra cosine columns
# ---------------------------------------------------------------------------------------------------------------

def test_dc_dm_identity(scfg, ctx, monkeypatch):
    store = ctx.store
    for spec in fold_specs(scfg) + window_specs(scfg):
        FIT = fit_rows(ctx.tab, scfg, spec["origin"])
        EV = block_rows(ctx.tab, spec["block"])
        for kind in ("linear", "tree"):
            pm = Prep(scfg, "Dm", kind).fit(store, FIT)
            pc = Prep(scfg, "Dc", kind).fit(store, FIT)
            assert pc.columns[: len(pm.columns)] == pm.columns
            assert pc.columns[len(pm.columns):] == ["cos_older", "cos_recent"]
            for rows in (FIT, EV):
                Xm, Xc = pm.transform(store, rows), pc.transform(store, rows)
                assert Xc.shape == (len(rows), Xm.shape[1] + 2)
                np.testing.assert_array_equal(Xc[:, : Xm.shape[1]], Xm)
            # shared learned preprocessing is identical
            assert {k: v for k, v in pc.params.items() if not k.startswith("cos_")}.keys() == pm.params.keys()
            for k in pm.params:
                for kk in pm.params[k]:
                    np.testing.assert_array_equal(np.asarray(pm.params[k][kk]), np.asarray(pc.params[k][kk]))
    # the production selection and assessment code uses the same fitting rows, scored rows and targets for both
    rec = []
    monkeypatch.setattr(Context, "record", lambda self, **kw: rec.append(kw))
    _, _, _, dev_m = develop(ctx, "lr", "Dm", configs=[{"C": 1.0}])
    _, _, _, dev_c = develop(ctx, "lr", "Dc", configs=[{"C": 1.0}])
    np.testing.assert_array_equal(dev_m["rows"], dev_c["rows"])
    fit_m = [(r["fold"], r["fit_rows_sha256"]) for r in rec if r["arm"] == "Dm"]
    fit_c = [(r["fold"], r["fit_rows_sha256"]) for r in rec if r["arm"] == "Dc"]
    assert fit_m == fit_c and len(fit_m) == 3
    am = assess(ctx, "lr", "Dm", {"C": 1.0})
    ac = assess(ctx, "lr", "Dc", {"C": 1.0})
    assert [w["fit_rows_sha256"] for w in am["windows"]] == [w["fit_rows_sha256"] for w in ac["windows"]]
    np.testing.assert_array_equal(am["origin"], ac["origin"])


# ---------------------------------------------------------------------------------------------------------------
# Test 9: every assessment row predicted exactly once, by the model of its own window origin
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("family,arm,hp,ck,seed", [
    ("lr", "D", {"C": 1.0}, None, None),
    ("hgb", "Dc", {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 20}, 20, None),
    ("mlp", "D", {"hidden": (8,), "learning_rate": 1e-3, "dropout": 0.0}, 2, 101),
])
def test_09_prediction_once(scfg, ctx, family, arm, hp, ck, seed):
    res = assess(ctx, family, arm, hp, checkpoint=ck, seed=seed)
    A = assessment_rows(ctx.tab, scfg)
    assert len(res["pred"]) == len(A) and np.all(np.isfinite(res["pred"]))
    origin_of_block = {w["block"]: w["origin"] for w in window_specs(scfg)}
    expect = np.array([origin_of_block[int(b)] for b in ctx.tab["block"][A]])
    np.testing.assert_array_equal(res["origin"], expect)
    assert [w["window"] for w in res["windows"]] == [1, 2, 3, 4, 5, 6]
    for w in res["windows"]:
        assert w["fit_latest_closing"] < w["origin"]
        assert w["fit_rows_sha256"] == index_hash(fit_rows(ctx.tab, scfg, w["origin"]))


def test_09_second_prediction_is_refused(scfg, synth):
    c = Context(scfg, None, table=synth[0])
    c.windows = c.windows + [c.windows[0]]
    with pytest.raises(AssertionError, match="predicted twice"):
        assess(c, "lr", "A", {"C": 1.0})


# ---------------------------------------------------------------------------------------------------------------
# Test 5 on synthetic data (the real-data run is `python -m apc negative-control`)
# ---------------------------------------------------------------------------------------------------------------

def test_05_negative_control_synthetic(scfg, synth):
    tab = permute_within_blocks(synth[0], 20181105, float(scfg["data"]["negative_retention"]))
    assert np.array_equal(np.bincount(tab["block"], weights=tab["y"]),
                          np.bincount(synth[0]["block"], weights=synth[0]["y"]))
    c = Context(scfg, None, table=tab)
    fold = [f for f in c.folds if f["fold"] == 3]
    EV = block_rows(tab, fold[0]["block"])
    npos = int(tab["y"][EV].sum())
    nneg = len(EV) - npos
    se0 = np.sqrt((npos + nneg + 1) / (12.0 * npos * nneg))       # AUC standard error under H0 (Mann-Whitney)
    tol = max(float(scfg["negative_control"]["tolerance"]), 4 * se0)
    out = []
    for arm, rep in [("S", None), ("A", None), ("B", None), ("C", None), ("Dm", None), ("Dc", None), ("D", None),
                     ("Dc_sh", 1), ("Dsh", 1)]:
        scores, _, failed, _ = develop(c, "lr", arm, rep, grid("lr", scfg), folds=fold)
        assert not failed
        out += list(scores.values())
    scores, _, failed, _ = develop(c, "hgb", "D", None, grid("hgb", scfg), folds=fold)
    out += list(scores.values())
    assert max(abs(s - 0.5) for s in out) <= tol, (out, tol)
    # the unpermuted data carry signal, so the control is not vacuous
    c0 = Context(scfg, None, table=synth[0])
    s0, _, _, _ = develop(c0, "lr", "Dc", None, [{"C": 1.0}], folds=fold)
    assert list(s0.values())[0] > 0.5 + tol


# ---------------------------------------------------------------------------------------------------------------
# Guard: no genuine assessment outcomes in this phase
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [
    ["select", "--track", "P", "--dataset", "real"],
    ["assess", "--selection-run", "x", "--dataset", "real"],
    ["evaluate", "--assessment-run", "x", "--dataset", "real"],
])
def test_real_data_guard(argv, monkeypatch):
    from apc.cli import main
    monkeypatch.delenv("APC_DATA_DIR", raising=False)
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert "--owner-approved" in str(e.value)
