"""Staged Track P selection (owner decision F4, option c): the tuning stage runs exactly the 96 tuning fits and the 3
slot-only fits; a later full run reuses them through the fit cache and equals a one-shot run. Also the timing-only
re-projection arithmetic."""
import json

import numpy as np
import pytest

import apc.selection as sel_mod
from apc.cli import _flatten, _strip_timing, digest
from apc.models import FitFailure
from apc.pipeline import FALLBACK_STEPS, fallback_from_steps, select_tracks
from apc.selection import Context, FitCache

PROV = {"code_sha256": "c", "config_sha256": "k", "split_id": "s", "lock_sha256": "l", "data_id": "d",
        "dataset": "synthetic", "config_file_sha256": "f"}


def _ctx(cfg, synth, cache):
    return Context(cfg, None, table=synth[0], fit_cache=cache)


def _stub(calls):
    """Cheap deterministic stand-in for a fit: counts calls, scores are a fixed projection of the scored rows."""
    def fit_predict(ctx, family, hp, Xf, yf, Xe, prep, seed=None, checkpoints=None):
        calls.append((family, hp.get("C")))
        w = np.random.default_rng(int(1000 * hp["C"])).normal(size=Xe.shape[1])
        return {None: 1.0 / (1.0 + np.exp(-(Xe @ w) * 0.01))}, {"n_iter": 1, "converged": True}, None
    return fit_predict


def test_tuning_stage_runs_99_fits_and_resume_runs_24(cfg, synth, tmp_path, monkeypatch):
    """Protocol 12.1 counts on the frozen grid: 8 arms x 4 C_lr x 3 folds + 3 slot-only fits; then 2 swap arms x
    replicates 2-5 x 3 folds, with the 99 earlier fits reused and none refitted."""
    calls = []
    monkeypatch.setattr(sel_mod, "fit_predict", _stub(calls))
    c1 = FitCache(tmp_path / "t", {}, PROV)
    sel, _ = select_tracks(_ctx(cfg, synth, c1), ["P"], stage="tuning")
    n_c, R = len(cfg["models"]["lr"]["C_grid"]), int(cfg["swap"]["replicates"])
    assert (n_c, R) == (4, 5)
    assert len(calls) == c1.new == 8 * n_c * 3 + 3 == 99 and c1.reused == 0
    assert sel["lr_Dsh"]["replicates_pending"] == [2, 3, 4, 5] and "track_P_stage" in sel
    assert "precision_note" not in sel
    calls.clear()
    c2 = FitCache(tmp_path / "f", {"t": tmp_path / "t"}, PROV)
    sel2, _ = select_tracks(_ctx(cfg, synth, c2), ["P"])
    assert c2.reused == 99 and c2.new == len(calls) == 2 * (R - 1) * 3 == 24
    assert all(fam == "lr" for fam, _ in calls)
    assert sel2["lr_Dc_sh"]["replicates"] == R and "track_P_stage" not in sel2


def test_staged_selection_equals_one_shot(scfg, synth, tmp_path):
    """Real fits (reduced grid): tuning stage + resumed full run == one uninterrupted run, bit for bit."""
    one, dev_one = select_tracks(_ctx(scfg, synth, None), ["P"])
    c1 = FitCache(tmp_path / "t", {}, PROV)
    select_tracks(_ctx(scfg, synth, c1), ["P"], stage="tuning")
    c2 = FitCache(tmp_path / "f", {"t": tmp_path / "t"}, PROV)
    two, dev_two = select_tracks(_ctx(scfg, synth, c2), ["P"])
    n_c, R = len(scfg["models"]["lr"]["C_grid"]), int(scfg["swap"]["replicates"])
    assert c1.new == 8 * n_c * 3 + 3 and c2.reused == c1.new and c2.new == 2 * (R - 1) * 3
    assert digest(_strip_timing(one)) == digest(_strip_timing(two))
    assert digest(_flatten(dev_one)) == digest(_flatten(dev_two))


def test_resume_refuses_other_provenance(tmp_path):
    FitCache(tmp_path / "a", {}, PROV)
    with pytest.raises(SystemExit, match="code_sha256"):
        FitCache(tmp_path / "b", {"a": tmp_path / "a"}, {**PROV, "code_sha256": "other"})
    with pytest.raises(SystemExit, match="no fit cache"):
        FitCache(tmp_path / "c", {"x": tmp_path / "missing"}, PROV)


def test_cached_fit_on_other_rows_is_refused(tmp_path):
    c = FitCache(tmp_path / "a", {}, PROV)
    c.put("lr-D-x", 1, "fit", "ev", {None: np.zeros(3)}, {"seconds": 1.0})
    r = FitCache(tmp_path / "b", {"a": tmp_path / "a"}, PROV)
    out, rec, src = r.get("lr-D-x", 1, "fit", "ev")
    assert src == "a" and rec == {"seconds": 1.0} and list(out) == [None]
    with pytest.raises(SystemExit, match="other rows"):
        r.get("lr-D-x", 1, "fit", "other")


def test_cached_failure_is_reused_without_refit(scfg, synth, tmp_path, monkeypatch):
    real = sel_mod.fit_predict

    def flaky(c, family, hp, *a, **k):
        if family == "lr" and hp["C"] == 0.1:
            raise FitFailure("forced")
        return real(c, family, hp, *a, **k)
    monkeypatch.setattr(sel_mod, "fit_predict", flaky)
    c1 = FitCache(tmp_path / "t", {}, PROV)
    s1 = sel_mod.select(_ctx(scfg, synth, c1), "lr", "B")
    assert list(s1["failures"].values()) == ["forced"]

    def refuse(*a, **k):
        raise AssertionError("a cached fit was refitted")
    monkeypatch.setattr(sel_mod, "fit_predict", refuse)
    c2 = FitCache(tmp_path / "f", {"t": tmp_path / "t"}, PROV)
    s2 = sel_mod.select(_ctx(scfg, synth, c2), "lr", "B")
    assert c2.new == 0 and c2.reused == c1.new
    assert s2["failures"] == s1["failures"] and s2["hp"] == s1["hp"] and s2["dev_sauc"] == s1["dev_sauc"]


def test_assess_refuses_tuning_stage_selection(tmp_path, monkeypatch):
    from apc.cli import main
    monkeypatch.setenv("APC_OUTPUT_DIR", str(tmp_path))
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "selection.json").write_text(json.dumps({"track_P_stage": "tuning"}))
    with pytest.raises(SystemExit, match="tuning stage"):
        main(["assess", "--selection-run", "t", "--dataset", "synthetic", "--allow-dirty"])


def test_tuning_stage_is_track_p_only(cfg, synth):
    with pytest.raises(ValueError):
        select_tracks(_ctx(cfg, synth, None), ["P", "robust"], stage="tuning")


def test_fallback_steps_follow_protocol_order():
    assert fallback_from_steps(0) == {}
    assert [FALLBACK_STEPS[k][0].split()[0] for k in range(1, 8)] == ["drop", "MLP", "drop", "HGB", "drop", "Dsh",
                                                                      "Dc_sh"]
    fb = fallback_from_steps(7)
    assert fb["drop_mlp"] and fb["hgb_lr_0_1_only"] and fb["hgb_arms"] == ["Dm", "Dc", "D"]
    assert fb["Dsh_replicates"] == fb["Dc_sh_replicates"] == 3
    assert "Dsh_replicates" not in fallback_from_steps(5)
    with pytest.raises(ValueError):
        fallback_from_steps(8)


def _manifest(seconds_of, rows):
    roles = [{"role": r[:-1], "id": int(r[-1]), "fit_rows": n} for r, n in rows.items()]
    fits = []
    for arm in ["A", "B", "C", "Dm", "Dc", "D", "Dc_sh", "Dsh"]:
        for C in (0.01, 0.1, 1.0, 10.0):
            for k in (1, 2, 3):
                fits.append({"stage": "develop", "family": "lr", "arm": arm, "hp": {"C": C}, "fold": k,
                             "fit_rows": rows[f"fold{k}"], "seconds": seconds_of(arm, C, rows[f"fold{k}"])})
    for k in (1, 2, 3):
        fits.append({"stage": "develop", "family": "lr", "arm": "S", "hp": {"C": 1.0}, "fold": k,
                     "fit_rows": rows[f"fold{k}"], "seconds": seconds_of("S", 1.0, rows[f"fold{k}"])})
    wall = sum(f["seconds"] for f in fits) + 100 + 54   # + load and context + preprocessing
    return {"fits": fits, "wall_seconds": wall, "stage_seconds": {"load": 40.0, "context": 60.0}, "roles": roles}


def test_reproject_known_answer(cfg):
    """Linear-in-rows LR times (beta = 1): every component has a closed form."""
    from apc.budget import reproject
    rows = {"fold1": 1000, "fold2": 2000, "fold3": 3000, **{f"window{k}": 3000 + 1000 * k for k in range(1, 7)}}
    man = _manifest(lambda arm, C, n: n / 100.0, rows)     # 10 s per 1000 rows, every arm and C
    pilots = {"lr": {"fit_rows_by_origin": rows}, "hgb": {"seconds_fit_total": 60.0},
              "mlp": {"seconds_fit_total": 30.0}}
    sel_C = {**{a: 0.1 for a in ["A", "B", "C", "Dm", "Dc", "D", "Dc_sh", "Dsh"]}, "S": 1.0}   # S: slot_only_C
    res = reproject(cfg, man, sel_C, pilots, {"t": 0.0}, 0.0)
    assert res["lr_beta"] == 1.0
    p0 = res["ladder"][0]
    win = sum(rows[f"window{k}"] for k in range(1, 7)) / 100.0          # one LR arm over all six windows: 330 s
    dev = 60.0                                                           # one LR arm over the three folds
    h = p0["remaining_hours"]
    assert h["lr_swap_dev_replicates"] * 3600 == pytest.approx(2 * 4 * dev, abs=2)
    assert h["lr_assessment"] * 3600 == pytest.approx(7 * win, abs=2)
    assert h["lr_swap_assessment"] * 3600 == pytest.approx(10 * win, abs=2)
    sens = 4 * rows["window6"] / 100.0 + 4 * win * (1 + 1 + 2 + 1) + 5 * win
    assert h["lr_sensitivity"] * 3600 == pytest.approx(sens, abs=2)
    # 4 arms x 8 configs, each summed over folds of 1000 + 2000 + 3000 rows = 2 x the fold-3 pilot
    assert h["hgb_selection"] * 3600 == pytest.approx(4 * 8 * 2 * 60.0, abs=2)
    assert h["mlp_selection"] * 3600 == pytest.approx(8 * 3 * 2 * 30.0, abs=2)
    assert p0["remaining_fit_count"] == 589 - 99
    assert h["load_and_context_4_commands"] * 3600 == pytest.approx(400, abs=2)
    # the ladder removes work in the prescribed order
    tot = [p["projected_total_hours"] for p in res["ladder"]]
    assert all(a >= b for a, b in zip(tot, tot[1:]))
    assert res["ladder"][1]["remaining_fits"]["lr_sensitivity"] == 154 - 72
    assert res["ladder"][3]["remaining_fits"]["mlp_selection"] == 0
    assert res["ladder"][7]["remaining_fits"]["lr_swap_dev"] == 2 * 2 * 3
    assert res["decision"]["within_budget"] and res["decision"]["fallback_steps"] == 0


def test_reproject_growth_exponent_and_data_guard(cfg):
    """Quadratic LR times give the common beta = 2; a pilot from other data is refused."""
    from apc.budget import reproject
    rows = {"fold1": 1000, "fold2": 2000, "fold3": 3000, **{f"window{k}": 3000 + 1000 * k for k in range(1, 7)}}
    man = _manifest(lambda arm, C, n: (1 + C) * (n / 1000.0) ** 2, rows)
    pilots = {"lr": {"fit_rows_by_origin": rows}, "hgb": {"seconds_fit_total": 60.0},
              "mlp": {"seconds_fit_total": 30.0}}
    sel_C = {**{a: 0.1 for a in ["A", "B", "C", "Dm", "Dc", "D", "Dc_sh", "Dsh"]}, "S": 1.0}
    res = reproject(cfg, man, sel_C, pilots, {"t": 0.0}, 0.0)
    assert res["lr_beta"] == pytest.approx(2.0)
    assert res["lr_window6_seconds"]["D"] == pytest.approx(1.1 * 9.0 ** 2, rel=1e-6)
    with pytest.raises(ValueError, match="different fitting rows"):
        reproject(cfg, man, sel_C, {**pilots, "lr": {"fit_rows_by_origin": {**rows, "fold3": 2999}}},
                  {"t": 0.0}, 0.0)
