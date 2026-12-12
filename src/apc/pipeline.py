"""Track orchestration (protocol 7.2), assessment and evaluation (sections 8-10)."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from .bootstrap import CONTRASTS, paired_cluster_bootstrap, interpret
from .metrics import per_stratum, population_metrics, sauc
from .models import grid
from .selection import Context, assess, constant_baseline, evaluate_fixed, select
from .splits import assessment_rows, seen_in_fit, window_specs

LR_ARMS = ["A", "B", "C", "Dm", "Dc", "D"]
HGB_ARMS = ["C", "Dm", "Dc", "D"]
LABEL_REAL = "protocol-locked re-analysis of previously explored data"
LABEL_SYNTH = "synthetic smoke data (planted effect; not a result)"


# -------------------------------------------------------------------------------------------------------------
# Selection
# -------------------------------------------------------------------------------------------------------------

FALLBACK_STEPS = {   # protocol 12.2 fallback order; applied in sequence, steps 1..k
    1: ("drop S-W and S-HOT", {"drop_sensitivity": ["S-W", "S-HOT"]}),
    2: ("MLP grid -> hidden (64) only", {"mlp_hidden_64_only": True}),
    3: ("drop the MLP family", {"drop_mlp": True}),
    4: ("HGB grid -> learning rate 0.1 only", {"hgb_lr_0_1_only": True}),
    5: ("drop HGB C", {"hgb_arms": ["Dm", "Dc", "D"]}),
    6: ("Dsh replicates 5 -> 3", {"Dsh_replicates": 3}),
    7: ("Dc_sh replicates 5 -> 3", {"Dc_sh_replicates": 3}),
}


def fallback_from_steps(k: int) -> dict:
    """The combined settings of fallback steps 1..k (k = 0: none)."""
    if not 0 <= k <= len(FALLBACK_STEPS):
        raise ValueError(f"fallback steps must be 0..{len(FALLBACK_STEPS)}")
    fb = {}
    for s in range(1, k + 1):
        fb.update(FALLBACK_STEPS[s][1])
    return fb


def select_tracks(ctx: Context, tracks, prior: dict | None = None, fallback: dict | None = None,
                  stage: str = "full") -> tuple:
    """Returns (selection summary, development predictions). `prior` = selection summaries of earlier runs (for
    --track S). `fallback` = applied fallback steps of protocol 12.2 (logged deviations).
    stage="tuning" (Track P only): the 96 tuning fits (8 arms x C grid x 3 folds) and the 3 slot-only fits; swap
    replicates 2..R are left pending for a later full run, which reuses these fits (`--resume-from`)."""
    cfg = ctx.cfg
    R = int(cfg["swap"]["replicates"])
    fb = fallback or {}
    if stage not in ("full", "tuning"):
        raise ValueError(stage)
    if stage == "tuning" and list(tracks) != ["P"]:
        raise ValueError("the tuning stage belongs to Track P alone")
    sel, dev = dict(prior or {}), {}
    if "P" in tracks:
        for a in LR_ARMS:
            r = select(ctx, "lr", a)
            dev[f"lr_{a}"], dev["rows"] = r.pop("dev_pred"), r.pop("dev_rows")
            sel[f"lr_{a}"] = r
        for a in ("Dc_sh", "Dsh"):
            reps = min(R, fb.get(f"{a}_replicates", R))
            r = select(ctx, "lr", a, rep=1)
            dev[f"lr_{a}_r1"] = r.pop("dev_pred")
            r.pop("dev_rows")
            r["replicate_dev_sauc"] = {1: r["dev_sauc"]}
            if stage == "tuning":
                r["replicates"], r["replicates_pending"] = 1, list(range(2, reps + 1))
                sel[f"lr_{a}"] = r
                continue
            for rep in range(2, reps + 1):
                s, p, _ = evaluate_fixed(ctx, "lr", a, r["hp"], rep=rep)
                r["replicate_dev_sauc"][rep] = s
                dev[f"lr_{a}_r{rep}"] = p
            r["replicates"] = reps
            sel[f"lr_{a}"] = r
        hp_s = {"C": float(cfg["models"]["lr"]["slot_only_C"])}
        s, p, rows = evaluate_fixed(ctx, "lr", "S", hp_s)
        sel["lr_S"] = {"family": "lr", "arm": "S", "hp": hp_s, "checkpoint": None, "dev_sauc": s, "fixed": True}
        dev["lr_S"], dev["rows"] = p, rows
        if stage == "tuning":
            sel["track_P_stage"] = "tuning (swap replicates 2..R pending; not usable for assessment)"
        else:
            sel["precision_note"] = precision_note(ctx, dev)
            ctx.log(f"precision note (development, not used for any decision): {sel['precision_note']}")
    if "robust" in tracks:
        for a in fb.get("hgb_arms", HGB_ARMS):
            r = select(ctx, "hgb", a, configs=_hgb_configs(cfg, fb))
            dev[f"hgb_{a}"], dev["rows"] = r.pop("dev_pred"), r.pop("dev_rows")
            sel[f"hgb_{a}"] = r
    if "S" in tracks:
        fam = {}
        if "lr_D" in sel:
            fam["lr"] = sel["lr_D"]["dev_sauc"]
        if "hgb_D" in sel:
            fam["hgb"] = sel["hgb_D"]["dev_sauc"]
        if not fb.get("drop_mlp"):
            r = select(ctx, "mlp", "D", configs=_mlp_configs(cfg, fb))
            dev["mlp_D"], dev["rows"] = r.pop("dev_pred"), r.pop("dev_rows")
            sel["mlp_D"] = r
            fam["mlp"] = r["dev_sauc"]
        winner = choose_family(fam, cfg)
        sel["track_S"] = {"family_dev_sauc": fam, "winner": winner, "rule": "cheapest family within eps_fam"}
        ctx.log(f"Track S winner: {winner} {fam}")
    return sel, dev


def choose_family(fam: dict, cfg) -> str:
    """Track S (protocol 7.4): cheapest family (LR < HGB < MLP) within eps_fam of the best family's development
    sAUC."""
    order = cfg["selection"]["family_order"]
    top = max(fam.values())
    eps = float(cfg["selection"]["eps_fam"])
    return min([f for f in fam if fam[f] >= top - eps], key=order.index)


def _hgb_configs(cfg, fb):
    g = grid("hgb", cfg)
    return [h for h in g if h["learning_rate"] == 0.1] if fb.get("hgb_lr_0_1_only") else g


def _mlp_configs(cfg, fb):
    g = grid("mlp", cfg)
    return [h for h in g if h["hidden"] == (64,)] if fb.get("mlp_hidden_64_only") else g


def precision_note(ctx: Context, dev: dict) -> dict:
    """Width of the paired article-bootstrap interval of Delta_cos on the development folds (protocol 10)."""
    rows = dev["rows"]
    y, s, art = ctx.y[rows], ctx.block[rows], ctx.tab["article"][rows]
    bs = paired_cluster_bootstrap({"Dc": dev["lr_Dc"], "Dm": dev["lr_Dm"]}, y, s, art,
                                  {"dev": np.ones(len(rows), bool)}, int(ctx.cfg["bootstrap"]["B"]),
                                  int(ctx.cfg["bootstrap"]["seed"]), contrasts={"cos": ("Dc", "Dm")})
    c = bs["cos|dev"]
    return {"delta_cos_dev": c["estimate"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
            "width": c["ci_high"] - c["ci_low"], "used_for_decisions": False}


# -------------------------------------------------------------------------------------------------------------
# Assessment
# -------------------------------------------------------------------------------------------------------------

def assess_all(ctx: Context, sel: dict) -> dict:
    """Every assessment prediction of protocol 7.2, once per row and (arm, replicate or seed)."""
    preds = {}
    hashes = {}
    origin = {}

    def put(key, res):
        preds[key] = res["pred"]
        hashes[key] = res["windows"]
        origin[key] = res["origin"]

    for a in ["S"] + LR_ARMS:
        s = sel[f"lr_{a}"]
        rel = tuple(range(1, int(sel["lr_Dsh"]["replicates"]) + 1)) if a == "D" else ()
        res = assess(ctx, "lr", a, s["hp"], rel_reps=rel)
        put(f"lr_{a}", res)
        for r, p in res["rel"].items():
            preds[f"lr_D_rel_r{r}"] = p
    for a in ("Dc_sh", "Dsh"):
        s = sel[f"lr_{a}"]
        for r in range(1, int(s["replicates"]) + 1):
            put(f"lr_{a}_r{r}", assess(ctx, "lr", a, s["hp"], rep=r))
    for a in HGB_ARMS:
        if f"hgb_{a}" in sel:
            s = sel[f"hgb_{a}"]
            put(f"hgb_{a}", assess(ctx, "hgb", a, s["hp"], checkpoint=s["checkpoint"]))
    if "mlp_D" in sel:
        s = sel["mlp_D"]
        for seed in ctx.cfg["models"]["mlp"]["seeds"]:
            put(f"mlp_D_s{seed}", assess(ctx, "mlp", "D", s["hp"], checkpoint=s["checkpoint"], seed=int(seed)))
    preds["K"] = constant_baseline(ctx)
    first = next(iter(origin.values()))
    if any(not np.array_equal(o, first) for o in origin.values()):
        raise AssertionError("assessment rows scored from different origins across arms")
    return {"preds": preds, "model_hashes": hashes, "origin": first}


# -------------------------------------------------------------------------------------------------------------
# Evaluation
# -------------------------------------------------------------------------------------------------------------

def arm_view(preds: dict, sel: dict) -> dict:
    """Map stored prediction keys to the arm names used by the contrasts (lists for replicates and seeds)."""
    out = {a: preds[f"lr_{a}"] for a in ["S"] + LR_ARMS}
    for a in ("Dc_sh", "Dsh"):
        out[a] = [preds[k] for k in sorted(preds, key=_repnum) if k.startswith(f"lr_{a}_r")]
    rel = [preds[k] for k in sorted(preds, key=_repnum) if k.startswith("lr_D_rel_r")]
    if rel:
        out["D_rel"] = rel
    for a in HGB_ARMS:
        if f"hgb_{a}" in preds:
            out[f"hgb_{a}"] = preds[f"hgb_{a}"]
    mlp = [preds[k] for k in sorted(preds) if k.startswith("mlp_D_s")]
    if mlp:
        out["mlp_D"] = mlp
    w = sel.get("track_S", {}).get("winner")
    if w:
        out["winner"] = {"lr": out["D"], "hgb": out.get("hgb_D"), "mlp": out.get("mlp_D")}[w]
    return out


def _repnum(k):
    tail = k.rsplit("_r", 1)[-1]
    return (k.rsplit("_r", 1)[0], int(tail) if tail.isdigit() else 0)


def evaluate(ctx: Context, sel: dict, preds: dict, B=None, label=LABEL_REAL) -> dict:
    cfg = ctx.cfg
    tab = ctx.tab
    A = assessment_rows(tab, cfg)
    y, art, blk = ctx.y[A], tab["article"][A], tab["block"][A]
    omega = tab["omega"][A]
    seen = seen_in_fit(tab, cfg)[A]
    empty = ctx.store.pop["pop_cb_empty"][A].astype(bool)
    prof = ctx.donors.recipient[A]
    real = ctx.donors.real_donor[A]
    slices = {"all": np.ones(len(A), bool), "seen": seen, "unseen": ~seen, "profile": prof, "no_profile": ~prof,
              "real_donor": prof & real,
              "seen_nonempty": seen & ~empty, "seen_empty": seen & empty,
              "unseen_nonempty": ~seen & ~empty, "unseen_empty": ~seen & empty}
    for w in window_specs(cfg):
        slices[f"w{w['window']}"] = blk == w["block"]
    arms = arm_view(preds, sel)
    B = int(cfg["bootstrap"]["B"] if B is None else B)
    seed = int(cfg["bootstrap"]["seed"])
    t0 = time.perf_counter()
    boot_arms = {k: v for k, v in arms.items() if k != "K"}
    bs = paired_cluster_bootstrap(boot_arms, y, blk, art, slices, B, seed, CONTRASTS)
    ctx.log(f"article bootstrap B={B}: {time.perf_counter() - t0:.1f}s")
    # proxy-cluster sensitivity (first_click_date; rows without history are singletons)
    fcd = tab["first_click"][A].astype(np.int64)
    proxy = np.where(fcd != 0, fcd, -(np.arange(len(A)) + 1))
    core = {k: arms[k] for k in ("Dc", "Dm", "D", "C")}
    bs_proxy = paired_cluster_bootstrap(core, y, blk, proxy, {"all": slices["all"]}, B, seed,
                                        {"cos": CONTRASTS["cos"], "pers": CONTRASTS["pers"]})
    # leave-one-window-out
    lowo = {}
    for w in window_specs(cfg):
        m = blk != w["block"]
        v = {a: _sauc_member(arms[a], y, blk, m) for a in ("Dc", "Dm", "D", "C")}
        lowo[f"w{w['window']}"] = {"cos": v["Dc"] - v["Dm"], "pers": v["D"] - v["C"]}
    dm = float(cfg["interpretation"]["delta_min"])
    interp = {}
    for c in ("cos", "pers"):
        for s in ("all", "unseen"):
            b = bs[f"{c}|{s}"]
            interp[f"{c}|{s}"] = interpret(b["ci_low"], b["ci_high"], dm)
    unseen_support = {"articles": int(len(np.unique(art[~seen]))), "positives": int(y[~seen].sum())}
    unseen_support["supported"] = bool(unseen_support["articles"] >= int(cfg["interpretation"]["unseen_min_articles"])
                                       and unseen_support["positives"] >= int(cfg["interpretation"]
                                                                              ["unseen_min_positives"]))
    per_window = {a: per_stratum(y, _first(arms[a]), blk) for a in arms if not isinstance(arms[a], list)}
    pop = {a: population_metrics(y, _first(arms[a]), blk, omega, float(cfg["data"]["negative_retention"]))
           for a in ("K", "S", "Dm", "Dc", "D", "winner") if a in arms}
    counts = {name: _counts(y, art, omega, m) for name, m in slices.items()}
    ident = {f"w{w['window']}": {"profile_rows": int((prof & (blk == w["block"])).sum()),
                                 "identity_rows": int((prof & ~real & (blk == w["block"])).sum())}
             for w in window_specs(cfg)}
    ident["all"] = {"profile_rows": int(prof.sum()), "identity_rows": int((prof & ~real).sum())}
    return {"label": label, "bootstrap": bs, "proxy_bootstrap": bs_proxy, "leave_one_window_out": lowo,
            "interpretation": interp, "unseen_support": unseen_support, "per_window": per_window,
            "population": pop, "counts": counts, "identity": ident,
            "swap_replicate_spread": {a: [float(sauc(y, p, blk)) for p in arms[a]] for a in ("Dc_sh", "Dsh")},
            "mlp_seed_sauc": [float(sauc(y, p, blk)) for p in arms.get("mlp_D", [])],
            "dev_selection": {k: {kk: v[kk] for kk in ("hp", "checkpoint", "dev_sauc") if kk in v}
                              for k, v in sel.items() if isinstance(v, dict) and "dev_sauc" in v}}


def _first(p):
    return p[0] if isinstance(p, list) else p


def _sauc_member(p, y, s, m):
    ps = p if isinstance(p, list) else [p]
    return float(np.mean([sauc(y[m], q[m], s[m]) for q in ps]))


def _counts(y, art, omega, m):
    return {"rows": int(m.sum()), "positives": int(y[m].sum()), "negatives": int((y[m] == 0).sum()),
            "omega_sum": float(omega[m].sum()), "articles": int(len(np.unique(art[m])))}


def write_result_tables(ev: dict, out_dir: Path, run_id: str, sel: dict) -> None:
    """Aggregate CSVs of artifact contract section 5 (paired gains, calibration bins)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = {"cos": "primary", "pers": "secondary"}
    with open(out_dir / "paired-gains-v1.0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["contrast", "slice", "estimate", "ci_low", "ci_high", "se", "share_le_0", "dropped", "n_rows",
                    "n_pos", "n_neg", "n_articles", "B", "seed", "label", "run_id"])
        for key, v in sorted(ev["bootstrap"].items()):
            if key.startswith("auc:"):
                continue
            c, s = key.split("|")
            n = ev["counts"].get(s, {})
            w.writerow([c, s, v["estimate"], v["ci_low"], v["ci_high"], v["se"], v["share_le_0"], v["dropped"],
                        n.get("rows"), n.get("positives"), n.get("negatives"), n.get("articles"), v["B"], v["seed"],
                        labels.get(c, "secondary" if not c.startswith(("cap", "rel")) else "diagnostic"), run_id])
    with open(out_dir / "calibration-bins-v1.0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "bin", "p_low", "p_high", "mean_pred", "obs_rate", "weight_sum", "n_rows", "n_pos"])
        for arm, m in ev["population"].items():
            for b in m["reliability"]:
                w.writerow([arm, b["bin"], b["p_low"], b["p_high"], b["mean_pred"], b["obs_rate"], b["weight_sum"],
                            b["n_rows"], b["n_pos"]])
