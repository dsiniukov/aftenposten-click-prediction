"""Aggregate result tables (artifact contract 5 and 6) from the outputs of the evaluation, assessment and sensitivity
runs. Reads run JSON files only: no row-level data, no model fitting. The same CSV files feed the print figures and
any future website component.

Disclosure rule (contract 6, class P1): a cell with fewer than 10 positives, 10 negatives or 3 articles is suppressed
(numbers blanked, `disclosure` = suppressed). Counts are never finer than a 2-hour block; no article keys appear."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from .bootstrap import CONTRASTS, interpret
from .config import Config
from .manifest import config_id

VERSION = "v1.0"
BASE_URL = "https://siniukov.com/aftenposten-click-prediction/"
LABEL = "protocol-locked re-analysis of previously explored data"
CONTRAST_LABEL = {"cos": "primary", "pers": "key secondary", "cap": "diagnostic", "rel": "diagnostic"}
CONTRAST_NAME = {"cos": "Δ_cos = sAUC(Dc) − sAUC(Dm)", "pers": "Δ_pers = sAUC(D) − sAUC(C)",
                 "cos_swap": "Δ_cos,swap = sAUC(Dc) − sAUC(Dc_sh)", "swap": "Δ_swap = sAUC(D) − sAUC(Dsh)",
                 "meta": "Δ_meta = sAUC(Dm) − sAUC(C)", "prof": "Δ_prof = sAUC(D) − sAUC(Dc)",
                 "ctx": "Δ_ctx = sAUC(A) − sAUC(S)", "pop": "Δ_pop = sAUC(B) − sAUC(A)",
                 "content": "Δ_content = sAUC(C) − sAUC(B)", "cos_hgb": "Δ_cos^HGB = sAUC(HGB Dc) − sAUC(HGB Dm)",
                 "pers_hgb": "Δ_pers^HGB = sAUC(HGB D) − sAUC(HGB C)", "cap": "Δ_cap = sAUC(Dsh) − sAUC(Dm)",
                 "rel": "Δ_rel = sAUC(D) − sAUC(D scored with swapped profiles)"}
MIN_POS, MIN_NEG, MIN_ART = 10, 10, 3            # P1 cell rule
SPARSE_POS, SPARSE_NEG, SPARSE_ART = 200, 200, 30  # protocol 5: "sparse, descriptive"


def _load(d: Path, name: str):
    with open(d / name) as fh:
        return json.load(fh)


def _suppressed(n_pos, n_neg, n_art) -> bool:
    return n_pos is not None and (n_pos < MIN_POS or n_neg < MIN_NEG or n_art < MIN_ART)


def _sparse(n_pos, n_neg, n_art, dropped=0, B=1) -> str:
    if n_pos is None:
        return ""
    if n_pos < SPARSE_POS or n_neg < SPARSE_NEG or n_art < SPARSE_ART or (dropped or 0) > 0.01 * B:
        return "sparse, descriptive"
    return ""


def _blank(row: dict, keep: tuple) -> dict:
    return {k: (v if k in keep else "") for k, v in row.items()}


def _write(path: Path, rows: list, columns: list) -> dict:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c, "")) for c in columns})
    return {"file": path.name, "rows": len(rows), "columns": columns}


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return ";".join(str(x) for x in v)
    return v


def arm_config_ids(cfg: Config, sel: dict) -> dict:
    """config_id of every assessed arm (the calls of selection.assess)."""
    ids = {}
    for a in ("S", "A", "B", "C", "Dm", "Dc", "D"):
        ids[a] = [config_id("lr", a, sel[f"lr_{a}"]["hp"], cfg)]
    for a in ("Dc_sh", "Dsh"):
        s = sel[f"lr_{a}"]
        ids[a] = [config_id("lr", a, s["hp"], cfg, rep=r) for r in range(1, int(s["replicates"]) + 1)]
    ids["D_rel"] = ids["D"]
    for a in ("C", "Dm", "Dc", "D"):
        if f"hgb_{a}" in sel:
            ids[f"hgb_{a}"] = [config_id("hgb", a, sel[f"hgb_{a}"]["hp"], cfg)]
    if "mlp_D" in sel:
        ids["mlp_D"] = [config_id("mlp", "D", sel["mlp_D"]["hp"], cfg, seed=int(s))
                        for s in cfg["models"]["mlp"]["seeds"]]
    return ids


def write_tables(cfg: Config, args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = cfg.output_dir()
    ev_dir, as_dir, se_dir = root / args.evaluation_run, root / args.assessment_run, root / args.sensitivity_run
    ev, ev_man = _load(ev_dir, "evaluation.json"), _load(ev_dir, "manifest.json")
    asm, as_man = _load(as_dir, "assessment.json"), _load(as_dir, "manifest.json")
    se, se_man = _load(se_dir, "sensitivity.json"), _load(se_dir, "manifest.json")
    if se_man.get("inputs", {}).get("assessment_run") != args.assessment_run:
        raise SystemExit("the sensitivity run was computed from another assessment run")
    data_ids = {m.get("data", {}).get("data_id") for m in (ev_man, as_man, se_man)}
    if len(data_ids) != 1:
        raise SystemExit(f"runs on different data: {data_ids}")
    sel = asm["selection"]
    ids = arm_config_ids(cfg, sel)
    dm = float(cfg["interpretation"]["delta_min"])
    run_ev, run_se = ev_man["run_id"], se_man["run_id"]
    written = []

    # --- paired gains (Figure 2) -------------------------------------------------------------------------------
    ident = ev["identity"]["all"]
    id_rate = ident["identity_rows"] / ident["profile_rows"] if ident["profile_rows"] else None
    rows = []
    for key in sorted(ev["bootstrap"]):
        if key.startswith("auc:"):
            continue
        c, s = key.split("|")
        v = ev["bootstrap"][key]
        n = ev["counts"].get(s, {})
        a, b = CONTRASTS[c]
        r = {"contrast": c, "definition": CONTRAST_NAME[c], "family": "hgb" if c.endswith("_hgb") else "lr",
             "slice": s, "estimate": v["estimate"], "ci_low": v["ci_low"], "ci_high": v["ci_high"], "se": v["se"],
             "share_le_0": v["share_le_0"], "dropped": v["dropped"], "n_rows": n.get("rows"),
             "n_pos": n.get("positives"), "n_neg": n.get("negatives"), "n_articles": n.get("articles"),
             "B": v["B"], "seed": v["seed"], "label": CONTRAST_LABEL.get(c, "secondary"),
             "interpretation": interpret(v["ci_low"], v["ci_high"], dm) if c in ("cos", "pers") and
             s in ("all", "unseen") else "",
             "identity_fallback_rate": id_rate if c in ("cos_swap", "swap") and s == "all" else "",
             "sparse_flag": _sparse(n.get("positives"), n.get("negatives"), n.get("articles"), v["dropped"],
                                    v["B"]),
             "disclosure": "ok", "run_id": run_ev,
             "config_ids": ids.get(a, []) + ids.get(b, []), "result_label": ev.get("label", LABEL)}
        if _suppressed(n.get("positives"), n.get("negatives"), n.get("articles")):
            r = _blank(r, ("contrast", "definition", "family", "slice", "label", "run_id", "result_label"))
            r["disclosure"] = "suppressed (P1 cell rule)"
        rows.append(r)
    cols = ["contrast", "definition", "family", "slice", "estimate", "ci_low", "ci_high", "se", "share_le_0",
            "dropped", "n_rows", "n_pos", "n_neg", "n_articles", "B", "seed", "label", "interpretation",
            "identity_fallback_rate", "sparse_flag", "disclosure", "run_id", "config_ids", "result_label"]
    written.append(_write(out / f"paired-gains-{VERSION}.csv", rows, cols))

    # --- arm metrics: discrimination and calibration side by side -----------------------------------------------
    pop = ev["population"]
    winner = sel.get("track_S", {}).get("winner")
    ext = {(e["arm"], e["scope"]): e for e in se["prediction_extremes"]}
    arms = sorted({k.split("|")[0][4:] for k in ev["bootstrap"] if k.startswith("auc:")},
                  key=lambda a: _ARM_ORDER.index(a) if a in _ARM_ORDER else 99)
    rows = []
    for a in arms + ["K"]:
        r = {"arm": a, "family": arm_family(a, winner),
             "winner_alias": "winner" if _is_winner(a, winner) else ""}
        for s in ("all", "seen", "unseen"):
            v = ev["bootstrap"].get(f"auc:{a}|{s}")
            r[f"sauc_{s}"] = v["estimate"] if v else (0.5 if a == "K" else "")
            r[f"sauc_{s}_ci_low"] = v["ci_low"] if v else ""
            r[f"sauc_{s}_ci_high"] = v["ci_high"] if v else ""
        pm = pop.get("winner" if _is_winner(a, winner) else a)
        for k in ("log_loss", "brier", "calibration_intercept", "calibration_slope", "ap_population",
                  "ap_sample", "base_rate_population"):
            r[k] = pm[k] if pm else ""
        e = ext.get((_ext_name(a), "assessment"))
        r.update(_extreme_cells(e))
        r["metrics_disclosure"] = "ok" if pm else ""
        if _extremes_suppressed(e) and pm:
            # Disclosure review 2026-12-09: with the public total weight and the 5 % retention, the Brier gap to an
            # arm without extremes estimates the suppressed count of extreme negatives to within a few percent.
            r["brier"] = ""
            r["metrics_disclosure"] = BRIER_WITHHELD
        r["config_ids"] = ids.get(a, [])
        r["run_id"] = run_ev
        rows.append(r)
    cols = ["arm", "family", "winner_alias", "sauc_all", "sauc_all_ci_low", "sauc_all_ci_high", "sauc_seen",
            "sauc_seen_ci_low", "sauc_seen_ci_high", "sauc_unseen", "sauc_unseen_ci_low", "sauc_unseen_ci_high",
            "log_loss", "brier", "calibration_intercept", "calibration_slope", "ap_population", "ap_sample",
            "base_rate_population", "share_above_0_99_sample_scale", "n_above_0_99_sample_scale",
            "threshold_population_scale", "extremes_disclosure", "metrics_disclosure", "config_ids", "run_id"]
    written.append(_write(out / f"arm-metrics-{VERSION}.csv", rows, cols))

    # --- prediction extremes on the sampled-data scale (assessment and development) -----------------------------
    rows = []
    for e in se["prediction_extremes"]:
        r = {"arm": e["arm"], "scope": e["scope"], "n_rows": e["n_rows"]}
        r.update(_extreme_cells(e))
        rows.append(r)
    cols = ["arm", "scope", "n_rows", "share_above_0_99_sample_scale", "n_above_0_99_sample_scale",
            "threshold_population_scale", "extremes_disclosure"]
    written.append(_write(out / f"prediction-extremes-{VERSION}.csv", rows, cols))

    # --- window and fold deltas (Figure 3a) ---------------------------------------------------------------------
    blocks = {b["block"]: b for b in se["split_timeline"]["blocks"]}
    rows = []
    sources = [("development", se["dev_folds"], [f"V{f['fold']}" for f in se["dev_folds"]["folds"]],
                {f"V{f['fold']}": f"b{f['validation_block']}" for f in se["dev_folds"]["folds"]}, run_se),
               ("assessment", ev, [f"w{o['id']}" for o in se["split_timeline"]["origins"] if o["role"] == "window"],
                {f"w{o['id']}": o["scored_block"] for o in se["split_timeline"]["origins"]
                 if o["role"] == "window"}, run_ev)]
    for role, src, names, blk_of, rid in sources:
        pooled = "dev_all" if role == "development" else "all"
        # the pooled row spans its period: first member block start to last member block end (design values)
        span = (min(blocks[blk_of[nm]]["start_utc"] for nm in names),
                max(blocks[blk_of[nm]]["end_utc"] for nm in names))
        for c in ("cos", "pers"):
            a, b = CONTRASTS[c]
            for nm in names + [pooled]:
                v = src["bootstrap"][f"{c}|{nm}"]
                n = src["counts"][nm]
                r = {"contrast": c, "window": nm if nm not in ("all", "dev_all") else f"pooled_{role}",
                     "role": role, "start_utc": blocks[blk_of[nm]]["start_utc"] if nm in blk_of else span[0],
                     "end_utc": blocks[blk_of[nm]]["end_utc"] if nm in blk_of else span[1],
                     "auc_a": src["bootstrap"][f"auc:{a}|{nm}"]["estimate"],
                     "auc_b": src["bootstrap"][f"auc:{b}|{nm}"]["estimate"], "delta": v["estimate"],
                     "ci_low": v["ci_low"], "ci_high": v["ci_high"], "n_pos": n["positives"],
                     "n_neg": n["negatives"], "n_articles": n["articles"],
                     "pair_weight": n["positives"] * n["negatives"],
                     "sparse_flag": _sparse(n["positives"], n["negatives"], n["articles"], v["dropped"], v["B"]),
                     "disclosure": "ok", "B": v["B"], "seed": v["seed"], "run_id": rid}
                if _suppressed(n["positives"], n["negatives"], n["articles"]):
                    r = _blank(r, ("contrast", "window", "role", "start_utc", "end_utc", "run_id"))
                    r["disclosure"] = "suppressed (P1 cell rule)"
                rows.append(r)
    cols = ["contrast", "window", "role", "start_utc", "end_utc", "auc_a", "auc_b", "delta", "ci_low", "ci_high",
            "n_pos", "n_neg", "n_articles", "pair_weight", "sparse_flag", "disclosure", "B", "seed", "run_id"]
    written.append(_write(out / f"window-deltas-{VERSION}.csv", rows, cols))

    # --- calibration bins (Figure 3b) ---------------------------------------------------------------------------
    rows = []
    for a, bins in se["calibration_bins"].items():
        e = ext.get((winner_arm(a, winner), "assessment"))
        last = max(int(b["bin"]) for b in bins)
        for b in bins:
            r = {"arm": a, "arm_resolved": winner_arm(a, winner), **{k: b[k] for k in
                 ("bin", "p_low", "p_high", "mean_pred", "obs_rate", "ci_low", "ci_high", "weight_sum", "n_rows",
                  "n_pos", "n_neg", "n_articles")}, "scale": "population (prior-corrected)", "disclosure": "ok",
                 "run_id": run_se}
            notes = []
            if int(b["bin"]) == 0:                       # the lowest and highest edges are single predictions
                r["p_low"] = ""
                notes.append("p_low withheld (single-row minimum)")
            if int(b["bin"]) == last:
                r["p_high"] = ""
                notes.append("p_high withheld (single-row maximum)")
            if _extremes_suppressed(e) and b["p_high"] > e["threshold_population_scale"]:
                # Disclosure review 2026-12-09: the bin's mean prediction times its weight bounds the suppressed
                # count of rows above 0.99 (sampled-data scale) to within about a fifth.
                r["mean_pred"] = ""
                notes.append(MEAN_WITHHELD)
            if notes:
                r["disclosure"] = ("partial; " if r["mean_pred"] == "" else "ok; ") + "; ".join(notes)
            if _suppressed(b["n_pos"], b["n_neg"], b["n_articles"]):
                r = _blank(r, ("arm", "arm_resolved", "bin", "scale", "run_id"))
                r["disclosure"] = "suppressed (P1 cell rule)"
            rows.append(r)
    cols = ["arm", "arm_resolved", "bin", "p_low", "p_high", "mean_pred", "obs_rate", "ci_low", "ci_high",
            "weight_sum", "n_rows", "n_pos", "n_neg", "n_articles", "scale", "disclosure", "run_id"]
    written.append(_write(out / f"calibration-bins-{VERSION}.csv", rows, cols))

    # --- split timeline (Figure 1) ------------------------------------------------------------------------------
    tl = se["split_timeline"]
    rows = []
    for b in tl["blocks"]:
        r = dict(b)
        r["disclosure"] = "ok"
        if _suppressed(b["positives"], b["negatives"], b["articles"]):
            r = _blank(r, tuple(k for k in b if not isinstance(b[k], int) or k == "block"))
            r["disclosure"] = "suppressed (P1 cell rule)"
        rows.append(r)
    cols = list(tl["blocks"][0].keys()) + ["disclosure"]
    written.append(_write(out / f"split-timeline-{VERSION}.csv", rows, cols))
    rows = [dict(o, disclosure="ok") for o in tl["origins"]]
    written.append(_write(out / f"split-origins-{VERSION}.csv", rows, list(tl["origins"][0].keys()) +
                          ["disclosure"]))

    # --- sensitivity analyses (Figure 4) -------------------------------------------------------------------------
    sb, rd, cnt = se["sensitivity"]["bootstrap"], se["sensitivity"]["readings"], se["sensitivity"]["counts"]
    rows = []
    for key in sorted(k for k in sb if not k.startswith("auc:") and "/" in k):
        an_c, s = key.split("|")
        an, c = an_c.split("/", 1)
        v, n, r0 = sb[key], cnt[s], rd.get(key, {})
        ref = sb.get(f"{c}|{s}")
        rows.append(_sens_row(an, c, s, v, n, r0, ref, "paired article bootstrap (registered resamples)", run_se))
    for c in ("cos", "pers"):                                # proxy-cluster bootstrap (zero-fit; evaluation run)
        v = ev["proxy_bootstrap"][f"{c}|all"]
        ref = ev["bootstrap"][f"{c}|all"]
        cat = interpret(v["ci_low"], v["ci_high"], dm)
        rows.append(_sens_row("proxy-cluster", c, "all", v, ev["counts"]["all"],
                              {"category": cat, "registered_category": interpret(ref["ci_low"], ref["ci_high"], dm),
                               "shift": v["estimate"] - ref["estimate"],
                               "reading": _reading(interpret(ref["ci_low"], ref["ci_high"], dm), cat)},
                              ref, "bootstrap over first_click_date proxy clusters", run_ev))
    for w, d in sorted(ev["leave_one_window_out"].items()):  # leave-one-window-out (point estimates)
        for c in ("cos", "pers"):
            ref = ev["bootstrap"][f"{c}|all"]
            rows.append(_point_row("leave-one-window-out", c, f"all_without_{w}", d[c], ref["estimate"], run_ev))
    for key, d in sorted(se["sensitivity"]["per_window"].items()):   # S-STATIC / S-FRESH per window (points)
        an, w = key.split("|")
        if an == "registered":
            continue
        for c in ("cos", "pers"):
            ref = se["sensitivity"]["per_window"].get(f"registered|{w}", {}).get(c)
            rows.append(_point_row(an, c, w, d[c], ref, run_se))
    f5 = se.get("f5_exclusion")
    if f5:
        for s in ("all", "unseen"):
            for c in ("cos", "pers", "content"):
                rows.append(_point_row("F5 exclusion (post hoc)", c, s, f5["estimates"][f"excluded|{s}"][c],
                                       f5["estimates"][f"registered|{s}"][c], run_se,
                                       note=f"{f5['n_articles_excluded']} articles excluded; point estimate only"))
    cols = ["analysis", "contrast", "slice", "estimate", "ci_low", "ci_high", "se", "share_le_0", "dropped", "B",
            "seed", "interval", "category", "registered_estimate", "registered_category", "shift", "reading",
            "n_rows", "n_pos", "n_neg", "n_articles", "label", "note", "disclosure", "run_id"]
    written.append(_write(out / f"sensitivity-{VERSION}.csv", rows, cols))

    # --- fit counts and compute (P1) -------------------------------------------------------------------------
    fc = se["fit_counts"]
    recs = [f for f in se_man.get("fits", []) if f.get("stage") == "sensitivity"]
    rows = []
    for an in se["analyses"]:
        ra = [f for f in recs if f.get("analysis") == an]
        rows.append({"analysis": an, "planned_new_fits": fc["planned_new_by_analysis"][an],
                     "new_fits": fc["new_by_analysis"][an],
                     "reproductions": sum(f.get("kind") == "reproduction" for f in ra),
                     "failed": 0 if fc["failed"] == 0 else None,
                     "convergence_warnings": sum(bool(f.get("convergence_warning")) for f in ra),
                     "retried": sum(bool(f.get("retried")) for f in ra),
                     "hash_mismatch": sum(f.get("hash_match") is False for f in ra),
                     "max_n_iter": max((f.get("n_iter") or 0 for f in ra), default=None),
                     "seconds": se["notes"].get(an, {}).get("seconds"), "run_id": run_se})
    rows.append({"analysis": "total", "planned_new_fits": sum(fc["planned_new_by_analysis"].values()),
                 "new_fits": fc["new"], "reproductions": fc["reproduction"], "failed": fc["failed"],
                 "convergence_warnings": fc["convergence_warning"], "retried": fc["retried"],
                 "hash_mismatch": fc["hash_mismatch"], "max_n_iter": fc["max_n_iter"],
                 "seconds": se_man.get("stage_seconds", {}).get("fits"), "run_id": run_se})
    cols = ["analysis", "planned_new_fits", "new_fits", "reproductions", "failed", "convergence_warnings",
            "retried", "hash_mismatch", "max_n_iter", "seconds", "run_id"]
    written.append(_write(out / f"sensitivity-fits-{VERSION}.csv", rows, cols))

    # --- LaTeX fragment and data manifest -----------------------------------------------------------------------
    tex = _headline_tex(ev, dm)
    (out / "tables").mkdir(exist_ok=True)
    (out / "tables" / f"headline-{VERSION}.tex").write_text(tex)
    manifest = _data_manifest(out, written, cfg, ev_man, as_man, se_man, ids)
    (out / f"data-manifest-{VERSION}.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return {"out": str(out), "files": [w["file"] for w in written] + [f"tables/headline-{VERSION}.tex",
                                                                         f"data-manifest-{VERSION}.json"]}


_ARM_ORDER = ["S", "A", "B", "C", "Dm", "Dc", "D", "Dc_sh", "Dsh", "D_rel", "hgb_C", "hgb_Dm", "hgb_Dc", "hgb_D",
              "mlp_D", "winner"]


def _is_winner(a, winner):
    return a == "winner" or (winner == "hgb" and a == "hgb_D") or (winner == "lr" and a == "D") or \
        (winner == "mlp" and a == "mlp_D")


def winner_arm(a, winner):
    return {"hgb": "hgb_D", "lr": "D", "mlp": "mlp_D"}.get(winner, a) if a == "winner" else a


def arm_family(a, winner):
    """Model family of an arm-metrics row. The `winner` alias takes the family of the arm it resolves to (correction
    of 2026-12-09: release v1.0 had labelled the HGB winner row `lr`)."""
    a = winner_arm(a, winner)
    return "hgb" if a.startswith("hgb") else "mlp" if a.startswith("mlp") else "constant" if a == "K" else "lr"


def _ext_name(a):
    return "mlp_D_s101" if a == "mlp_D" else a


BRIER_WITHHELD = ("brier withheld (disclosure review: with the total weight it would estimate the P1-suppressed "
                  "count of rows above 0.99, deviation F5)")
MEAN_WITHHELD = ("mean_pred withheld (disclosure review: with weight_sum it would estimate the P1-suppressed count "
                 "of rows above 0.99, deviation F5)")


def _extremes_suppressed(e) -> bool:
    """True when an arm's count of sample-scale predictions above 0.99 is a P1-suppressed cell."""
    return e is not None and e["n_above"] > 0 and _suppressed(e["n_pos_above"], e["n_neg_above"],
                                                              e["n_articles_above"])


def _extreme_cells(e):
    if e is None:
        return {"share_above_0_99_sample_scale": "", "n_above_0_99_sample_scale": "",
                "threshold_population_scale": "", "extremes_disclosure": ""}
    sup = _extremes_suppressed(e)
    return {"share_above_0_99_sample_scale": "" if sup else e["share_above"],
            "n_above_0_99_sample_scale": "" if sup else e["n_above"],
            "threshold_population_scale": e["threshold_population_scale"],
            "extremes_disclosure": "suppressed (P1 cell rule: rows from fewer than 3 articles or fewer than 10 "
                                   "positives or negatives)" if sup else "ok"}


def _reading(reg, var):
    from .sensitivity import compare_categories
    return compare_categories(reg, var)


def _sens_row(an, c, s, v, n, r0, ref, interval, rid):
    r = {"analysis": an, "contrast": c, "slice": s, "estimate": v["estimate"], "ci_low": v["ci_low"],
         "ci_high": v["ci_high"], "se": v["se"], "share_le_0": v["share_le_0"], "dropped": v["dropped"], "B": v["B"],
         "seed": v["seed"], "interval": interval, "category": r0.get("category", ""),
         "registered_estimate": ref["estimate"] if ref else "", "registered_category": r0.get("registered_category"),
         "shift": r0.get("shift"), "reading": r0.get("reading"), "n_rows": n["rows"], "n_pos": n["positives"],
         "n_neg": n["negatives"], "n_articles": n["articles"], "label": "exploratory", "note": "",
         "disclosure": "ok", "run_id": rid}
    if _suppressed(n["positives"], n["negatives"], n["articles"]):
        r = _blank(r, ("analysis", "contrast", "slice", "label", "run_id"))
        r["disclosure"] = "suppressed (P1 cell rule)"
    return r


def _point_row(an, c, s, est, ref, rid, note="point estimate only"):
    return {"analysis": an, "contrast": c, "slice": s, "estimate": est, "interval": "none (point estimate)",
            "registered_estimate": ref if ref is not None else "",
            "shift": est - ref if ref is not None else "", "label": "exploratory" if "post hoc" not in an
            else "post-hoc diagnostic", "note": note, "disclosure": "ok", "run_id": rid}


def _headline_tex(ev, dm) -> str:
    lines = ["% Generated by `python -m apc report-tables`; do not edit. " + ev.get("label", LABEL) + ".",
             "\\begin{tabular}{llrrl}", "\\hline",
             "Contrast & Articles & Estimate & 95\\,\\% interval & Reading (protocol section 10) \\\\", "\\hline"]
    for c, name in (("cos", "$\\Delta_{\\cos}$ (primary)"), ("pers", "$\\Delta_{\\mathrm{pers}}$ (key secondary)")):
        for s in ("all", "seen", "unseen"):
            v = ev["bootstrap"][f"{c}|{s}"]
            reading = interpret(v["ci_low"], v["ci_high"], dm) if s != "seen" else "(descriptive slice)"
            lines.append(f"{name if s == 'all' else ''} & {s} & {v['estimate']:+.4f} & "
                         f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] & {reading} \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    return "\n".join(lines)


_COLUMN_DOCS = {
    "contrast": ("string", "", "Contrast key of protocol 1.4"), "definition": ("string", "", "Contrast definition"),
    "family": ("string", "", "Model family"), "slice": ("string", "", "Row subset (all/seen/unseen/...)"),
    "estimate": ("number", "ΔAUC", "Point estimate (window-stratified ROC AUC difference)"),
    "delta": ("number", "ΔAUC", "Point estimate"), "ci_low": ("number", "", "2.5th percentile, paired bootstrap"),
    "ci_high": ("number", "", "97.5th percentile, paired bootstrap"), "se": ("number", "", "Bootstrap SD"),
    "share_le_0": ("number", "share", "Share of bootstrap replicates ≤ 0"),
    "dropped": ("integer", "replicates", "Replicates without pairs"), "n_rows": ("integer", "rows", "Rows"),
    "n_pos": ("integer", "rows", "Positive rows"), "n_neg": ("integer", "rows", "Retained negative rows"),
    "n_articles": ("integer", "articles", "Distinct articles (bootstrap clusters)"),
    "B": ("integer", "", "Bootstrap replicates"), "seed": ("integer", "", "Bootstrap seed"),
    "disclosure": ("string", "", "ok, suppressed under the P1 cell rule, or which values are withheld and why"),
    "metrics_disclosure": ("string", "", "ok, or which population metric is withheld and why"),
    "extremes_disclosure": ("string", "", "ok, or suppressed under the P1 cell rule"),
    "run_id": ("string", "", "Run that produced the numbers"),
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _data_manifest(out: Path, written: list, cfg, ev_man, as_man, se_man, ids) -> dict:
    files = []
    for w in written:
        p = out / w["file"]
        files.append({"file_name": w["file"], "url": BASE_URL + w["file"], "sha256": _sha256(p),
                      "bytes": p.stat().st_size, "media_type": "text/csv",
                      "created_utc": se_man.get("end_utc", ""),
                      "run_id": sorted({ev_man["run_id"], as_man["run_id"], se_man["run_id"]}),
                      "config_ids": sorted({c for v in ids.values() for c in v}),
                      "split_id": cfg.split_id(), "data_id": se_man.get("data", {}).get("data_id"),
                      "rows": w["rows"],
                      "columns": [{"name": c, "type": _COLUMN_DOCS.get(c, ("", "", ""))[0],
                                   "unit": _COLUMN_DOCS.get(c, ("", "", ""))[1],
                                   "description": _COLUMN_DOCS.get(c, ("", "", ""))[2]} for c in w["columns"]],
                      "release_class": "P1", "review": {"status": "pending", "reviewer": "", "date": ""},
                      "license": "", "notes": ev_man.get("label") or LABEL})
    return {"manifest_version": "1.0", "project": "aftenposten-click-prediction", "base_url": BASE_URL,
            "protocol_id": se_man.get("protocol_id", ""),
            "canonical_runs": {m["run_id"]: bool(m.get("canonical")) for m in (ev_man, as_man, se_man)},
            "status": "local; not published (publication needs a separate owner decision)", "files": files}
