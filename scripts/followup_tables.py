"""Aggregate tables and report macros of the exploratory follow-up, with disclosure checks.

    PYTHONPATH=src python scripts/followup_tables.py --tune-run <id> --curve-run <id> --analyse-run <id> \
        [--reconstruct-run <id>] [--pilot-run <id>] [--audit-run <id>] [--check]

Reads only the JSON outputs of the follow-up runs in runs/followup/ (never predictions, never the input data) and writes
report/exploratory-followup/tables/*.csv and report/exploratory-followup/generated/followup-numbers.tex.

Disclosure rule (artifact contract P1): every published metric cell rests on at least 10 positives, 10 negatives and
3 articles; no article keys; no counts finer than a 2-hour block. Extreme-prediction shares are published only when
the extreme rows number at least 10 and come from at least 3 articles; otherwise the share, the article count and the
Brier score of that model are withheld (blank), as in the v1 release (F5).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs" / "followup"
DRAFT = REPO / "report" / "exploratory-followup"
sys.path.insert(0, str(REPO / "src"))
from apc.bootstrap import interpret  # noqa: E402

DELTA_MIN = 0.005
LABELS = {
    "lr_D": ("LR", "D"), "hgb_D": ("HGB", "D"), "hgb_DP": ("HGB", "DP"), "hgb_DI": ("HGB", "DI"),
    "hgb_DPI": ("HGB", "DPI"), "mlp_D": ("MLP", "D"), "mlp_DPI": ("MLP", "DPI"), "ianet_DP": ("IANet", "DP"),
    "ianet_wide": ("IANet wide (x4)", "DP"), "ianet_clip": ("IANet clip", "DP"),
}
ORDER = list(LABELS)
CONTRAST_ORDER = ["primary", "feat_pop_hgb", "feat_ix_hgb", "feat_both_hgb", "arch_vs_hgb_matched",
                  "arch_vs_mlp_matched", "mlp_vs_hgb", "feat_both_mlp", "capacity", "clip", "lr_vs_hgb"]
TEX_NAME = {"lr_D": "LrD", "hgb_D": "HgbD", "hgb_DP": "HgbDP", "hgb_DI": "HgbDI", "hgb_DPI": "HgbDPI",
            "mlp_D": "MlpD", "mlp_DPI": "MlpDPI", "ianet_DP": "Ianet", "ianet_wide": "IanetWide",
            "ianet_clip": "IanetClip"}
TEX_CONTRAST = {"primary": "Primary", "feat_pop_hgb": "FeatPop", "feat_ix_hgb": "FeatIx", "feat_both_hgb": "FeatBoth",
                "arch_vs_hgb_matched": "ArchHgb", "arch_vs_mlp_matched": "ArchMlp", "mlp_vs_hgb": "MlpHgb",
                "feat_both_mlp": "FeatMlp", "capacity": "Capacity", "clip": "Clip", "lr_vs_hgb": "LrHgb"}


def load(run, name):
    with open(RUNS / run / name) as fh:
        return json.load(fh)


def tup(h):
    return "(" + ", ".join(str(int(x)) for x in h) + ")"


def hp_text(family, hp, ck):
    if family == "lr":
        return f"C={hp['C']:g}"
    if family == "hgb":
        return f"lr {hp['learning_rate']:g}, {hp['max_leaf_nodes']} leaves, min leaf {hp['min_samples_leaf']}, {ck} iter."
    if family == "mlp":
        return f"hidden {tup(hp['hidden'])}, lr {hp['learning_rate']:g}, dropout {hp['dropout']:g}, {ck} epochs"
    return (f"k {hp['proj_dim']}, head {tup(hp['head'])}, lr {hp['learning_rate']:g}, dropout {hp['dropout']:g}, "
            f"{ck} epochs")


def write_csv(name, rows, fields):
    path = DRAFT / "tables" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    return path


def f4(x):
    return None if x is None else round(float(x), 4)


def main():
    ap = argparse.ArgumentParser()
    for a in ("tune", "curve", "analyse", "reconstruct", "pilot", "audit", "evaluate"):
        ap.add_argument(f"--{a}-run")
    ap.add_argument("--check", action="store_true", help="only run the disclosure checks on the written files")
    args = ap.parse_args()
    if args.check:
        return check()
    tuning = load(args.tune_run, "tuning.json")
    frozen = load(args.tune_run, "frozen.json")["models"]
    variants = load(args.tune_run, "variants-tuning.json")
    an = load(args.analyse_run, "analysis.json")
    curve = load(args.curve_run, "curve.json") if args.curve_run else []
    sup = an["support"]
    boot = an["bootstrap"]
    rules = {"min_pos": 10, "min_neg": 10, "min_art": 3}
    assert sup["positives"] >= 10 and sup["negatives"] >= 10 and sup["articles"] >= 3

    # ---- model table ----------------------------------------------------------------------------------------
    models = []
    for name in ORDER:
        if name not in frozen:
            continue
        m = frozen[name]
        tun = m.get("tuning_sauc") or (variants.get(name) or {}).get("tuning_sauc") or {}
        met = an["metrics"][name]
        v3 = [x["sauc"] for x in met]
        ext_n = sum(x["n_above_0_99_sample_scale"] for x in met)
        ext_art = max(x["articles_above_0_99"] for x in met)
        min_art = min(x["articles_above_0_99"] for x in met)
        publish_ext = all((x["n_above_0_99_sample_scale"] == 0) or
                          (x["n_above_0_99_sample_scale"] >= 10 and x["articles_above_0_99"] >= 3) for x in met)
        mean = lambda k: sum(x[k] for x in met) / len(met)
        b = boot.get(f"auc:{name}|all", {})
        bu = boot.get(f"auc:{name}|unseen", {})
        params = m.get("params") or (variants.get(name) or {}).get("params")
        models.append({
            "model": name, "family": LABELS[name][0], "feature_set": LABELS[name][1],
            "selected": hp_text(m["family"], m["hp"], m["checkpoint"]), "trainable_parameters": params,
            "selected_at_grid_cap": int(bool(m.get("cap_bound"))),
            "seeds": len(met), "tuning_sauc_v1v2": f4(tun.get("pooled")),
            "tuning_sauc_v1": f4((tun.get("per_fold") or {}).get("1")),
            "tuning_sauc_v2": f4((tun.get("per_fold") or {}).get("2")),
            "tuning_seed_min": f4(min(tun["per_seed"])) if tun.get("per_seed") else None,
            "tuning_seed_max": f4(max(tun["per_seed"])) if tun.get("per_seed") else None,
            "v3_sauc": f4(sum(v3) / len(v3)), "v3_ci_low": f4(b.get("ci_low")), "v3_ci_high": f4(b.get("ci_high")),
            "v3_seed_min": f4(min(v3)) if len(v3) > 1 else None, "v3_seed_max": f4(max(v3)) if len(v3) > 1 else None,
            "v3_unseen_sauc": f4(bu.get("estimate")) if an["unseen_slice_reported"] else None,
            "v3_unseen_ci_low": f4(bu.get("ci_low")) if an["unseen_slice_reported"] else None,
            "v3_unseen_ci_high": f4(bu.get("ci_high")) if an["unseen_slice_reported"] else None,
            "log_loss_population": f4(mean("log_loss")),
            "calibration_intercept": f4(mean("calibration_intercept")),
            "calibration_slope": f4(mean("calibration_slope")),
            "brier_population": f4(mean("brier")) if publish_ext else None,
            "share_above_0_99_sample_scale": (round(ext_n / (len(met) * sup["rows"]), 5) if publish_ext else None),
            "extremes_articles_range": (f"{min_art}-{ext_art}" if publish_ext and ext_n else
                                        ("0" if publish_ext else None)),
            "extremes_disclosure": "published" if publish_ext else "withheld (fewer than 10 rows or 3 articles)",
        })
    mfields = list(models[0])
    write_csv("followup-models.csv", models, mfields)

    # ---- contrasts ----------------------------------------------------------------------------------------
    con = []
    psb = an.get("per_seed_bootstrap", {})
    for c in CONTRAST_ORDER:
        if c not in an["contrasts"]:
            continue
        a, b = an["contrasts"][c]
        for sl in ("all", "unseen"):
            k = f"{c}|{sl}"
            if k not in boot:
                continue
            r = boot[k]
            seeds = []
            if c in psb and sl == "all":
                seeds = [v["estimate"] for kk, v in psb[c].items() if kk.endswith("|all") and not kk.startswith("auc:")]
            con.append({"contrast": c, "role": "primary" if c == "primary" else "secondary", "first": a, "second": b,
                        "slice": sl, "estimate": f4(r["estimate"]), "ci_low": f4(r["ci_low"]),
                        "ci_high": f4(r["ci_high"]), "se": f4(r["se"]), "share_le_0": round(r["share_le_0"], 4),
                        "invalid_draws": r["dropped"], "B": r["B"],
                        "per_seed_min": f4(min(seeds)) if seeds else None,
                        "per_seed_max": f4(max(seeds)) if seeds else None,
                        "reading": interpret(r["ci_low"], r["ci_high"], DELTA_MIN)})
    write_csv("followup-contrasts.csv", con, list(con[0]))

    # ---- per seed -----------------------------------------------------------------------------------------
    seeds_rows = []
    for name in ORDER:
        if name not in frozen or len(an["metrics"][name]) < 2:
            continue
        tun = frozen[name].get("tuning_sauc") or (variants.get(name) or {}).get("tuning_sauc") or {}
        prim = psb.get("primary", {}) if name == "ianet_DP" else {}
        for i, x in enumerate(an["metrics"][name]):
            pk = prim.get(f"primary#{i}|all")
            seeds_rows.append({"model": name, "seed": frozen[name]["seeds"][i],
                               "tuning_sauc_v1v2": f4(tun["per_seed"][i]) if tun.get("per_seed") else None,
                               "v3_sauc": f4(x["sauc"]),
                               "primary_contrast": f4(pk["estimate"]) if pk else None,
                               "primary_ci_low": f4(pk["ci_low"]) if pk else None,
                               "primary_ci_high": f4(pk["ci_high"]) if pk else None})
    write_csv("followup-seeds.csv", seeds_rows, list(seeds_rows[0]))

    # ---- tuning grid ----------------------------------------------------------------------------------------
    grid = []
    for name, t in tuning.items():
        fam = frozen.get(name, {}).get("family") or name.split("_")[0]
        for s in t["scores"]:
            grid.append({"model": name, "configuration": hp_text(fam, s["hp"], s["checkpoint"]),
                         "sauc_v1v2": f4(s["pooled"]), "sauc_v1": f4(s["per_fold"]["1"]),
                         "sauc_v2": f4(s["per_fold"]["2"]),
                         "seed_min": f4(min(s["per_seed"])), "seed_max": f4(max(s["per_seed"])),
                         "selected": int(s["hp"] == frozen.get(name, {}).get("hp") and
                                         s["checkpoint"] == frozen.get(name, {}).get("checkpoint"))})
    write_csv("followup-tuning-grid.csv", grid, list(grid[0]))

    # ---- learning curve --------------------------------------------------------------------------------------
    lc = []
    for r in curve:
        for f in ("1", "2"):
            if not r.get("per_fold"):
                continue
            per_seed = r.get("per_seed_fold", {})
            lc.append({"model": r["model"], "recent_fit_blocks": r["recent_blocks"], "fold": f"V{f}",
                       "fit_rows": r["fit_rows"].get(f), "sauc": f4(r["per_fold"][f])})
    if lc:
        write_csv("followup-learning-curve.csv", lc, list(lc[0]))

    # ---- support ----------------------------------------------------------------------------------------------
    support = []
    if args.audit_run:
        au = load(args.audit_run, "audit.json")
        for f, r in au["roles"].items():
            support.append({"fold": f"V{f}", "role": "evaluation (once)" if f == "3" else "tuning",
                            "scored_block": f"b{r['eval_block']}", "fit_blocks": f"b{r['fit_blocks'][0]}-b{r['fit_blocks'][1]}",
                            "fit_rows": r["fit_rows"], "scored_rows": r["eval_rows"],
                            "scored_positives": r["eval_positives"],
                            "scored_negatives": r["eval_rows"] - r["eval_positives"],
                            "scored_articles": r["eval_articles"], "unseen_articles": r["unseen_articles"],
                            "unseen_positives": r["unseen_positives"]})
        write_csv("followup-support.csv", support, list(support[0]))

    # ---- macros ---------------------------------------------------------------------------------------------
    write_macros(models, con, seeds_rows, an, args, lc)
    check()
    return 0


def sgn(x, d=4):
    return f"{x:+.{d}f}".replace("-", "\\textminus{}")


def num(x, d=3):
    return f"{x:.{d}f}"


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def write_macros(models, con, seeds_rows, an, args, lc):
    L = ["% Generated by scripts/followup_tables.py from runs/followup (exploratory follow-up). Do not edit."]
    for m in models:
        n = TEX_NAME[m["model"]]
        L.append(macro(f"fu{n}Vthree", num(m["v3_sauc"])))
        L.append(macro(f"fu{n}VthreeCI", f"[{num(m['v3_ci_low'])}, {num(m['v3_ci_high'])}]"))
        L.append(macro(f"fu{n}Tune", num(m["tuning_sauc_v1v2"])))
        L.append(macro(f"fu{n}Slope", num(m["calibration_slope"], 2)))
        L.append(macro(f"fu{n}LogLoss", num(m["log_loss_population"], 3)))
        if m["trainable_parameters"]:
            L.append(macro(f"fu{n}Params", f"{int(m['trainable_parameters']):,}".replace(",", "{,}")))
        if m["v3_seed_min"] is not None:
            L.append(macro(f"fu{n}SeedRange", f"{num(m['v3_seed_min'])}--{num(m['v3_seed_max'])}"))
        L.append(macro(f"fu{n}Selected", m["selected"].replace("_", "\\_")))
        if m["v3_unseen_sauc"] is not None:
            L.append(macro(f"fu{n}Unseen", num(m["v3_unseen_sauc"])))
    for i, r in enumerate([r for r in seeds_rows if r["model"] == "ianet_DP"]):
        w = ["One", "Two", "Three"][i]
        L.append(macro(f"fuSeedPrimary{w}", sgn(r["primary_contrast"])))
        L.append(macro(f"fuSeedPrimary{w}CI", f"[{sgn(r['primary_ci_low'])}, {sgn(r['primary_ci_high'])}]"))
    for r in lc:
        k = {"1": "One", "2": "Two", "3": "Three", "all": "All"}[str(r["recent_fit_blocks"])]
        L.append(macro(f"fuCurve{TEX_NAME[r['model']]}{r['fold'].replace('V1', 'Vone').replace('V2', 'Vtwo')}{k}",
                       num(r["sauc"])))
        if r["model"] == "hgb_D":
            L.append(macro(f"fuCurveRows{r['fold'].replace('V1', 'Vone').replace('V2', 'Vtwo')}{k}",
                           f"{int(r['fit_rows']):,}".replace(",", "{,}")))
    secs, nruns = 0.0, 0
    for a in ("audit", "reconstruct", "pilot", "tune", "curve", "evaluate", "analyse"):
        rid = getattr(args, f"{a}_run", None) or (args.evaluate_run if a == "evaluate" else None)
        if rid:
            secs += float(load(rid, "manifest.json")["wall_seconds"])
            nruns += 1
    L.append(macro("fuComputeHours", f"{secs / 3600:.1f}"))
    L.append(macro("fuComputeRuns", str(nruns)))
    for c in con:
        n = TEX_CONTRAST[c["contrast"]] + ("Unseen" if c["slice"] == "unseen" else "")
        L.append(macro(f"fuC{n}", sgn(c["estimate"])))
        L.append(macro(f"fuC{n}CI", f"[{sgn(c['ci_low'])}, {sgn(c['ci_high'])}]"))
        L.append(macro(f"fuC{n}Reading", c["reading"]))
        if c["per_seed_min"] is not None:
            L.append(macro(f"fuC{n}SeedRange", f"{sgn(c['per_seed_min'])} to {sgn(c['per_seed_max'])}"))
    s = an["support"]
    fmt = lambda v: f"{int(v):,}".replace(",", "{,}")
    L.append(macro("fuVthreeRows", fmt(s["rows"])))
    L.append(macro("fuVthreePositives", fmt(s["positives"])))
    L.append(macro("fuVthreeArticles", fmt(s["articles"])))
    L.append(macro("fuVthreeUnseenArticles", fmt(s["unseen_articles"])))
    L.append(macro("fuVthreeUnseenPositives", fmt(s["unseen_positives"])))
    L.append(macro("fuBootB", fmt(an["bootstrap"]["primary|all"]["B"])))
    L.append(macro("fuBootInvalid", str(an["bootstrap"]["primary|all"]["dropped"])))
    out = DRAFT / "generated" / "followup-numbers.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------
# Disclosure checks over every file of the draft's tables/ and generated/ folders
# ---------------------------------------------------------------------------------------------------------------

EPOCH = re.compile(r"\b1[45]\d{8}\b")                       # 2014-2020 UNIX seconds
CLOCK = re.compile(r"\b([01]\d|2[0-3]):([0-5]\d)(?::(\d\d))?\b")


def _release_patterns():
    """Local-path and e-mail patterns of scripts/check_public_release.py (kept there, so they are written once)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_public_release", REPO / "scripts" / "check_public_release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LOCAL_PATH, mod.EMAIL


LOCAL_PATH, EMAIL = _release_patterns()


def check():
    problems = []
    files = sorted((DRAFT / "tables").glob("*.csv")) + sorted((DRAFT / "generated").glob("*.tex"))
    for p in files:
        txt = p.read_text(encoding="utf-8")
        if EPOCH.search(txt):
            problems.append(f"{p.name}: epoch-like value")
        for m in CLOCK.finditer(txt):
            if int(m.group(2)) % 5 or (m.group(3) and m.group(3) != "00"):
                problems.append(f"{p.name}: clock time off the 5-minute grid ({m.group(0)})")
        if LOCAL_PATH.search(txt) or EMAIL.search(txt):
            problems.append(f"{p.name}: path or e-mail")
        if p.suffix == ".csv":
            with open(p, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            head = rows[0].keys() if rows else []
            for col in head:
                if re.search(r"article_key|created|published|row_id|reader", col):
                    problems.append(f"{p.name}: identifier-like column {col}")
            if p.name == "followup-support.csv":
                for r in rows:
                    if int(r["scored_positives"]) < 10 or int(r["scored_negatives"]) < 10 or int(r["scored_articles"]) < 3:
                        problems.append(f"{p.name}: small cell")
            if p.name == "followup-models.csv":
                for r in rows:
                    if r["share_above_0_99_sample_scale"] and r["extremes_disclosure"] != "published":
                        problems.append(f"{p.name}: extremes share published for a withheld model")
                    if r["extremes_disclosure"] != "published" and r["brier_population"]:
                        problems.append(f"{p.name}: Brier published for a withheld model")
    for p in problems:
        print("DISCLOSURE PROBLEM:", p)
    print(f"disclosure checks: {len(files)} files, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
