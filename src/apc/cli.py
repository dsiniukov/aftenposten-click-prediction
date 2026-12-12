"""Command-line entry point: python -m apc <command> --config configs/protocol_v1.yaml (artifact contract 1)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .config import REPO, canonical_json, load_config
from .manifest import Run, platform_string, thread_settings, verify

_THREADS = None
REAL_GUARD = ("refusing to {what} on the real extract without --owner-approved: in this phase genuine development "
              "and assessment outcomes stay out of model scoring (owner instruction; protocol section 14 order)")


def _limit_threads(cfg):
    """Cap every BLAS and OpenMP pool at `threads.cpu`. threadpoolctl only limits libraries already loaded, and
    SciPy's bundled OpenBLAS and scikit-learn's OpenMP runtime load lazily, so import them first. PyTorch's intra-op
    pool is set separately (`models.mlp.threads`)."""
    global _THREADS
    import importlib
    for mod in ("scipy.linalg", "sklearn.ensemble", "sklearn.linear_model"):
        importlib.import_module(mod)
    from threadpoolctl import threadpool_limits
    _THREADS = threadpool_limits(limits=int(cfg["threads"]["cpu"]))


def get_dataset(cfg, name):
    from .data import load_dataset
    from .synthetic import dataset_dir, materialize
    if name == "real":
        return load_dataset(cfg)
    d = materialize(cfg, dataset_dir(cfg))
    return load_dataset(cfg, data_dir=d, source="synthetic")


def _data_record(ds):
    return {"source": ds.source, "checksums": ds.checksums, "input_files": ds.input_files,
            "table_sha256": ds.table_sha, "rows": ds.table.n,
            "raw_rows": ds.raw.n, "removed_duplicates": int(len(ds.removed)), "data_id": ds.data_id}


def _record_data(run, ds):
    """Store the dataset record as the run's current `data` and under `data_records[source]`, so a run that touches
    both datasets (smoke) keeps the checksums of each."""
    rec = _data_record(ds)
    run.set(data=rec, data_records={**run.manifest.get("data_records", {}), ds.source: rec})
    return rec


def digest(obj) -> str:
    h = hashlib.sha256()
    if isinstance(obj, dict) and all(isinstance(v, np.ndarray) for v in obj.values()):
        for k in sorted(obj):
            h.update(k.encode())
            h.update(np.ascontiguousarray(obj[k]).tobytes())
    else:
        h.update(canonical_json(obj).encode())
    return h.hexdigest()


def _strip_timing(o):
    if isinstance(o, dict):
        return {k: _strip_timing(v) for k, v in o.items() if "seconds" not in str(k)}
    if isinstance(o, list):
        return [_strip_timing(v) for v in o]
    return o


# ---------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------

def cmd_audit(cfg, args, run=None):
    from .audit import comparison_markdown, run_audit, split_timeline
    own = run is None
    run = run or Run(cfg, "audit", args.allow_dirty, args.dataset)
    ds = get_dataset(cfg, args.dataset)
    _record_data(run, ds)
    data_dir = cfg.data_dir() if args.dataset == "real" else _synthetic_dir(cfg)
    res = run_audit(ds, cfg, data_dir, expected=args.dataset == "real")
    res["data"] = _data_record(ds)
    run.write_json(f"audit-{args.dataset}.json", res)
    timeline = split_timeline(ds.table, cfg)
    run.write_json(f"split-timeline-{args.dataset}.json", timeline)
    if res["comparison"]:
        (run.dir / f"audit-{args.dataset}.md").write_text(comparison_markdown(res))
        run.log(f"audit {args.dataset}: {sum(r['match'] for r in res['comparison'])}/{len(res['comparison'])} "
                f"checks match; explained by a documented variant: {res['explained_mismatches']}; "
                f"unexplained: {res['unexplained_mismatches']} -> {'PASS' if res['passed'] else 'FAIL'}")
    run.log(f"U13: {res['u13']}")
    audit_digest = digest(_strip_timing({k: v for k, v in res.items() if k != "data"}))
    run.set(digests={**run.manifest.get("digests", {}), f"audit_{args.dataset}": audit_digest})
    if own:
        run.finish()
    return res


def _synthetic_dir(cfg):
    from .synthetic import dataset_dir
    return dataset_dir(cfg)


def _context(cfg, ds, run, **kw):
    from .selection import Context
    t0 = time.perf_counter()
    ctx = Context(cfg, ds, run, **kw)
    run.log(f"features and donor maps built in {time.perf_counter() - t0:.1f}s (donors {ctx.donor_seconds:.1f}s); "
            f"frozen constants {ctx.frozen.as_dict()}")
    run.set(frozen_constants=ctx.frozen.as_dict())
    return ctx


def cmd_select(cfg, args, run=None, ds=None):
    from .config import sha256_file
    from .manifest import env_id
    from .pipeline import FALLBACK_STEPS, fallback_from_steps, select_tracks
    from .selection import FitCache, code_sha256
    from .splits import role_summary
    if args.dataset == "real" and not args.owner_approved:
        raise SystemExit(REAL_GUARD.format(what="run model selection"))
    stage = getattr(args, "stage", "full")
    resume = getattr(args, "resume_from", None) or []
    steps = int(getattr(args, "fallback_steps", 0) or 0)
    if stage == "tuning" and args.track != "P":
        raise SystemExit("--stage tuning belongs to --track P (96 tuning fits + 3 slot-only fits)")
    fb = fallback_from_steps(steps)
    own = run is None
    run = run or Run(cfg, f"select-{args.track}" + ("-tuning" if stage == "tuning" else ""), args.allow_dirty,
                     args.dataset)
    t0 = time.perf_counter()
    ds = ds or get_dataset(cfg, args.dataset)
    t_load = time.perf_counter() - t0
    _record_data(run, ds)
    run.set(roles=role_summary(ds.table, cfg), selection_stage=stage, resumed_from=list(resume),
            fallback={"steps": [f"{s}. {FALLBACK_STEPS[s][0]}" for s in range(1, steps + 1)], "settings": fb})
    cache = None
    if own:   # a stand-alone selection run keeps its fits for a later --resume-from
        provenance = {"code_sha256": code_sha256(), "config_sha256": cfg.config_hash(), "split_id": cfg.split_id(),
                      "lock_sha256": env_id()["lock_sha256"], "data_id": ds.data_id, "dataset": ds.source,
                      "config_file_sha256": sha256_file(args.config)}
        cache = FitCache(run.dir, {rid: cfg.output_dir() / rid for rid in resume}, provenance)
    elif resume:
        raise SystemExit("--resume-from needs a stand-alone select run")
    t0 = time.perf_counter()
    ctx = _context(cfg, ds, run, fit_cache=cache)
    run.set(stage_seconds={"load": round(t_load, 2), "context": round(time.perf_counter() - t0, 2)})
    tracks = ["P", "robust", "S"] if args.track == "all" else [args.track]
    prior = {}
    for rid in getattr(args, "use_run", None) or []:
        with open(cfg.output_dir() / rid / "selection.json") as fh:
            prior.update(json.load(fh))
    sel, dev = select_tracks(ctx, tracks, prior, fallback=fb, stage=stage)
    run.write_json("selection.json", sel)
    np.savez(run.dir / "dev-predictions.npz", **_flatten(dev))
    run.set(digests={**run.manifest.get("digests", {}), "selection": digest(_strip_timing(sel)),
                     "dev_predictions": digest(_flatten(dev))})
    if cache is not None:
        fits = [f for f in run.manifest["fits"] if f.get("stage") == "develop"]
        run.set(fit_counts={"develop_total": len(fits), "new": cache.new, "reused": cache.reused,
                            "failed": sum("failure" in f for f in fits)})
        run.log(f"development fits: {len(fits)} ({cache.new} new, {cache.reused} reused from {resume or 'none'})")
    if own:
        run.finish()
    return ctx, sel


def _flatten(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, list):
            for i, x in enumerate(v):
                out[f"{k}__{i}"] = np.asarray(x)
        else:
            out[k] = np.asarray(v)
    return out


def cmd_assess(cfg, args, run=None, ctx=None, sel=None):
    from .pipeline import assess_all
    from .splits import assessment_rows
    if args.dataset == "real" and not args.owner_approved:
        raise SystemExit(REAL_GUARD.format(what="run assessment refits"))
    own = run is None
    run = run or Run(cfg, "assess", args.allow_dirty, args.dataset)
    if sel is None:
        with open(cfg.output_dir() / args.selection_run / "selection.json") as fh:
            sel = json.load(fh)
    if "track_P_stage" in sel:
        raise SystemExit("this selection is the Track P tuning stage (swap replicates pending); assess a full one")
    if ctx is None:
        ds = get_dataset(cfg, args.dataset)
        _record_data(run, ds)
        ctx = _context(cfg, ds, run)
    res = assess_all(ctx, sel)
    A = assessment_rows(ctx.tab, cfg)
    np.savez(run.dir / "predictions.npz", row_index=A, origin=res["origin"], **res["preds"])
    run.write_json("assessment.json", {"model_hashes": res["model_hashes"], "selection": sel})
    run.set(digests={**run.manifest.get("digests", {}), "predictions": digest(res["preds"])})
    if own:
        run.finish()
    return res


def cmd_evaluate(cfg, args, run=None, ctx=None, sel=None, preds=None):
    from .pipeline import LABEL_REAL, LABEL_SYNTH, evaluate, write_result_tables
    if args.dataset == "real" and not args.owner_approved:
        raise SystemExit(REAL_GUARD.format(what="evaluate assessment predictions"))
    own = run is None
    run = run or Run(cfg, "evaluate", args.allow_dirty, args.dataset)
    if preds is None:
        src = cfg.output_dir() / args.assessment_run
        with np.load(src / "predictions.npz") as z:
            preds = {k: z[k] for k in z.files if k not in ("row_index", "origin")}
        with open(src / "assessment.json") as fh:
            sel = json.load(fh)["selection"]
    if ctx is None:
        ds = get_dataset(cfg, args.dataset)
        _record_data(run, ds)
        ctx = _context(cfg, ds, run)
    ev = evaluate(ctx, sel, preds, B=getattr(args, "bootstrap_b", None),
                  label=LABEL_REAL if args.dataset == "real" else LABEL_SYNTH)
    run.write_json("evaluation.json", ev)
    write_result_tables(ev, run.dir / "results", run.run_id, sel)
    b = ev["bootstrap"]
    for c in ("cos", "pers"):
        for s in ("all", "unseen"):
            v = b[f"{c}|{s}"]
            run.log(f"{c}|{s}: {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] -> "
                    f"{ev['interpretation'][f'{c}|{s}']} ({ev['label']})")
    run.set(digests={**run.manifest.get("digests", {}), "evaluation": digest(_strip_timing(ev))})
    if own:
        run.finish()
    return ev


def cmd_sensitivity(cfg, args):
    """Protocol 12.3 sensitivity refits (exploratory, LR only) and the zero-fit aggregates of step 13. Reads the
    registered assessment predictions and model hashes, the development predictions of the selection run and the
    registered evaluation (whose contrasts must be reproduced exactly); writes aggregates only to sensitivity.json and
    the sensitivity predictions to a git-ignored .npz."""
    from .config import sha256_file
    from .manifest import env_id
    from .selection import FitCache, code_sha256
    from .sensitivity import (ANALYSES, SENS_ARMS, calibration_bins_ci, dev_fold_deltas, evaluate_sensitivity,
                              f5_exclusion, planned_new_fits, prediction_extremes, run_sensitivity, split_timeline)
    from .splits import assessment_rows
    if args.dataset == "real" and not args.owner_approved:
        raise SystemExit(REAL_GUARD.format(what="run sensitivity refits"))
    analyses = tuple(args.only) if args.only else ANALYSES
    unknown = sorted(set(analyses) - set(ANALYSES))
    if unknown:
        raise SystemExit(f"unknown analyses: {unknown}")
    run = Run(cfg, "sensitivity", args.allow_dirty, args.dataset)
    src = cfg.output_dir() / args.assessment_run
    with np.load(src / "predictions.npz") as z:
        row_index = z["row_index"]
        reg = {k: z[k] for k in z.files if k not in ("row_index", "origin")}
    with open(src / "assessment.json") as fh:
        assessment = json.load(fh)
    sel, hashes = assessment["selection"], assessment["model_hashes"]
    with np.load(cfg.output_dir() / args.selection_run / "dev-predictions.npz") as z:
        dev = {k: z[k] for k in z.files}
    reg_eval = None
    if args.evaluation_run:
        with open(cfg.output_dir() / args.evaluation_run / "evaluation.json") as fh:
            reg_eval = json.load(fh)
    ds = get_dataset(cfg, args.dataset)
    _record_data(run, ds)
    run.set(inputs={"assessment_run": args.assessment_run, "selection_run": args.selection_run,
                    "evaluation_run": args.evaluation_run, "resumed_from": list(args.resume_from or [])},
            analyses=list(analyses))
    provenance = {"code_sha256": code_sha256(), "config_sha256": cfg.config_hash(), "split_id": cfg.split_id(),
                  "lock_sha256": env_id()["lock_sha256"], "data_id": ds.data_id, "dataset": ds.source,
                  "config_file_sha256": sha256_file(args.config), "assessment_run": args.assessment_run}
    cache = FitCache(run.dir, {rid: cfg.output_dir() / rid for rid in (args.resume_from or [])}, provenance)
    t0 = time.perf_counter()
    ctx = _context(cfg, ds, run)
    A = assessment_rows(ctx.tab, cfg)
    if not np.array_equal(A, row_index):
        raise SystemExit("assessment rows differ from the assessment run's rows")
    t_ctx = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = run_sensitivity(ctx, sel, reg, hashes, analyses, cache)
    t_fit = time.perf_counter() - t0
    np.savez(run.dir / "sensitivity-predictions.npz", row_index=A, **res["preds"])
    recs = res["records"]
    planned = planned_new_fits(cfg)
    counts = {"new": sum(r.get("kind") == "new" for r in recs),
              "reproduction": sum(r.get("kind") == "reproduction" for r in recs),
              "reused_from_cache": sum("reused_from" in r for r in recs),
              "failed": sum("failure" in r for r in recs),
              "convergence_warning": sum(bool(r.get("convergence_warning")) for r in recs),
              "retried": sum(bool(r.get("retried")) for r in recs),
              "hash_mismatch": sum(r.get("hash_match") is False for r in recs),
              "max_n_iter": max((int(r.get("n_iter", 0)) for r in recs), default=0),
              "new_by_analysis": {an: sum(r.get("kind") == "new" and r.get("analysis") == an for r in recs)
                                  for an in analyses},
              "planned_new_by_analysis": {an: planned[an] for an in analyses},
              "new_fit_seconds": round(sum(r.get("seconds", 0) for r in recs if r.get("kind") == "new"), 1),
              "reproduction_seconds": round(sum(r.get("seconds", 0) for r in recs
                                                if r.get("kind") == "reproduction"), 1)}
    counts["new_matches_plan"] = counts["new_by_analysis"] == counts["planned_new_by_analysis"]
    run.log(f"sensitivity fits: {counts}")
    B = int(cfg["bootstrap"]["B"] if args.bootstrap_b is None else args.bootstrap_b)
    seed = int(cfg["bootstrap"]["seed"])
    t0 = time.perf_counter()
    ev = evaluate_sensitivity(ctx, reg, res["preds"], B, seed)
    checks = {}
    if reg_eval is not None and int(reg_eval["bootstrap"]["cos|all"]["B"]) == B:
        diffs = [abs(ev["bootstrap"][k][f] - reg_eval["bootstrap"][k][f]) for k in ev["bootstrap"]
                 if "/" not in k and k in reg_eval["bootstrap"] for f in ("estimate", "ci_low", "ci_high")]
        checks["registered_contrasts_reproduced_max_abs_diff"] = float(max(diffs)) if diffs else None
    devd = dev_fold_deltas(ctx, dev, B, seed)
    retention = float(cfg["data"]["negative_retention"])
    y, art, omega = ctx.y[A], ctx.tab["article"][A], ctx.tab["omega"][A]
    from .pipeline import arm_view
    view = arm_view(reg, sel)
    cal_arms = {a: view[a] for a in ("S", "Dm", "Dc", "D", "winner") if a in view}
    calib = {a: calibration_bins_ci(y, np.asarray(view[a][0] if isinstance(view[a], list) else view[a]), omega, art,
                                    retention, B, seed) for a in cal_arms}
    if reg_eval is not None:
        diffs = [abs(b["mean_pred"] - r["mean_pred"]) + abs(b["obs_rate"] - r["obs_rate"])
                 for a in calib if a in reg_eval["population"]
                 for b, r in zip(calib[a], reg_eval["population"][a]["reliability"])]
        checks["calibration_bins_match_evaluation_max_abs_diff"] = float(max(diffs)) if diffs else None
    ext_arms = {a: reg[f"lr_{a}"] for a in ("S", "A", "B", "C", "Dm", "Dc", "D")}
    ext_arms.update({k: reg[k] for k in ("hgb_D", "mlp_D_s101", "mlp_D_s202", "mlp_D_s303") if k in reg})
    drows = np.asarray(dev["rows"])
    dev_arms = {a: dev[f"lr_{a}"] for a in ("S", "A", "B", "C", "Dm", "Dc", "D")}
    extremes = (prediction_extremes(y, ext_arms, art, retention, "assessment") +
                prediction_extremes(ctx.y[drows], dev_arms, ctx.tab["article"][drows], retention, "development"))
    f5 = f5_exclusion(ctx, reg) if all(f"lr_{a}" in reg for a in SENS_ARMS + ("B",)) else None
    timeline = split_timeline(ctx)
    t_eval = time.perf_counter() - t0
    out = {"label": "exploratory sensitivity analyses; protocol-locked re-analysis of previously explored data"
           if args.dataset == "real" else "synthetic smoke data (planted effect; not a result)",
           "analyses": list(analyses), "fit_counts": counts, "notes": res["notes"], "checks": checks,
           "sensitivity": ev, "dev_folds": devd, "calibration_bins": calib, "prediction_extremes": extremes,
           "f5_exclusion": f5, "split_timeline": timeline,
           "selected_C": {k: v["hp"] for k, v in sel.items() if k.startswith("lr_") and isinstance(v, dict)},
           "B": B, "seed": seed}
    run.write_json("sensitivity.json", out)
    run.set(fit_counts=counts, checks=checks,
            stage_seconds={"context": round(t_ctx, 1), "fits": round(t_fit, 1), "evaluation": round(t_eval, 1)},
            digests={"sensitivity_predictions": digest(res["preds"]), "sensitivity": digest(_strip_timing(out))})
    b = ev["bootstrap"]
    for k in sorted(b):
        if k.startswith("auc:") or not k.endswith(("|all", "|unseen")):
            continue
        if k.split("|")[0].split("/")[-1] not in ("cos", "pers", "cos_swap"):
            continue
        v = b[k]
        rd = ev["readings"].get(k, {})
        run.log(f"{k}: {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]"
                + (f" -> {rd['category']} ({rd['reading']})" if rd else ""))
    run.finish()
    return out


def cmd_negative_control(cfg, args, run=None, ds=None):
    """Protocol test 5: labels permuted within blocks; every label-derived input rebuilt; development fold 3 for
    every LR arm and HGB D; development sAUC must lie within 0.5 +/- tolerance."""
    from .models import grid
    from .selection import Context, develop, permute_within_blocks
    own = run is None
    run = run or Run(cfg, "negative-control", args.allow_dirty, args.dataset)
    ds = ds or get_dataset(cfg, args.dataset)
    _record_data(run, ds)
    nc = cfg["negative_control"]
    tab = permute_within_blocks(ds.table, int(nc["permutation_seed"]), float(cfg["data"]["negative_retention"]))
    ctx = Context(cfg, ds, run, table=tab)
    run.log(f"permuted labels; frozen constants rebuilt {ctx.frozen.as_dict()}")
    fold = [f for f in ctx.folds if f["fold"] == int(nc["fold"])]
    tol = float(nc["tolerance"])
    out = []
    lr_cfgs = grid("lr", cfg)
    arms = [("S", None, [{"C": float(cfg["models"]["lr"]["slot_only_C"])}])] + \
           [(a, None, lr_cfgs) for a in ("A", "B", "C", "Dm", "Dc", "D")] + \
           [("Dc_sh", 1, lr_cfgs), ("Dsh", 1, lr_cfgs)]
    for arm, rep, cfgs in arms:
        scores, configs, failed, _ = develop(ctx, "lr", arm, rep, cfgs, folds=fold)
        for (ci, k), s in scores.items():
            out.append({"family": "lr", "arm": arm, "rep": rep, "hp": configs[ci], "checkpoint": k, "sauc": s})
    hgb_cfgs = [h for h in grid("hgb", cfg) if h["max_leaf_nodes"] == max(cfg["models"]["hgb"]["max_leaf_nodes"])
                and h["min_samples_leaf"] == min(cfg["models"]["hgb"]["min_samples_leaf"])]
    scores, configs, failed, _ = develop(ctx, "hgb", "D", None, hgb_cfgs, folds=fold)
    for (ci, k), s in scores.items():
        out.append({"family": "hgb", "arm": "D", "rep": None, "hp": configs[ci], "checkpoint": k, "sauc": s})
    dev_max = max(abs(r["sauc"] - 0.5) for r in out)
    passed = dev_max <= tol
    res = {"fold": int(nc["fold"]), "tolerance": tol, "max_abs_deviation": dev_max, "passed": passed,
           "results": out, "n_evaluated": len(out)}
    run.write_json("negative-control.json", res)
    run.log(f"negative control: {len(out)} candidates, max |sAUC - 0.5| = {dev_max:.4f} -> "
            f"{'PASS' if passed else 'FAIL'}")
    if own:
        run.finish("ok" if passed else "failed")
    return res


# Feature store + donor-map builds in the remaining phases: one per command (select, assess, evaluate, sensitivity).
CONTEXT_BUILDS = 4


def cmd_pilot(cfg, args):
    """Protocol 12.2 timing pilots: one fit per family on fold 3, timing and memory only. Predictions are
    computed (so staged scoring is timed) and discarded; no metric is computed."""
    if args.family:
        return _pilot_child(cfg, args)
    run = Run(cfg, "pilot", args.allow_dirty, args.dataset)
    results = {}
    for fam in ("lr", "hgb", "mlp"):
        out = run.dir / f"pilot-{fam}.json"
        cmd = [sys.executable, "-m", "apc", "pilot", "--family", fam, "--config", str(cfg.path), "--out", str(out),
               "--dataset", args.dataset]
        run.log("running " + " ".join(cmd[2:]))
        subprocess.run(cmd, check=True, env=os.environ.copy())
        results[fam] = json.loads(out.read_text())
        run.log(f"pilot {fam}: {results[fam]}")
    lr = results["lr"]
    stage = {"features_and_donor_maps": CONTEXT_BUILDS * (lr["seconds_features"] + lr.get("seconds_donor_maps", 0.0))}
    proj = project_budget(cfg, {**results, "stage_seconds": stage})
    run.write_json("pilot.json", {"pilots": results, "projection": proj})
    run.log(f"projection: {json.dumps(proj['summary'])}")
    run.finish()
    return results, proj


def _peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 / 1024 if sys.platform == "darwin" else r / 1024


def _pilot_child(cfg, args):
    from .features import Prep
    from .selection import KIND, Context, fit_predict
    from .splits import block_rows, fit_rows
    t_all = time.perf_counter()
    ds = get_dataset(cfg, args.dataset)
    t_load = time.perf_counter() - t_all
    pc = cfg["pilot"]
    fam = args.family
    spec = dict(pc[fam])
    arm = spec.pop("arm")
    t0 = time.perf_counter()
    ctx = Context(cfg, ds, None, donors=False)
    t_feat = time.perf_counter() - t0
    fold = next(f for f in ctx.folds if f["fold"] == int(pc["fold"]))
    FIT, EV = fit_rows(ctx.tab, cfg, fold["origin"]), block_rows(ctx.tab, fold["block"])
    t0 = time.perf_counter()
    prep = Prep(cfg, arm, KIND[fam]).fit(ctx.store, FIT)
    Xf, Xe = prep.transform(ctx.store, FIT), prep.transform(ctx.store, EV)
    t_prep = time.perf_counter() - t0
    rss_before = _peak_rss_mb()
    if fam == "lr":
        hp, cps, seed = {"C": float(spec["C"])}, None, None
    elif fam == "hgb":
        hp = {k: spec[k] for k in ("learning_rate", "max_leaf_nodes", "min_samples_leaf")}
        from .models import hgb_checkpoints
        cps, seed = hgb_checkpoints(cfg, hp["learning_rate"]), None
        assert max(cps) == int(spec["max_iter"])
    else:
        hp = {"hidden": tuple(spec["hidden"]), "learning_rate": float(spec["learning_rate"]),
              "dropout": float(spec["dropout"])}
        cps, seed = [int(e) for e in cfg["models"]["mlp"]["checkpoints"]], int(spec["seed"])
        assert max(cps) == int(spec["epochs"])
    t0 = time.perf_counter()
    out, info, _ = fit_predict(ctx, fam, hp, Xf, ctx.y[FIT], Xe, prep, seed, checkpoints=cps)
    t_fit = time.perf_counter() - t0
    finite = bool(all(np.all(np.isfinite(p)) for p in out.values()))
    del out  # predictions discarded; no metric is computed in a pilot
    extra = {}
    if fam == "lr":   # inputs of the projection: fitting rows per origin and model-matrix width per arm
        extra["fit_rows_by_origin"] = {**{f"fold{f['fold']}": int(len(fit_rows(ctx.tab, cfg, f["origin"])))
                                          for f in ctx.folds},
                                       **{f"window{w['window']}": int(len(fit_rows(ctx.tab, cfg, w["origin"])))
                                          for w in ctx.windows}}
        extra["columns_by_arm"] = {f"{a}:{k}": len(Prep(cfg, a, k).fit(ctx.store, FIT).columns)
                                   for a in ("S", "A", "B", "C", "Dm", "Dc", "D") for k in ("linear", "tree")}
    res = {"family": fam, "arm": arm, "hp": hp, "fit_rows": int(len(FIT)), "eval_rows": int(len(EV)),
           "columns": int(Xf.shape[1]), "seconds_fit_total": round(t_fit, 2),
           "seconds_fit_only": round(info.get("seconds", t_fit), 2),
           "seconds_staged_scoring": round(info.get("staged_seconds", 0.0), 2),
           "seconds_load": round(t_load, 2), "seconds_features": round(t_feat, 2), "seconds_prep": round(t_prep, 2),
           "peak_rss_mb_before_fit": round(rss_before, 1), "peak_rss_mb": round(_peak_rss_mb(), 1),
           "predictions_finite": finite, "metrics_computed": False,
           "n_iter": info.get("n_iter"), "threads": thread_settings(cfg), "hardware": _hardware(), **extra}
    if fam == "lr":   # feature-stage timing for the projection: one donor-map build (all replicates), after the fit
        from .features import donor_maps
        t0 = time.perf_counter()
        donor_maps(ctx.tab, cfg, ctx.frozen)
        res["seconds_donor_maps"] = round(time.perf_counter() - t0, 2)
        res["peak_rss_mb_after_donor_maps"] = round(_peak_rss_mb(), 1)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    return res


def _hardware() -> dict:
    """CPU count, memory and platform as seen by the process (inside Docker: the VM's limits)."""
    mem = None
    try:
        with open("/proc/meminfo") as fh:
            mem = round(int(fh.readline().split()[1]) / 1024)
    except OSError:
        try:
            mem = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
                        / 2 ** 20)
        except (OSError, ValueError):
            pass
    try:
        cpus_allowed = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus_allowed = os.cpu_count()
    quota = None
    try:
        q, period = open("/sys/fs/cgroup/cpu.max").read().split()
        quota = None if q == "max" else round(int(q) / int(period), 2)
    except (OSError, ValueError):
        pass
    return {"cpu_count": os.cpu_count(), "cpus_allowed": cpus_allowed, "cgroup_cpu_quota": quota,
            "mem_total_mb": mem, "platform": platform_string(), "machine": platform.machine(),
            "in_container": Path("/.dockerenv").exists()}


def project_budget(cfg, pilots: dict) -> dict:
    """Extrapolate the planned fits of protocol 12.1 from the three pilots (12.2).

    Every fit is scaled by its fitting rows relative to fold 3 (the pilot fold). Two projections:
    * upper bound (decides the fallback): every LR fit costs the LR-D pilot (C = 10), every HGB fit the HGB-D pilot
      (lr 0.03, 31 leaves, 1,500 iterations with staged scoring), every MLP fit the (128, 32) 30-epoch pilot;
    * scaled estimate: LR and HGB fits scaled by the arm's model-matrix width relative to D, HGB lr-0.1
      configurations by 500/1,500 iterations; MLP as the upper bound.
    Features and donor maps are added from the measured stage times (CONTEXT_BUILDS builds); the evaluation and
    bootstrap stage only when a time is given."""
    rows = pilots["lr"]["fit_rows_by_origin"]
    cols = pilots["lr"]["columns_by_arm"]
    base = rows["fold3"]
    dev = sum(rows[f"fold{k}"] for k in (1, 2, 3)) / base
    win = sum(rows[f"window{k}"] for k in range(1, 7)) / base
    t = {f: pilots[f]["seconds_fit_total"] for f in ("lr", "hgb", "mlp")}
    R = int(cfg["swap"]["replicates"])
    n_c = len(cfg["models"]["lr"]["C_grid"])
    hgb_lr = [float(x) for x in cfg["models"]["hgb"]["learning_rate"]]
    n_hgb_per_lr = len(cfg["models"]["hgb"]["max_leaf_nodes"]) * len(cfg["models"]["hgb"]["min_samples_leaf"])
    from .models import hgb_checkpoints
    it = {lr: max(hgb_checkpoints(cfg, lr)) for lr in hgb_lr}
    it_max = max(it.values())

    def w(arm, kind, scaled):
        base_arm = {"Dc_sh": "Dc", "Dsh": "D"}.get(arm, arm)
        return cols[f"{base_arm}:{kind}"] / cols[f"D:{kind}"] if scaled else 1.0

    def components(scaled):
        lr_tuned = ["A", "B", "C", "Dm", "Dc", "D", "Dc_sh", "Dsh"]
        c = {
            "lr_selection_tuned": sum(n_c * dev * t["lr"] * w(a, "linear", scaled) for a in lr_tuned),
            "lr_selection_slot_only": dev * t["lr"] * w("S", "linear", scaled),
            "lr_assessment": sum(win * t["lr"] * w(a, "linear", scaled) for a in ("S", "A", "B", "C", "Dm", "Dc", "D")),
            "lr_swap_dev_replicates": sum((R - 1) * dev * t["lr"] * w(a, "linear", scaled) for a in ("Dc_sh", "Dsh")),
            "lr_swap_assessment": sum(R * win * t["lr"] * w(a, "linear", scaled) for a in ("Dc_sh", "Dsh")),
            "hgb_selection": sum(n_hgb_per_lr * dev * t["hgb"] * w(a, "tree", scaled)
                                 * sum((it[lr] / it_max if scaled else 1.0) for lr in hgb_lr)
                                 for a in ("C", "Dm", "Dc", "D")),
            "hgb_assessment": sum(win * t["hgb"] * w(a, "tree", scaled) for a in ("C", "Dm", "Dc", "D")),
            "mlp_selection": len(cfg["models"]["mlp"]["seeds"]) * 8 * dev * t["mlp"],
            "mlp_assessment": len(cfg["models"]["mlp"]["seeds"]) * win * t["mlp"],
            # 154 LR refits (12.3) at window scale; scaled: mean width over the LR arms
            "lr_sensitivity_154": 154 / 6 * win * t["lr"] * (
                np.mean([w(a, "linear", True) for a in ("S", "A", "B", "C", "Dm", "Dc", "D")]) if scaled else 1.0),
        }
        return c

    fixed = {"features_and_donor_maps": float(pilots.get("stage_seconds", {}).get("features_and_donor_maps", 0.0)),
             "evaluation_and_bootstrap": float(pilots.get("stage_seconds", {}).get("evaluation_and_bootstrap", 0.0))}
    upper, scaled = components(False), components(True)
    tot_u = (sum(upper.values()) + sum(fixed.values())) / 3600
    tot_s = (sum(scaled.values()) + sum(fixed.values())) / 3600
    budget = float(cfg["pilot"]["budget_hours"])
    peak = max(max(pilots[f]["peak_rss_mb"], pilots[f].get("peak_rss_mb_after_donor_maps", 0.0))
               for f in ("lr", "hgb", "mlp"))
    return {"assumptions": project_budget.__doc__.split("\n\n")[1].strip(),
            "row_scale": {"dev_folds_vs_fold3": round(dev, 3), "windows_vs_fold3": round(win, 3)},
            "upper_bound_hours": {k: round(v / 3600, 3) for k, v in upper.items()},
            "scaled_estimate_hours": {k: round(v / 3600, 3) for k, v in scaled.items()},
            "fixed_stage_hours": {k: round(v / 3600, 3) for k, v in fixed.items()},
            "summary": {"projected_hours_upper_bound": round(tot_u, 2),
                        "projected_hours_scaled_estimate": round(tot_s, 2), "budget_hours": budget,
                        "fits_remaining": 96 + 3 + 42 + 24 + 60 + 96 + 24 + 72 + 18 + 154,   # 592 minus 3 pilots
                        "peak_rss_mb_largest_pilot": peak,
                        "fallback_needed": tot_u > budget,
                        "fallback_steps": [] if tot_u <= budget else "apply 12.2 fallback order"}}


def _run_dir(cfg, ref) -> Path:
    p = Path(ref)
    return p if p.is_dir() else cfg.output_dir() / ref


def cmd_budget(cfg, args):
    """Re-project the 20 h budget from measured wall-clock (F4 option c). Reads timing fields of the manifests and
    the selected `hp` of each LR arm; no score is read or printed."""
    from .budget import reproject
    tdir, pdir = _run_dir(cfg, args.tuning_run), _run_dir(cfg, args.pilot_run)
    man = json.loads((tdir / "manifest.json").read_text())
    if man.get("selection_stage") != "tuning" or man.get("status") != "ok":
        raise SystemExit(f"{tdir.name} is not a finished Track P tuning run")
    sel = json.loads((tdir / "selection.json").read_text())
    selected_C = {k[3:]: float(v["hp"]["C"]) for k, v in sel.items() if k.startswith("lr_") and isinstance(v, dict)}
    pilots = json.loads((pdir / "pilot.json").read_text())["pilots"]
    elapsed = {tdir.name: float(man["wall_seconds"]),
               pdir.name: float(json.loads((pdir / "manifest.json").read_text())["wall_seconds"])}
    for ref in args.elapsed_run:
        d = _run_dir(cfg, ref)
        elapsed[d.name] = float(json.loads((d / "manifest.json").read_text())["wall_seconds"])
    res = reproject(cfg, man, selected_C, pilots, elapsed, 3600 * args.evaluation_hours)
    slow = reproject(cfg, man, selected_C, pilots, elapsed, 3600 * args.evaluation_hours, slowest_C=True)
    res["cross_check_slowest_C"] = {"lr_C_values": slow["lr_C_values"], "lr_beta": slow["lr_beta"],
                                    "projected_total_hours_no_fallback": slow["ladder"][0]["projected_total_hours"],
                                    "decision_if_it_decided": slow["decision"]}
    text = json.dumps(res, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return res


def cmd_smoke(cfg, args):
    """Synthetic data through every stage; on the real extract only audit, features and development folds with
    permuted labels; then the test suite."""
    from .selection import Context, develop, permute_within_blocks
    run = Run(cfg, "smoke", args.allow_dirty, "synthetic+real")
    summary = {}
    a = argparse.Namespace(**vars(args))
    a.dataset = "synthetic"
    ds = get_dataset(cfg, "synthetic")
    summary["synthetic_audit"] = {k: v for k, v in cmd_audit(cfg, a, run)["observed_dedup"].items()
                                  if k in ("rows", "positives", "assessment_rows", "unseen_rows")}
    a.track, a.use_run, a.owner_approved = "all", [], False
    ctx, sel = cmd_select(cfg, a, run, ds)
    res = cmd_assess(cfg, a, run, ctx, sel)
    ev = cmd_evaluate(cfg, a, run, ctx, sel, res["preds"])
    summary["synthetic_primary"] = {k: ev["bootstrap"][k] for k in ("cos|all", "pers|all", "cos|unseen")}
    summary["synthetic_track_S"] = sel["track_S"]
    if os.environ.get("APC_DATA_DIR"):
        a.dataset = "real"
        audit = cmd_audit(cfg, a, run)
        summary["real_audit"] = {k: audit[k] for k in ("passed", "all_match", "mismatches", "explained_mismatches",
                                                         "unexplained_mismatches")}
        rds = get_dataset(cfg, "real")
        tab = permute_within_blocks(rds.table, int(cfg["negative_control"]["permutation_seed"]),
                                    float(cfg["data"]["negative_retention"]))
        rctx = Context(cfg, rds, run, table=tab)
        scores, configs, failed, _ = develop(rctx, "lr", "D", None, [{"C": 1.0}])
        summary["real_permuted_dev_lr_D"] = {"sauc": scores.get((0, None)), "failed": failed}
        run.log(f"real extract, permuted labels, LR D C=1 on folds 1-3: dev sAUC {scores.get((0, None))}")
    run.write_json("smoke-summary.json", summary)
    if not args.skip_tests:
        rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", "not slow", str(REPO / "tests")],
                            cwd=REPO).returncode
        summary["pytest_returncode"] = rc
        run.write_json("smoke-summary.json", summary)
    summary["ok"] = summary.get("pytest_returncode", 0) == 0 and summary.get("real_audit", {}).get("passed", True) \
        is not False
    run.write_json("smoke-summary.json", summary)
    run.finish("ok" if summary["ok"] else "failed")
    return summary


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(prog="apc", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, dataset=True):
        sp.add_argument("--config", default=str(REPO / "configs" / "protocol_v1.yaml"))
        sp.add_argument("--allow-dirty", action="store_true", help="non-canonical development run from a dirty tree")
        if dataset:
            sp.add_argument("--dataset", choices=["real", "synthetic"], default="real")
        return sp

    common(sub.add_parser("audit", help="decode, deduplicate, checksums, data audit and U13 check"))
    sp = common(sub.add_parser("smoke", help="synthetic end-to-end run, real-data smoke, test suite"), dataset=False)
    sp.add_argument("--skip-tests", action="store_true")
    sp = common(sub.add_parser("select", help="development-fold selection (protocol 7.2)"))
    sp.add_argument("--track", choices=["P", "S", "robust", "all"], required=True)
    sp.add_argument("--use-run", action="append", help="earlier selection run(s) for --track S")
    sp.add_argument("--stage", choices=["full", "tuning"], default="full",
                    help="tuning: Track P's 96 tuning fits and 3 slot-only fits only (swap replicates 2..R pending)")
    sp.add_argument("--resume-from", action="append", metavar="RUN_ID",
                    help="reuse the completed development fits of an earlier select run (repeatable)")
    sp.add_argument("--fallback-steps", type=int, default=0, metavar="K",
                    help="apply protocol 12.2 fallback steps 1..K (record the decision in docs/deviations.md first)")
    sp.add_argument("--owner-approved", action="store_true")
    sp = common(sub.add_parser("assess", help="outer refits, one prediction per assessment row"))
    sp.add_argument("--selection-run", required=True)
    sp.add_argument("--owner-approved", action="store_true")
    sp = common(sub.add_parser("evaluate", help="metrics, paired bootstrap, result tables"))
    sp.add_argument("--assessment-run", required=True)
    sp.add_argument("--owner-approved", action="store_true")
    sp.add_argument("--bootstrap-b", type=int, default=None)
    common(sub.add_parser("negative-control", help="protocol test 5 (permuted labels, fold 3)"))
    sp = common(sub.add_parser("pilot", help="timing pilots (protocol 12.2); no metrics"))
    sp.add_argument("--family", choices=["lr", "hgb", "mlp"])
    sp.add_argument("--out")
    sp = common(sub.add_parser("budget", help="timing-only re-projection after the Track P tuning stage (F4)"),
                dataset=False)
    sp.add_argument("--tuning-run", required=True, help="run id or directory of `select --track P --stage tuning`")
    sp.add_argument("--pilot-run", required=True, help="run id or directory of the timing pilots")
    sp.add_argument("--elapsed-run", action="append", default=[],
                    help="further run(s) whose wall-clock counts against the budget (e.g. an earlier pilot run)")
    sp.add_argument("--evaluation-hours", type=float, default=0.2)
    sp.add_argument("--out")
    sp = common(sub.add_parser("sensitivity", help="protocol 12.3 sensitivity refits and zero-fit aggregates"))
    sp.add_argument("--assessment-run", required=True)
    sp.add_argument("--selection-run", required=True, help="select run holding the development predictions")
    sp.add_argument("--evaluation-run", help="registered evaluation run (its contrasts must be reproduced)")
    sp.add_argument("--only", action="append", metavar="ANALYSIS", help="restrict to some analyses (development)")
    sp.add_argument("--resume-from", action="append", metavar="RUN_ID",
                    help="reuse the completed fits of an earlier sensitivity run (identical provenance only)")
    sp.add_argument("--bootstrap-b", type=int, default=None)
    sp.add_argument("--owner-approved", action="store_true")
    sp = common(sub.add_parser("report-tables", help="aggregate result tables (results/*.csv) from run outputs"),
                dataset=False)
    sp.add_argument("--evaluation-run", required=True)
    sp.add_argument("--assessment-run", required=True)
    sp.add_argument("--sensitivity-run", required=True)
    sp.add_argument("--out", default=str(REPO / "results"))
    sp = common(sub.add_parser("figures", help="vector figures and web specs from results/*.csv"), dataset=False)
    sp.add_argument("--results", default=str(REPO / "results"))
    sp.add_argument("--profile", choices=["release", "print"], default="release",
                    help="print: PDF variants laid out for a 130 mm text block, used by the report (written to --out)")
    sp.add_argument("--out", default=None,
                    help="output directory of --profile print (default: report/figures)")
    sp = sub.add_parser("manifest", help="manifest verify --run-id <id>")
    sp.add_argument("action", choices=["verify"])
    sp.add_argument("--run-id", required=True)
    sp.add_argument("--config", default=str(REPO / "configs" / "protocol_v1.yaml"))

    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd not in ("figures", "report-tables"):   # these read aggregate files only (no BLAS, no OpenMP)
        _limit_threads(cfg)
    if args.cmd == "audit":
        return 0 if cmd_audit(cfg, args).get("passed") in (True, None) else 1
    elif args.cmd == "smoke":
        s = cmd_smoke(cfg, args)
        return 0 if s["ok"] else 1
    elif args.cmd == "select":
        cmd_select(cfg, args)
    elif args.cmd == "assess":
        cmd_assess(cfg, args)
    elif args.cmd == "evaluate":
        cmd_evaluate(cfg, args)
    elif args.cmd == "negative-control":
        return 0 if cmd_negative_control(cfg, args)["passed"] else 1
    elif args.cmd == "pilot":
        cmd_pilot(cfg, args)
    elif args.cmd == "budget":
        res = cmd_budget(cfg, args)
        return 0 if res["decision"]["within_budget"] else 3
    elif args.cmd == "sensitivity":
        out = cmd_sensitivity(cfg, args)
        return 0 if out["fit_counts"]["failed"] == 0 and out["fit_counts"]["hash_mismatch"] == 0 else 4
    elif args.cmd == "report-tables":
        from .report import write_tables
        res = write_tables(cfg, args)
        print(json.dumps(res, indent=1))
    elif args.cmd == "figures":
        from .figures import PRINT_DIR, render_all, render_print
        if args.profile == "print":
            res = render_print(Path(args.results), Path(args.out) if args.out else REPO / PRINT_DIR)
        else:
            if args.out:
                p.error("--out applies to --profile print; the release is written to <results>/figures")
            res = render_all(Path(args.results))
        print(json.dumps(res, indent=1))
    elif args.cmd == "manifest":
        res = verify(cfg, args.run_id)
        print(json.dumps(res, indent=1))
        return 0 if res["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
