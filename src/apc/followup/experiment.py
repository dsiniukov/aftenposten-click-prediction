"""Exploratory follow-up runner (December 2026): development data only, never the assessment blocks.

    python -m apc.followup.experiment <stage> [options]

Stages, in order:
  audit        schema, row counts and boundary facts of the restricted development table (no model)
  reconstruct  rebuild the registered LR D, HGB D and MLP D development fits on V1 and V2 and compare their
               predictions with the stored protocol-v1 fits (V3 is not compared)
  pilot        timing only: one fit of each family on the fold-2 fitting set; no metric is computed
  tune         every grid on V1 and V2; selection frozen to frozen.json; then the two fixed variants on V1 and V2
  curve        learning curve of the frozen HGB D, MLP D and interaction network on V1 and V2 (descriptive)
  evaluate     V3 (b8) once: refit every frozen model on the fold-3 fitting rows and score b8; refuses to run twice
  analyse      V3 metrics, paired article-cluster bootstrap, calibration and extremes; aggregate JSON only

Row-level predictions stay in the git-ignored run directory. Nothing reads or writes an assessment block.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

from ..config import REPO, canonical_json, load_config, sha256_file, sha256_text
from ..features import Prep, frozen_constants
from ..manifest import Run, _json_default, config_id
from ..metrics import population_metrics, sauc
from ..models import FitFailure, build_mlp, fit_hgb, fit_lr, hgb_checkpoints, hgb_grid, hgb_staged, lr_grid, mlp_grid
from ..splits import block_rows, fit_rows, fold_specs, index_hash
from .devdata import FIRST_ASSESSMENT_BLOCK, BoundaryViolation, assert_development_only, load_development
from .features import FollowupStore, followup_config, std_column_mask
from .nets import build_ianet, layout_from_columns, n_params, train_net

FCFG_PATH = REPO / "configs" / "followup_2026-12.yaml"
KIND = {"lr": "linear", "mlp": "linear", "ianet": "linear", "hgb": "tree"}


def load_fcfg(path=None) -> dict:
    with open(path or FCFG_PATH) as fh:
        return yaml.safe_load(fh)


def code_sha256() -> str:
    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for p in sorted(root.rglob("*.py")):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Grids and keys
# ---------------------------------------------------------------------------------------------------------------

def ianet_grid(fcfg):
    g = fcfg["families"]["ianet"]
    out = [{"proj_dim": int(k), "head": tuple(int(x) for x in h), "learning_rate": float(lr),
            "dropout": float(g["dropout"]), "weight_decay": float(g["weight_decay"])}
           for k in g["proj_dim"] for h in g["head"] for lr in g["learning_rate"]]
    return sorted(out, key=lambda c: (c["proj_dim"], len(c["head"]), sum(c["head"]), -c["learning_rate"]))


def family_grid(family, cfg, fcfg):
    if family == "lr":
        return lr_grid(cfg)
    if family == "hgb":
        return hgb_grid(cfg)
    if family == "mlp":
        return mlp_grid(cfg)
    if family == "ianet":
        return ianet_grid(fcfg)
    raise ValueError(family)


def checkpoints(family, hp, cfg, fcfg):
    if family == "lr":
        return [None]
    if family == "hgb":
        return hgb_checkpoints(cfg, hp["learning_rate"])
    if family == "mlp":
        return [int(e) for e in cfg["models"]["mlp"]["checkpoints"]]
    return [int(e) for e in fcfg["families"]["ianet"]["checkpoints"]]


def seeds_of(family, cfg, fcfg):
    if family == "mlp":
        return [int(s) for s in cfg["models"]["mlp"]["seeds"]]
    if family == "ianet":
        return [int(s) for s in fcfg["families"]["ianet"]["seeds"]]
    return [None]


def complexity(family, hp, ck):
    ck = 0 if ck is None else ck
    if family == "lr":
        return (hp["C"],)
    if family == "hgb":
        return (hp["max_leaf_nodes"], -hp["min_samples_leaf"], -hp["learning_rate"], ck)
    if family == "mlp":
        return (len(hp["hidden"]), sum(hp["hidden"]), -hp["dropout"], -hp["learning_rate"], ck)
    return (hp["proj_dim"], len(hp["head"]), sum(hp["head"]), -hp["learning_rate"], ck)


def fit_key(family, arm, hp, fold, seed, variant, fit_sha, ev_sha) -> str:
    blob = {"family": family, "arm": arm, "hp": hp, "fold": fold, "seed": seed, "variant": variant,
            "fit": fit_sha, "ev": ev_sha, "features": "followup-features-1"}
    return f"{family}-{arm}-f{fold}-{sha256_text(canonical_json(blob))[:16]}"


def model_name(family, arm, variant=None):
    return variant if variant else f"{family}_{arm}"


# ---------------------------------------------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self, cfg0, fcfg, ds, run: Run | None, cache_dir: Path | None):
        self.cfg0, self.fcfg, self.ds, self.run = cfg0, fcfg, ds, run
        self.cfg = followup_config(cfg0, fcfg)
        self.tab = ds.table
        assert_development_only(self.tab, self.cfg)
        self.frozen = frozen_constants(self.tab, self.cfg)
        t0 = time.perf_counter()
        self.store = FollowupStore(self.tab, self.cfg, self.frozen, fcfg)
        self.store_seconds = time.perf_counter() - t0
        self.y = self.tab["y"].astype(np.int64)
        self.block = self.tab["block"]
        self.folds = {f["fold"]: f for f in fold_specs(self.cfg)}
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self._mats = {}
        self.allow_v3 = False

    def log(self, msg):
        if self.run is not None:
            self.run.log(msg)
        else:
            print(msg, flush=True)

    def rows(self, fold, recent_blocks=None):
        f = self.folds[fold]
        if f["block"] >= FIRST_ASSESSMENT_BLOCK:
            raise BoundaryViolation("fold scores an assessment block")
        if fold == int(self.fcfg["folds"]["evaluation"]) and not self.allow_v3:
            raise BoundaryViolation("V3 (b8) may only be scored by the evaluate stage after the selection is frozen")
        FIT = fit_rows(self.tab, self.cfg, f["origin"])
        if recent_blocks is not None:
            top = int(self.block[FIT].max())
            FIT = FIT[self.block[FIT] > top - int(recent_blocks)]
        EV = block_rows(self.tab, f["block"])
        return FIT, EV

    def matrices(self, family, arm, fold, FIT, EV, clip=None):
        kind = KIND[family]
        key = (kind, arm, fold, index_hash(FIT), clip)
        if key not in self._mats:
            if len(self._mats) >= 2:
                self._mats.pop(next(iter(self._mats)))
            prep = Prep(self.cfg, arm, kind).fit(self.store, FIT)
            Xf = prep.transform(self.store, FIT)
            Xe = prep.transform(self.store, EV)
            if clip is not None:
                m = std_column_mask(prep, self.store)
                Xf[:, m] = np.clip(Xf[:, m], -clip, clip)
                Xe[:, m] = np.clip(Xe[:, m], -clip, clip)
            self._mats[key] = (prep, Xf, Xe)
        return self._mats[key]

    # -- one fit, scored at checkpoints, cached on disk ------------------------------------------------------
    def fit_score(self, family, arm, hp, fold, seed=None, recent_blocks=None, variant=None, cps=None):
        FIT, EV = self.rows(fold, recent_blocks)
        fit_sha, ev_sha = index_hash(FIT), index_hash(EV)
        cps = cps if cps is not None else checkpoints(family, hp, self.cfg, self.fcfg)
        key = fit_key(family, arm, hp, fold, seed, variant, fit_sha, ev_sha) + f"-{'_'.join(map(str, cps))}"
        path = self.cache_dir / f"{key}.npz" if self.cache_dir is not None else None
        if path is not None and path.exists():
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                out = {(None if k == "none" else int(k)): z[f"cp_{k}"] for k in meta["checkpoints"]}
            return out, meta["record"], EV
        clip = None
        if variant and variant.endswith("clip"):
            clip = float(self.fcfg["variants"]["ianet_clip"]["clip"])
        prep, Xf, Xe = self.matrices(family, arm, fold, FIT, EV, clip)
        yf = self.y[FIT]
        cfg, fc = self.cfg, self.fcfg
        t0 = time.perf_counter()
        info = {}
        if family == "lr":
            m, info = fit_lr(Xf, yf, hp["C"], cfg)
            out = {None: m.predict_proba(Xe)[:, 1].astype(np.float64)}
        elif family == "hgb":
            m, info = fit_hgb(Xf, yf, prep.categorical_mask(), hp, max(cps), cfg)
            out = hgb_staged(m, Xe, cps)
        elif family == "mlp":
            mc = cfg["models"]["mlp"]
            _, out, info = train_net(lambda torch: build_mlp(torch, Xf.shape[1], hp["hidden"], hp["dropout"]),
                                     Xf, yf, seed, max(cps), hp["learning_rate"], 0.0, mc["batch_size"],
                                     mc["threads"], X_eval=Xe, record=cps)
        elif family == "ianet":
            g = fc["families"]["ianet"]
            lay = layout_from_columns(prep.columns)
            _, out, info = train_net(lambda torch: build_ianet(torch, lay, hp["proj_dim"], hp["head"], hp["dropout"]),
                                     Xf, yf, seed, max(cps), hp["learning_rate"], hp["weight_decay"], g["batch_size"],
                                     g["threads"], X_eval=Xe, record=cps)
        else:
            raise ValueError(family)
        for p in out.values():
            if not np.all(np.isfinite(p)) or np.std(p) < float(cfg["selection"]["collapse_std"]):
                raise FitFailure("non-finite or collapsed predictions")
        rec = {"family": family, "arm": arm, "hp": hp, "fold": fold, "seed": seed, "variant": variant,
               "recent_blocks": recent_blocks, "fit_rows": int(len(FIT)), "eval_rows": int(len(EV)),
               "fit_rows_sha256": fit_sha, "eval_rows_sha256": ev_sha, "n_features": int(Xf.shape[1]),
               "seconds": round(time.perf_counter() - t0, 3),
               **{k: v for k, v in info.items() if k not in ("seconds",)}}
        rec = json.loads(json.dumps(rec, default=_json_default))
        if path is not None:
            keys = ["none" if k is None else str(int(k)) for k in out]
            meta = {"checkpoints": keys, "record": rec}
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, meta=np.array(json.dumps(meta, sort_keys=True)),
                     **{f"cp_{k}": np.asarray(p) for k, p in zip(keys, out.values())})
            tmp.replace(path)
        if self.run is not None:
            self.run.fit({k: rec[k] for k in ("family", "arm", "fold", "seed", "variant", "recent_blocks",
                                               "fit_rows", "seconds") if k in rec} | {"hp": hp})
        return out, rec, EV


# ---------------------------------------------------------------------------------------------------------------
# Development scoring and selection (V1, V2)
# ---------------------------------------------------------------------------------------------------------------

def develop(ctx: Ctx, family, arm, configs, folds, variant=None, recent_blocks=None, cps=None):
    """{(config index, checkpoint): {'pooled': mean over seeds of pooled sAUC, 'per_seed': [...],
    'per_fold': {fold: mean over seeds}}}, failures, records."""
    seeds = seeds_of(family, ctx.cfg, ctx.fcfg)
    V = np.concatenate([block_rows(ctx.tab, ctx.folds[f]["block"]) for f in folds])
    pos = {int(r): j for j, r in enumerate(V)}
    preds, failed, recs = {}, {}, []
    for f in folds:
        for ci, hp in enumerate(configs):
            if ci in failed:
                continue
            for seed in seeds:
                try:
                    out, rec, EV = ctx.fit_score(family, arm, hp, f, seed, recent_blocks, variant, cps)
                except FitFailure as e:
                    failed[ci] = str(e)
                    ctx.log(f"FAIL {family} {arm} {hp} fold {f} seed {seed}: {e}")
                    break
                recs.append(rec)
                jj = np.array([pos[int(r)] for r in EV])
                for k, p in out.items():
                    preds.setdefault((ci, k, seed), np.full(len(V), np.nan))[jj] = p
    yv, sv = ctx.y[V], ctx.block[V]
    scores = {}
    for (ci, k, seed), p in preds.items():
        if ci in failed:
            continue
        d = scores.setdefault((ci, k), {"per_seed": [], "per_fold": {f: [] for f in folds}})
        d["per_seed"].append(sauc(yv, p, sv))
        for f in folds:
            m = sv == ctx.folds[f]["block"]
            d["per_fold"][f].append(sauc(yv[m], p[m], sv[m]))
    out = {}
    for c, d in scores.items():
        if len(d["per_seed"]) != len(seeds):
            continue
        out[c] = {"pooled": float(np.mean(d["per_seed"])), "per_seed": [float(x) for x in d["per_seed"]],
                  "per_fold": {f: float(np.mean(v)) for f, v in d["per_fold"].items()}}
    return out, failed, recs, {"rows": V, "preds": preds, "seeds": seeds}


def choose(family, scores, configs, eps):
    best = max(v["pooled"] for v in scores.values())
    cand = [c for c, v in scores.items() if v["pooled"] >= best - eps]
    chosen = min(cand, key=lambda c: (complexity(family, configs[c[0]], c[1]), c))
    return chosen, best


def wide_hp(hp, factor):
    return dict(hp, proj_dim=int(hp["proj_dim"]) * factor, head=tuple(int(h) * factor for h in hp["head"]))


# ---------------------------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------------------------

def stage_audit(ctx: Ctx, run: Run):
    t = ctx.tab
    out = {"dev": ctx.ds.record(), "rows_per_block": np.bincount(t["block"]).tolist(),
           "positives_per_block": np.bincount(t["block"], weights=t["y"]).astype(int).tolist(),
           "articles": int(len(np.unique(t["article"]))),
           "max_view_time_minus_cutoff_s": int(t["t"].max()) - ctx.ds.cutoff,
           "rows_at_cutoff_second": int(np.sum(t["t"] == ctx.ds.cutoff)),
           "frozen_constants": ctx.frozen.as_dict(), "feature_store_seconds": round(ctx.store_seconds, 2)}
    roles = {}
    for fno, f in ctx.folds.items():
        FIT = fit_rows(t, ctx.cfg, f["origin"])
        EV = block_rows(t, f["block"])
        fa = np.unique(t["article"][FIT])
        unseen = ~np.isin(t["article"][EV], fa)
        roles[fno] = {"fit_rows": int(len(FIT)), "fit_blocks": [int(t["block"][FIT].min()),
                                                                 int(t["block"][FIT].max())],
                      "fit_latest_closing_minus_origin_s": int(t["A"][FIT].max()) - int(f["origin"]),
                      "eval_block": int(f["block"]), "eval_rows": int(len(EV)),
                      "eval_positives": int(t["y"][EV].sum()), "eval_articles": int(len(np.unique(t["article"][EV]))),
                      "unseen_rows": int(unseen.sum()), "unseen_positives": int(t["y"][EV][unseen].sum()),
                      "unseen_articles": int(len(np.unique(t["article"][EV][unseen])))}
    out["roles"] = roles
    st = ctx.store
    out["followup_features"] = {
        "pop_clk10_zero_share": float(np.mean(st.extra_counts[600] == 0)),
        "pop_clk30_zero_share": float(np.mean(st.extra_counts[1800] == 0)),
        "ix_older_missing_share": float(np.mean(np.isnan(st.cols["ix_older"][:, 0]))),
        "ix_recent_missing_share": float(np.mean(np.isnan(st.cols["ix_recent"][:, 0]))),
    }
    run.write_json("audit.json", out)
    ctx.log(json.dumps({k: v for k, v in out.items() if k != "dev"}, default=_json_default))


def stage_reconstruct(ctx: Ctx, run: Run, v1_dir: Path):
    """Registered D fits rebuilt on V1 and V2 from the restricted table; compared with the protocol-v1 fit cache."""
    from ..models import train_mlp
    cfg0 = ctx.cfg0
    fit_dirs = sorted(d for d in Path(v1_dir).iterdir() if d.is_dir())
    res = []
    cands = [("lr", hp, None) for hp in lr_grid(cfg0)]
    cands.append(("hgb", {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 200}, None))
    cands += [("mlp", {"hidden": (64,), "learning_rate": 0.001, "dropout": 0.2}, s)
              for s in cfg0["models"]["mlp"]["seeds"]]
    for fold in (1, 2):
        FIT, EV = ctx.rows(fold)
        for family, hp, seed in cands:
            cid = config_id(family, "D", hp, cfg0, seed=seed)
            path = next(d / f"{cid}-f{fold}.npz" for d in fit_dirs if (d / f"{cid}-f{fold}.npz").exists())
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                v1 = {(None if k == "none" else int(k)): z[f"cp_{k}"] for k in meta["checkpoints"]}
            same_rows = meta["fit_rows_sha256"] == index_hash(FIT) and meta["eval_rows_sha256"] == index_hash(EV)
            t0 = time.perf_counter()
            if family == "mlp":
                prep, Xf, Xe = ctx.matrices("mlp", "D", fold, FIT, EV)
                cps = [int(e) for e in cfg0["models"]["mlp"]["checkpoints"]]
                _, ours_v1loop, _ = train_mlp(Xf, ctx.y[FIT], hp, seed, max(cps), cfg0, X_eval=Xe, record=cps)
                ours, _, _ = ctx.fit_score("mlp", "D", hp, fold, seed)
                loop_equal = all(np.array_equal(ours[k], ours_v1loop[k]) for k in ours)
            else:
                ours, _, _ = ctx.fit_score(family, "D", hp, fold, seed)
                loop_equal = None
            diffs = [float(np.max(np.abs(ours[k] - v1[k]))) for k in v1]
            yv, sv = ctx.y[EV], ctx.block[EV]
            k_sel = {"hgb": 350, "mlp": 5}.get(family)
            res.append({"family": family, "hp": hp, "seed": seed, "fold": fold, "config_id": cid,
                        "same_rows": same_rows, "checkpoints": len(v1), "max_abs_diff": max(diffs),
                        "identical": all(d == 0.0 for d in diffs), "followup_loop_equals_v1_loop": loop_equal,
                        "sauc_v1": sauc(yv, v1[k_sel], sv), "sauc_reconstructed": sauc(yv, ours[k_sel], sv),
                        "seconds": round(time.perf_counter() - t0, 1)})
            ctx.log(f"reconstruct {family} {hp} seed={seed} fold={fold}: same_rows={same_rows} "
                    f"max|diff|={max(diffs):.3g} loop_equal={loop_equal}")
    run.write_json("reconstruct.json", res)


def stage_pilot(ctx: Ctx, run: Run):
    """Timing only on the fold-2 fitting set (largest tuning fold): the most expensive configuration of each
    family and feature set. Predictions are discarded; no metric is computed."""
    t = {}
    big_hgb = {"learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 50}
    jobs = [("lr", "D", {"C": 10.0}, None), ("hgb", "D", big_hgb, None), ("hgb", "DPI", big_hgb, None),
            ("mlp", "D", {"hidden": (128, 32), "learning_rate": 0.0003, "dropout": 0.2}, 101),
            ("mlp", "DPI", {"hidden": (128, 32), "learning_rate": 0.0003, "dropout": 0.2}, 101),
            ("ianet", "DP", ianet_grid(ctx.fcfg)[-1], 101),
            ("ianet", "DP", wide_hp(ianet_grid(ctx.fcfg)[-1], 4), 101)]
    saved, ctx.cache_dir = ctx.cache_dir, None   # pilot fits are not cached and not reused
    for fam, arm, hp, seed in jobs:
        t0 = time.perf_counter()
        _, rec, _ = ctx.fit_score(fam, arm, hp, 2, seed, variant="pilot")
        t[f"{fam}_{arm}_{'wide' if hp.get('proj_dim', 0) > 32 else 'max'}"] = {
            "seconds": round(time.perf_counter() - t0, 1), "n_features": rec["n_features"],
            "params": rec.get("params")}
        ctx.log(f"pilot {fam} {arm} {hp}: {time.perf_counter() - t0:.1f}s")
    ctx.cache_dir = saved
    run.write_json("pilot.json", t)


def stage_tune(ctx: Ctx, run: Run):
    fc = ctx.fcfg
    folds = [int(f) for f in fc["folds"]["tuning"]]
    eps = float(fc["selection"]["eps_cfg"])
    plan = [("lr", a) for a in fc["families"]["lr"]["arms"]] + [("hgb", a) for a in fc["families"]["hgb"]["arms"]]
    plan += [("ianet", a) for a in fc["families"]["ianet"]["arms"]] + [("mlp", a) for a in fc["families"]["mlp"]["arms"]]
    skip = set(fc.get("runtime", {}).get("skip_models", []))
    tables, frozen = {}, {}
    for family, arm in plan:
        name = model_name(family, arm)
        if name in skip:
            ctx.log(f"skipped {name} (budget cut)")
            continue
        t0 = time.perf_counter()
        configs = family_grid(family, ctx.cfg, fc)
        scores, failed, recs, _ = develop(ctx, family, arm, configs, folds)
        chosen, best = choose(family, scores, configs, eps)
        hp, ck = configs[chosen[0]], chosen[1]
        frozen[name] = {"family": family, "arm": arm, "hp": hp, "checkpoint": ck,
                        "seeds": seeds_of(family, ctx.cfg, fc), "variant": None,
                        "tuning_sauc": scores[chosen], "best_tuning_sauc": best,
                        "cap_bound": (ck == max(checkpoints(family, hp, ctx.cfg, fc))) if ck is not None else None,
                        "params": next((r.get("params") for r in recs if r["hp"] == json.loads(json.dumps(
                            hp, default=_json_default)) and r.get("params")), None)}
        tables[name] = {"configs": configs, "failures": {str(configs[c]): e for c, e in failed.items()},
                        "scores": [{"hp": configs[c[0]], "checkpoint": c[1], **v} for c, v in sorted(scores.items(),
                                   key=lambda x: (x[0][0], -1 if x[0][1] is None else x[0][1]))],
                        "seconds": round(time.perf_counter() - t0, 1), "fits": len(recs)}
        ctx.log(f"selected {name}: {hp} checkpoint={ck} tuning sAUC={scores[chosen]['pooled']:.5f} "
                f"(best {best:.5f}) [{time.perf_counter() - t0:.0f}s, {len(recs)} fits]")
        run.write_json("tuning.json", tables)
    # freeze before any variant or V3 fit
    for name, v in fc["variants"].items():
        if name.replace("_wide", "").replace("_clip", "") != "ianet" or "ianet_DP" not in frozen or name in skip:
            continue
        base = frozen["ianet_DP"]
        hp = wide_hp(base["hp"], int(v["width_factor"])) if "width_factor" in v else dict(base["hp"])
        frozen[name] = {"family": "ianet", "arm": base["arm"], "hp": hp, "checkpoint": base["checkpoint"],
                        "seeds": base["seeds"], "variant": name, "fixed_after_selection": True}
    blob = canonical_json(json.loads(json.dumps(frozen, default=_json_default)))
    run.write_json("frozen.json", {"models": frozen, "sha256": sha256_text(blob),
                                   "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    ctx.log(f"frozen {len(frozen)} models, sha256 {sha256_text(blob)[:16]}")
    # fixed variants on V1/V2 (descriptive; not used for any choice)
    var = {}
    for name, m in frozen.items():
        if not m.get("variant"):
            continue
        sc, failed, recs, _ = develop(ctx, "ianet", m["arm"], [m["hp"]], folds, variant=name,
                                      cps=[int(m["checkpoint"])])
        var[name] = {"tuning_sauc": sc.get((0, int(m["checkpoint"]))), "failures": failed,
                     "params": recs[0].get("params") if recs else None,
                     "seconds": sum(r["seconds"] for r in recs)}
        ctx.log(f"variant {name}: {var[name]['tuning_sauc']}")
    run.write_json("variants-tuning.json", var)


def load_frozen(path: Path) -> dict:
    with open(path) as fh:
        fz = json.load(fh)
    blob = canonical_json(fz["models"])
    if sha256_text(blob) != fz["sha256"]:
        raise SystemExit("frozen.json was modified after it was written")
    for m in fz["models"].values():
        if m["family"] == "mlp":
            m["hp"]["hidden"] = tuple(m["hp"]["hidden"])
        if m["family"] == "ianet":
            m["hp"]["head"] = tuple(m["hp"]["head"])
    return fz


def stage_curve(ctx: Ctx, run: Run, frozen: dict):
    fc = ctx.fcfg
    folds = [int(f) for f in fc["folds"]["tuning"]]
    sizes = fc["learning_curve"]["recent_fit_blocks"]
    out = []
    for name in fc["learning_curve"]["models"]:
        if name not in frozen["models"]:
            continue
        m = frozen["models"][name]
        for k in sizes:
            rb = None if k == "all" else int(k)
            sc, failed, recs, _ = develop(ctx, m["family"], m["arm"], [m["hp"]], folds, recent_blocks=rb,
                                          cps=None if m["checkpoint"] is None else [int(m["checkpoint"])])
            key = (0, None if m["checkpoint"] is None else int(m["checkpoint"]))
            fit_rows_by_fold = {r["fold"]: r["fit_rows"] for r in recs}
            out.append({"model": name, "recent_blocks": k, "fit_rows": fit_rows_by_fold, **(sc.get(key) or {}),
                        "failures": failed})
            ctx.log(f"curve {name} k={k}: {sc.get(key, {}).get('per_fold')}")
            run.write_json("curve.json", out)


def stage_evaluate(ctx: Ctx, run: Run, frozen: dict, tune_dir: Path):
    marker = tune_dir / "v3-evaluated.json"
    if marker.exists():
        raise SystemExit(f"V3 was already scored for this frozen selection ({marker}); it is scored once")
    marker.write_text(json.dumps({"run_id": run.run_id, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                      time.gmtime())}))
    ctx.allow_v3 = True
    fold = int(ctx.fcfg["folds"]["evaluation"])
    preds, recs = {}, []
    EV = None
    for name, m in frozen["models"].items():
        cps = [None] if m["checkpoint"] is None else [int(m["checkpoint"])]
        for seed in m["seeds"]:
            out, rec, EV = ctx.fit_score(m["family"], m["arm"], m["hp"], fold, seed, variant=m.get("variant"),
                                         cps=None if cps == [None] else cps)
            preds[f"{name}|{seed}"] = out[cps[0]]
            recs.append(rec)
            ctx.log(f"V3 {name} seed={seed}: fitted in {rec['seconds']}s")
    np.savez(run.dir / "v3-predictions.npz", rows=EV, **{k.replace("|", "__"): v for k, v in preds.items()})
    run.write_json("v3-fits.json", recs)


def stage_analyse(ctx: Ctx, run: Run, frozen: dict, eval_dir: Path, tune_dir: Path):
    from ..bootstrap import paired_cluster_bootstrap
    fc = ctx.fcfg
    z = np.load(eval_dir / "v3-predictions.npz")
    rows = z["rows"]
    if int(ctx.block[rows].max()) != 8 or int(ctx.block[rows].min()) != 8:
        raise BoundaryViolation("V3 predictions are not exactly block b8")
    members = {}
    for k in z.files:
        if k == "rows":
            continue
        name, seed = k.split("__")
        members.setdefault(name, []).append((seed, z[k]))
    y, art, omega = ctx.y[rows], ctx.tab["article"][rows], ctx.tab["omega"][rows]
    stratum = ctx.block[rows]
    preds = {n: [p for _, p in sorted(v)] for n, v in members.items()}
    contrasts = {"primary": tuple(fc["comparisons"]["primary"])}
    contrasts.update({k: tuple(v) for k, v in fc["comparisons"]["secondary"].items()})
    contrasts = {k: v for k, v in contrasts.items() if v[0] in preds and v[1] in preds}
    fa = np.unique(ctx.tab["article"][fit_rows(ctx.tab, ctx.cfg, ctx.folds[3]["origin"])])
    unseen = ~np.isin(art, fa)
    support = {"rows": int(len(rows)), "positives": int(y.sum()), "negatives": int((1 - y).sum()),
               "articles": int(len(np.unique(art))), "unseen_articles": int(len(np.unique(art[unseen]))),
               "unseen_positives": int(y[unseen].sum()), "unseen_rows": int(unseen.sum())}
    use_unseen = support["unseen_articles"] >= 30 and support["unseen_positives"] >= 500
    slices = {"all": np.ones(len(rows), dtype=bool)}
    if use_unseen:
        slices["unseen"] = unseen
    B, seed = int(fc["bootstrap"]["B"]), int(fc["bootstrap"]["seed"])
    t0 = time.perf_counter()
    boot = paired_cluster_bootstrap(preds, y, stratum, art, slices, B, seed, contrasts)
    # per-seed contrasts against single-member baselines (seed variation vs sampling uncertainty)
    per_seed = {}
    for cname, (a, b) in contrasts.items():
        if len(preds[a]) > 1 and len(preds[b]) == 1:
            one = {f"{a}#{i}": [p] for i, p in enumerate(preds[a])}
            one[b] = preds[b]
            cs = {f"{cname}#{i}": (f"{a}#{i}", b) for i in range(len(preds[a]))}
            per_seed[cname] = paired_cluster_bootstrap(one, y, stratum, art, {"all": slices["all"]}, B, seed, cs)
    boot_seconds = time.perf_counter() - t0
    metrics = {}
    retention = float(ctx.cfg["data"]["negative_retention"])
    for n, ps in preds.items():
        rows_m = []
        for i, p in enumerate(ps):
            pm = population_metrics(y, p, stratum, omega, retention)
            ext = p > 0.99
            rows_m.append({"seed_index": i, "sauc": sauc(y, p, stratum), "log_loss": pm["log_loss"],
                           "brier": pm["brier"], "calibration_intercept": pm["calibration_intercept"],
                           "calibration_slope": pm["calibration_slope"], "ap_population": pm["ap_population"],
                           "share_above_0_99_sample_scale": float(ext.mean()),
                           "n_above_0_99_sample_scale": int(ext.sum()),
                           "articles_above_0_99": int(len(np.unique(art[ext]))),
                           "reliability": pm["reliability"],
                           "sauc_unseen": sauc(y[unseen], p[unseen], stratum[unseen]) if unseen.any() else None})
        metrics[n] = rows_m
    with open(tune_dir / "tuning.json") as fh:
        tuning = json.load(fh)
    run.write_json("analysis.json", {"support": support, "unseen_slice_reported": use_unseen,
                                     "bootstrap": boot, "per_seed_bootstrap": per_seed, "metrics": metrics,
                                     "contrasts": contrasts, "frozen": frozen["models"],
                                     "bootstrap_seconds": round(boot_seconds, 1),
                                     "tuning_selected": {k: v["tuning_sauc"] for k, v in frozen["models"].items()
                                                         if "tuning_sauc" in v}})
    ctx.log(json.dumps({k: (v["estimate"], v["ci_low"], v["ci_high"]) for k, v in boot.items()
                        if "|all" in k and not k.startswith("auc:")}, default=_json_default))


# ---------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m apc.followup.experiment")
    ap.add_argument("stage", choices=["audit", "reconstruct", "pilot", "tune", "curve", "evaluate", "analyse"])
    ap.add_argument("--followup-config", default=str(FCFG_PATH))
    ap.add_argument("--tune-run", help="run id of the tune stage (curve, evaluate, analyse)")
    ap.add_argument("--evaluate-run", help="run id of the evaluate stage (analyse)")
    ap.add_argument("--v1-selection-dir", default="/v1sel",
                    help="directory holding the fits/ folders of the protocol-v1 selection runs (folds 1 and 2 are read)")
    ap.add_argument("--skip", default="", help="comma-separated model names to skip (budget cut, logged)")
    args = ap.parse_args(argv)
    cfg0 = load_config()
    fcfg = load_fcfg(args.followup_config)
    if args.skip:
        fcfg.setdefault("runtime", {})["skip_models"] = [s for s in args.skip.split(",") if s]
    from ..cli import _limit_threads
    _limit_threads(cfg0)
    run = Run(cfg0, f"followup-{args.stage}", allow_dirty=True, dataset="real-development-only")
    out_root = cfg0.output_dir()
    ds = load_development(cfg0)
    run.set(followup_id=fcfg["followup_id"], followup_config_sha256=sha256_file(args.followup_config),
            followup_code_sha256=code_sha256(), data=ds.record(), skip_models=fcfg.get("runtime", {}).get(
                "skip_models", []), image_id=os.environ.get("APC_IMAGE_ID"))
    ctx = Ctx(cfg0, fcfg, ds, run, out_root / "fitcache")
    status = "failed"
    try:
        if args.stage == "audit":
            stage_audit(ctx, run)
        elif args.stage == "reconstruct":
            stage_reconstruct(ctx, run, Path(args.v1_selection_dir))
        elif args.stage == "pilot":
            stage_pilot(ctx, run)
        elif args.stage == "tune":
            stage_tune(ctx, run)
        else:
            tune_dir = out_root / args.tune_run
            frozen = load_frozen(tune_dir / "frozen.json")
            run.set(frozen_sha256=frozen["sha256"], tune_run=args.tune_run)
            if args.stage == "curve":
                stage_curve(ctx, run, frozen)
            elif args.stage == "evaluate":
                stage_evaluate(ctx, run, frozen, tune_dir)
            elif args.stage == "analyse":
                run.set(evaluate_run=args.evaluate_run)
                stage_analyse(ctx, run, frozen, out_root / args.evaluate_run, tune_dir)
        status = "ok"
    finally:
        run.finish(status)


if __name__ == "__main__":
    main()
