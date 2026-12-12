"""Selection and assessment (protocol section 7). Development folds choose everything; assessment rows are scored
once, by the model refitted at their own window origin."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .config import Config
from .data import Dataset, Table
from .features import DonorMaps, FeatureStore, Frozen, Prep, donor_maps, frozen_constants
from .manifest import Run, config_id
from .metrics import sauc
from .models import (FitFailure, complexity_key, fit_hgb, fit_lr, grid, hgb_checkpoints, hgb_hash, hgb_staged,
                     lr_hash, mlp_hash, mlp_predict, train_mlp)
from .splits import assessment_rows, block_rows, fit_rows, fold_specs, index_hash, window_specs

KIND = {"lr": "linear", "mlp": "linear", "hgb": "tree"}


def permute_within_blocks(tab: Table, seed: int, retention: float) -> Table:
    """Negative control (test 5): labels permuted within blocks; omega follows the permuted label, so every
    label-derived input (popularity, donor weights, p-bar) is rebuilt from the permuted labels."""
    rng = np.random.default_rng(seed)
    y = tab["y"].copy()
    for b in np.unique(tab["block"]):
        idx = np.flatnonzero(tab["block"] == b)
        y[idx] = y[idx][rng.permutation(len(idx))]
    cols = dict(tab.cols)
    cols["y"] = y
    cols["omega"] = np.where(y == 1, 1.0, 1.0 / retention)
    return Table(cols)


def code_sha256() -> str:
    """Hash of the package source as it runs (also from a dirty tree or a read-only mount)."""
    h = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for p in sorted(root.rglob("*.py")):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


class FitCache:
    """Completed development fits, one file per (config id, fold): the scored predictions at every checkpoint and
    the fit record, or the failure. New fits are written to this run's `fits/` directory as they finish; fits of
    earlier selection runs (`--resume-from`) are read from theirs. A fit is reused only if its provenance (package
    source, configuration, split, lock, input data) and its fitting and scored rows are identical, so a reused fit
    equals a refit: development fits are deterministic (fixed seeds and thread counts; repeated runs reproduce
    every digest)."""

    def __init__(self, run_dir: Path, sources: dict, provenance: dict):
        self.dir = Path(run_dir) / "fits"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.provenance = provenance
        (self.dir / "provenance.json").write_text(json.dumps(provenance, indent=1, sort_keys=True))
        self.sources = {}
        for run_id, d in sources.items():
            d = Path(d) / "fits"
            try:
                theirs = json.loads((d / "provenance.json").read_text())
            except FileNotFoundError:
                raise SystemExit(f"--resume-from {run_id}: no fit cache in that run") from None
            diff = sorted(k for k in set(theirs) | set(provenance) if theirs.get(k) != provenance.get(k))
            if diff:
                raise SystemExit(f"--resume-from {run_id}: provenance differs ({', '.join(diff)}); its fits would not "
                                 "equal refits, so none are reused")
            self.sources[run_id] = d
        self.reused, self.new = 0, 0

    @staticmethod
    def _name(cid, fold):
        return f"{cid}-f{fold}.npz"

    def get(self, cid, fold, fit_sha, ev_sha):
        for run_id, d in self.sources.items():
            path = d / self._name(cid, fold)
            if not path.exists():
                continue
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                if meta["fit_rows_sha256"] != fit_sha or meta["eval_rows_sha256"] != ev_sha:
                    raise SystemExit(f"cached fit {path.name} of {run_id} was fitted or scored on other rows")
                out = {(None if k == "none" else int(k)): z[f"cp_{k}"] for k in meta["checkpoints"]}
            self.reused += 1
            return out, meta["record"], run_id
        return None

    def put(self, cid, fold, fit_sha, ev_sha, out, record):
        keys = ["none" if k is None else str(int(k)) for k in out]
        meta = {"fit_rows_sha256": fit_sha, "eval_rows_sha256": ev_sha, "checkpoints": keys, "record": record}
        arrays = {f"cp_{k}": np.asarray(p) for k, p in zip(keys, out.values())}
        tmp = self.dir / (self._name(cid, fold) + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, meta=np.array(json.dumps(meta, sort_keys=True, default=str)), **arrays)
        os.replace(tmp, self.dir / self._name(cid, fold))
        self.new += 1


class Context:
    def __init__(self, cfg: Config, ds: Dataset, run: Run | None = None, table: Table | None = None,
                 donors: bool = True, frozen: Frozen | None = None, window=None, log=None,
                 fit_cache: FitCache | None = None):
        self.cfg, self.ds, self.run = cfg, ds, run
        self.cache = fit_cache
        self.tab = table if table is not None else ds.table
        self.frozen = frozen or frozen_constants(self.tab, cfg)
        t0 = time.perf_counter()
        self.donors: DonorMaps | None = donor_maps(self.tab, cfg, self.frozen) if donors else None
        self.donor_seconds = time.perf_counter() - t0
        self.store = FeatureStore(self.tab, cfg, self.frozen, self.donors, window=window)
        self.y = self.tab["y"].astype(np.int64)
        self.block = self.tab["block"]
        self.folds = fold_specs(cfg)
        self.windows = window_specs(cfg)
        self._log = log

    def log(self, msg):
        if self.run is not None:
            self.run.log(msg)
        elif self._log:
            self._log(msg)

    def record(self, **kw):
        if self.run is not None:
            self.run.fit(kw)


# -------------------------------------------------------------------------------------------------------------
# One fit, scored at checkpoints
# -------------------------------------------------------------------------------------------------------------

def _check(p, collapse_std):
    if not np.all(np.isfinite(p)) or np.std(p) < collapse_std:
        raise FitFailure("non-finite or collapsed predictions")


def fit_predict(ctx: Context, family, hp, Xf, yf, Xe, prep: Prep, seed=None, checkpoints=None):
    """Fit once on (Xf, yf); return ({checkpoint: p_e}, info, model). checkpoints=None -> family default."""
    cfg = ctx.cfg
    if family == "lr":
        m, info = fit_lr(Xf, yf, hp["C"], cfg)
        return {None: m.predict_proba(Xe)[:, 1]}, info, m
    if family == "hgb":
        cps = checkpoints or hgb_checkpoints(cfg, hp["learning_rate"])
        m, info = fit_hgb(Xf, yf, prep.categorical_mask(), hp, max(cps), cfg)
        t0 = time.perf_counter()
        out = hgb_staged(m, Xe, cps)
        info["staged_seconds"] = time.perf_counter() - t0
        return out, info, m
    if family == "mlp":
        cps = checkpoints or [int(e) for e in cfg["models"]["mlp"]["checkpoints"]]
        net, out, info = train_mlp(Xf, yf, hp, seed, max(cps), cfg, X_eval=Xe, record=cps)
        return out, info, net
    raise ValueError(family)


def model_hash(family, m):
    return {"lr": lr_hash, "hgb": hgb_hash, "mlp": mlp_hash}[family](m)


# -------------------------------------------------------------------------------------------------------------
# Development (selection)
# -------------------------------------------------------------------------------------------------------------

def develop(ctx: Context, family, arm, rep=None, configs=None, seeds=None, folds=None):
    """Pooled development sAUC of every candidate (configuration x checkpoint), mean over network seeds.
    Returns (scores {(config index, checkpoint): sAUC}, configs, failures, dev predictions)."""
    cfg = ctx.cfg
    configs = configs if configs is not None else grid(family, cfg)
    seeds = seeds if seeds is not None else ([int(s) for s in cfg["models"]["mlp"]["seeds"]] if family == "mlp"
                                             else [None])
    folds = folds if folds is not None else ctx.folds
    V = np.concatenate([block_rows(ctx.tab, f["block"]) for f in folds])
    pos = {int(r): j for j, r in enumerate(V)}
    preds = {}
    failed = {}
    collapse = float(cfg["selection"]["collapse_std"])
    for f in folds:
        FIT = fit_rows(ctx.tab, cfg, f["origin"])
        EV = block_rows(ctx.tab, f["block"])
        fit_sha, ev_sha = index_hash(FIT), index_hash(EV)
        mats = {}

        def matrices():   # built only when some fit of this fold is not cached
            if not mats:
                prep = Prep(cfg, arm, KIND[family]).fit(ctx.store, FIT, rep)
                mats.update(prep=prep, Xf=prep.transform(ctx.store, FIT, rep), Xe=prep.transform(ctx.store, EV, rep))
            return mats

        jj = np.array([pos[int(r)] for r in EV])
        for ci, hp in enumerate(configs):
            if ci in failed:
                continue
            for seed in seeds:
                cid = config_id(family, arm, hp, cfg, rep=rep, seed=seed)
                hit = ctx.cache.get(cid, f["fold"], fit_sha, ev_sha) if ctx.cache is not None else None
                if hit is not None:
                    out, rec, src = hit
                    ctx.record(**rec, reused_from=src)
                    if "failure" in rec:
                        failed[ci] = rec["failure"]
                        ctx.log(f"FAIL (reused from {src}) {family} {arm} rep={rep} cfg={hp} fold={f['fold']} "
                                f"seed={seed}: {rec['failure']}")
                        break
                else:
                    t0 = time.perf_counter()
                    try:
                        m = matrices()
                        out, info, _ = fit_predict(ctx, family, hp, m["Xf"], ctx.y[FIT], m["Xe"], m["prep"], seed)
                        for p in out.values():
                            _check(p, collapse)
                    except FitFailure as e:
                        failed[ci] = str(e)
                        ctx.log(f"FAIL {family} {arm} rep={rep} cfg={hp} fold={f['fold']} seed={seed}: {e}")
                        rec = dict(stage="develop", family=family, arm=arm, rep=rep, hp=hp, fold=f["fold"], seed=seed,
                                   config_id=cid, failure=str(e))
                        ctx.record(**rec)
                        if ctx.cache is not None:
                            ctx.cache.put(cid, f["fold"], fit_sha, ev_sha, {}, _plain(rec))
                        break
                    rec = dict(stage="develop", family=family, arm=arm, rep=rep, hp=hp, fold=f["fold"], seed=seed,
                               config_id=cid, fit_rows=int(len(FIT)), fit_rows_sha256=fit_sha,
                               seconds=round(time.perf_counter() - t0, 3),
                               **{k: v for k, v in info.items() if k != "seconds"})
                    ctx.record(**rec)
                    if ctx.cache is not None:
                        ctx.cache.put(cid, f["fold"], fit_sha, ev_sha, out, _plain(rec))
                for k, p in out.items():
                    preds.setdefault((ci, k, seed), np.full(len(V), np.nan))[jj] = p
    yv, sv = ctx.y[V], ctx.block[V]
    scores = {}
    for (ci, k, seed), p in preds.items():
        if ci in failed:
            continue
        scores.setdefault((ci, k), []).append(sauc(yv, p, sv))
    scores = {c: float(np.mean(v)) for c, v in scores.items() if len(v) == len(seeds)}
    return scores, configs, failed, {"rows": V, "preds": preds, "seeds": seeds}


def _plain(rec):
    """JSON round trip with the manifest's encoder (NumPy scalars, tuples), as the manifest stores the record."""
    from .manifest import _json_default
    return json.loads(json.dumps(rec, default=_json_default))


def choose(family, scores, configs, cfg, eps=None):
    """Cheapest candidate within eps of the best (protocol 7.2 `select`)."""
    if not scores:
        raise RuntimeError(f"every {family} configuration failed")
    eps = float(cfg["selection"]["eps_cfg"] if eps is None else eps)
    best = max(scores.values())
    key = complexity_key(family, cfg)
    cand = [c for c in scores if scores[c] >= best - eps]
    chosen = min(cand, key=lambda c: (key((configs[c[0]], c[1] if c[1] is not None else 0)), c))
    return chosen, scores[chosen], best


def select(ctx: Context, family, arm, rep=None, configs=None, seeds=None):
    scores, configs, failed, dev = develop(ctx, family, arm, rep, configs, seeds)
    chosen, score, best = choose(family, scores, configs, ctx.cfg)
    hp, ck = configs[chosen[0]], chosen[1]
    cap = None
    if family == "hgb":
        cap = ck == max(hgb_checkpoints(ctx.cfg, hp["learning_rate"]))
    table = [{"hp": configs[ci], "checkpoint": k, "dev_sauc": s} for (ci, k), s in sorted(scores.items(),
                                                                                         key=lambda x: x[0])]
    ctx.log(f"selected {family} {arm} rep={rep}: {hp} checkpoint={ck} dev sAUC={score:.5f} (best {best:.5f})")
    return {"family": family, "arm": arm, "rep": rep, "hp": hp, "checkpoint": ck, "dev_sauc": score,
            "best_dev_sauc": best, "cap_bound": cap, "failures": {str(configs[c]): e for c, e in failed.items()},
            "table": table, "dev_rows": dev["rows"],
            "dev_pred": _dev_pred_of(dev, chosen, family, ctx.cfg)}


def _dev_pred_of(dev, chosen, family, cfg):
    """Development predictions of the chosen candidate (networks: one vector per seed, never averaged)."""
    ci, k = chosen
    ps = [dev["preds"][(ci, k, s)] for s in dev["seeds"]]
    return ps if family == "mlp" else ps[0]


def evaluate_fixed(ctx: Context, family, arm, hp, checkpoint=None, rep=None, seeds=None):
    """Development score of one fixed candidate (S at C=1; swap replicates 2-5 at the chosen C)."""
    scores, configs, failed, dev = develop(ctx, family, arm, rep, [hp], seeds)
    if failed:
        raise FitFailure(failed[0])
    return scores[(0, checkpoint)], _dev_pred_of(dev, (0, checkpoint), family, ctx.cfg), dev["rows"]


# -------------------------------------------------------------------------------------------------------------
# Assessment (outer refits)
# -------------------------------------------------------------------------------------------------------------

def assess(ctx: Context, family, arm, hp, checkpoint=None, seed=None, rep=None, rel_reps=()):
    """Refit at each window origin with the chosen candidate; predict that window's rows once.
    rel_reps: for the evaluation-only reliance diagnostic, also score the window rows with swapped profiles under
    the same fitted model and preprocessing."""
    cfg = ctx.cfg
    A = assessment_rows(ctx.tab, cfg)
    pos = {int(r): j for j, r in enumerate(A)}
    pred = np.full(len(A), np.nan)
    origin = np.zeros(len(A), dtype=np.int64)
    rel = {r: np.full(len(A), np.nan) for r in rel_reps}
    hashes = []
    for w in ctx.windows:
        FIT = fit_rows(ctx.tab, cfg, w["origin"])
        EV = block_rows(ctx.tab, w["block"])
        prep = Prep(cfg, arm, KIND[family]).fit(ctx.store, FIT, rep)
        Xf = prep.transform(ctx.store, FIT, rep)
        Xe = prep.transform(ctx.store, EV, rep)
        cps = None if family == "lr" else [int(checkpoint)]
        t0 = time.perf_counter()
        out, info, model = fit_predict(ctx, family, hp, Xf, ctx.y[FIT], Xe, prep, seed, checkpoints=cps)
        p = out[None if family == "lr" else int(checkpoint)]
        _check(p, float(cfg["selection"]["collapse_std"]))
        jj = np.array([pos[int(r)] for r in EV])
        if np.any(np.isfinite(pred[jj])):
            raise AssertionError("assessment row predicted twice")
        pred[jj] = p
        origin[jj] = w["origin"]
        for r in rel_reps:
            Xr = prep.transform(ctx.store, EV, rep=r, swap_names=("cos_older", "cos_recent", "older_topic",
                                                                     "recent_topic"))
            rel[r][jj] = _predict(family, model, Xr)
        mh = model_hash(family, model)
        hashes.append({"window": w["window"], "origin": w["origin"], "fit_rows": int(len(FIT)),
                       "fit_rows_sha256": index_hash(FIT), "fit_latest_closing": int(ctx.tab["A"][FIT].max()),
                       "model_sha256": mh, "prep_sha256": prep.params_hash()})
        ctx.record(stage="assess", family=family, arm=arm, rep=rep, hp=hp, checkpoint=checkpoint, seed=seed,
                   window=w["window"], config_id=config_id(family, arm, hp, cfg, rep=rep, seed=seed),
                   fit_rows=int(len(FIT)), fit_rows_sha256=index_hash(FIT), seconds=round(time.perf_counter() - t0, 3),
                   model_sha256=mh, **{k: v for k, v in info.items() if k != "seconds"})
    if not np.all(np.isfinite(pred)):
        raise AssertionError("some assessment rows were not predicted")
    return {"pred": pred, "origin": origin, "rel": rel, "windows": hashes}


def _predict(family, model, X):
    if family == "mlp":
        return mlp_predict(model, X)
    return model.predict_proba(X)[:, 1]


def constant_baseline(ctx: Context):
    """K: fitting-sample prevalence of each window origin (protocol 4.2 baselines)."""
    A = assessment_rows(ctx.tab, ctx.cfg)
    pos = {int(r): j for j, r in enumerate(A)}
    pred = np.full(len(A), np.nan)
    for w in ctx.windows:
        FIT = fit_rows(ctx.tab, ctx.cfg, w["origin"])
        EV = block_rows(ctx.tab, w["block"])
        pred[[pos[int(r)] for r in EV]] = ctx.y[FIT].mean()
    return pred
