"""Exploratory sensitivity analyses (protocol 12.3) and the zero-fit aggregates behind the figures (protocol 14,
step 13).

Every refit is L2 logistic regression at the arm's selected C_lr (selection.json) and scores the registered assessment
rows once per (analysis, arm, replicate). All analyses keep the registered evaluation frame: the same rows, window
strata, slices (seen/unseen from the registered fitting sets, profile, real donor), article clusters, B and seed (9.1).
Every bootstrap replicate therefore resamples the same articles as the registered evaluation, and the registered
contrasts recomputed here equal those of the evaluation run exactly.

The assessment run stored predictions and model hashes, not fitted models. S-STATIC (the window-1 models) and S-FRESH
(the window models 2-6) therefore refit those registered models deterministically and check each against the hash
recorded at assessment. These reproductions add no new model (deviation D2); the new fits are the 154 of 12.1."""
from __future__ import annotations

import copy
import time
from datetime import datetime, timezone

import numpy as np

from .bootstrap import CONTRASTS, interpret, paired_cluster_bootstrap
from .config import Config, with_overrides
from .features import POP_OPEN_WINDOW, FeatureStore, Prep, donor_maps, logit
from .manifest import config_id
from .metrics import prior_correct, sauc
from .models import FitFailure, fit_lr, lr_hash
from .selection import Context, _check, _plain
from .splits import (CLOSED_BATCH, LABEL_HORIZON, assessment_rows, block_rows, fit_rows, index_hash, seen_in_fit,
                     window_specs)

SENS_ARMS = ("C", "Dm", "Dc", "D")
LR_ARMS_ALL = ("S", "A", "B", "C", "Dm", "Dc", "D")
SWAP_ARMS = ("Dc_sh", "Dsh")
W_VARIANTS = {"S-W30": 1800, "S-W120": 7200}
REFIT_ANALYSES = ("S-FRESH", "S-AVAIL", "S-POP", "S-W30", "S-W120", "S-HOT", "S-MATCH")
ANALYSES = ("S-STATIC",) + REFIT_ANALYSES
CORE = {"cos": CONTRASTS["cos"], "pers": CONTRASTS["pers"]}
LR_CONTRASTS = ("cos", "pers", "cos_swap", "swap", "meta", "prof", "ctx", "pop", "content", "cap")
SLICES = ("all", "seen", "unseen", "real_donor")
SAMPLE_SCALE_THRESHOLD = 0.99   # owner request: extreme probabilities are on the sampled-data scale
F5_LOGIT = 5.0                  # deviations F5: rows with sample-scale logit above +5


def planned_new_fits(cfg: Config) -> dict:
    """Protocol 12.1/12.3 counts: 154 on the frozen configuration."""
    n_win = len(window_specs(cfg))
    reps = int(cfg["swap"]["replicates"])
    out = {an: len(SENS_ARMS) * n_win for an in ("S-AVAIL", "S-POP", "S-W30", "S-W120", "S-HOT")}
    out["S-FRESH"] = len(SENS_ARMS)      # only block b14 needs a new model
    out["S-MATCH"] = reps * n_win
    out["S-STATIC"] = 0
    return out


def variant_config(cfg: Config, analysis: str) -> Config:
    """Configuration of one analysis. The feature-list version carries the analysis name, so every variant fit gets
    its own config_id (artifact contract 4); the registered configuration is never modified."""
    arms = copy.deepcopy(dict(cfg["arms"]))
    feats = copy.deepcopy(dict(cfg["features"]))
    swap = copy.deepcopy(dict(cfg["swap"]))
    arms["feature_list_version"] = f"{arms['feature_list_version']}+{analysis}"
    if analysis == "S-POP":          # popularity = real-time click count only (fields 6-8 dropped)
        arms["groups"]["popularity"] = ["pop_clk"]
    elif analysis == "S-HOT":        # add hotness and lifetime (U7) to C, Dm, Dc, D
        arms["groups"]["editorial"] = ["hotness", "lifetime"]
        for a in SENS_ARMS:
            arms["arms"][a] = list(arms["arms"][a]) + ["editorial"]
    elif analysis in W_VARIANTS:     # real-time window W
        feats["popularity_window_seconds"] = W_VARIANTS[analysis]
    elif analysis == "S-MATCH":      # donor activity matching off: whole eligible pool
        swap["activity_matching"] = False
    elif analysis not in ("S-AVAIL", "S-FRESH", "S-STATIC"):
        raise ValueError(analysis)
    return with_overrides(cfg, arms=arms, features=feats, swap=swap)


class Refitter:
    """One LR fit at an origin, scored on given rows; records, optional fit cache, hash check for reproductions."""

    def __init__(self, ctx: Context, cache=None):
        self.ctx, self.cache = ctx, cache
        self.records = []

    def fit_score(self, analysis, cfg_v, store, arm, hp, origin, rows, rep=None, rule=CLOSED_BATCH, kind="new",
                  expect_hash=None, tag=""):
        ctx = self.ctx
        tab = ctx.tab
        FIT = fit_rows(tab, cfg_v, origin, rule)
        cid = config_id("lr", arm, hp, cfg_v, rep=rep)
        key = f"{analysis}__{cid}"
        fsha, esha = index_hash(FIT), index_hash(rows)
        if self.cache is not None:
            hit = self.cache.get(key, tag, fsha, esha)
            if hit is not None:
                out, rec, src = hit
                rec = {**rec, "reused_from": src}
                self.records.append(rec)
                ctx.record(**rec)
                return out[None]
        rec = {"stage": "sensitivity", "analysis": analysis, "kind": kind, "family": "lr", "arm": arm, "rep": rep,
               "hp": hp, "origin": int(origin), "tag": tag, "config_id": cid, "fit_rule": rule,
               "fit_rows": int(len(FIT)), "fit_rows_sha256": fsha,
               "fit_latest_closing": int(tab["A"][FIT].max()) if len(FIT) else None,
               "scored_rows": int(len(rows)), "scored_rows_sha256": esha}
        t0 = time.perf_counter()
        try:
            prep = Prep(cfg_v, arm, "linear").fit(store, FIT, rep)
            Xf = prep.transform(store, FIT, rep)
            m, info = fit_lr(Xf, ctx.y[FIT], hp["C"], cfg_v)
            del Xf
            p = m.predict_proba(prep.transform(store, rows, rep))[:, 1]
            _check(p, float(cfg_v["selection"]["collapse_std"]))
        except FitFailure as e:
            rec.update(failure=str(e), seconds=round(time.perf_counter() - t0, 3))
            self.records.append(rec)
            ctx.record(**rec)
            ctx.log(f"FAILED {analysis} {arm} r={rep} {tag}: {e}")
            return None
        mh = lr_hash(m)
        rec.update(seconds=round(time.perf_counter() - t0, 3), fit_seconds=round(info["seconds"], 3),
                   n_iter=info["n_iter"], max_iter=info["max_iter"], retried=info["retried"],
                   convergence_warning=info["convergence_warning"], model_sha256=mh, prep_sha256=prep.params_hash(),
                   n_columns=len(prep.columns))
        if expect_hash is not None:
            rec.update(reproduces=expect_hash, hash_match=bool(mh == expect_hash))
        self.records.append(rec)
        ctx.record(**rec)
        if self.cache is not None:
            self.cache.put(key, tag, fsha, esha, {None: p}, _plain(rec))
        return p


def run_sensitivity(ctx: Context, sel: dict, reg_preds: dict, reg_hashes: dict, analyses=ANALYSES,
                    cache=None) -> dict:
    """All refits of 12.3 plus the S-STATIC/S-FRESH reproductions. Returns {name: vector over assessment rows}
    (replicates as `<arm>_r<k>`), the fit records and per-analysis notes."""
    cfg, tab = ctx.cfg, ctx.tab
    clk = cfg.clock
    t = tab["t"]
    A = assessment_rows(tab, cfg)
    pos = np.full(tab.n, -1, dtype=np.int64)
    pos[A] = np.arange(len(A))
    windows = ctx.windows
    rf = Refitter(ctx, cache)
    out, notes = {}, {}

    def hp(a):
        return sel[f"lr_{a}"]["hp"]

    def reps(a):
        return range(1, int(sel[f"lr_{a}"]["replicates"]) + 1)

    def per_window(an, cfg_v, store, arm, rep=None, rule=CLOSED_BATCH):
        p = np.full(len(A), np.nan)
        for w in windows:
            EV = block_rows(tab, w["block"])
            q = rf.fit_score(an, cfg_v, store, arm, hp(arm), w["origin"], EV, rep=rep, rule=rule,
                             tag=f"w{w['window']}")
            if q is not None:
                p[pos[EV]] = q
        return p

    for an in analyses:
        t0 = time.perf_counter()
        ctx.log(f"{an}: start")
        if an == "S-STATIC":
            w1 = windows[0]
            keys = [(a, None) for a in LR_ARMS_ALL] + [(a, r) for a in SWAP_ARMS for r in reps(a)]
            for a, r in keys:
                name = f"lr_{a}" if r is None else f"lr_{a}_r{r}"
                q = rf.fit_score(an, cfg, ctx.store, a, hp(a), w1["origin"], A, rep=r, kind="reproduction",
                                 expect_hash=reg_hashes[name][0]["model_sha256"], tag=f"w{w1['window']}")
                out[f"{an}/{name}"] = np.full(len(A), np.nan) if q is None else q
            m1 = tab["block"][A] == w1["block"]
            notes[an] = {"window1_max_abs_diff_vs_registered": float(max(
                np.max(np.abs(out[f"{an}/{k}"][m1] - reg_preds[k][m1])) for k in
                [f"lr_{a}" for a in LR_ARMS_ALL]))}
        elif an == "S-FRESH":
            cfg_v = variant_config(cfg, an)
            switched = 0
            for a in SENS_ARMS:
                p = np.array(reg_preds[f"lr_{a}"], dtype=np.float64, copy=True)
                for k, w in enumerate(windows):
                    b = w["block"]
                    EV = block_rows(tab, b)
                    late = EV[t[EV] > clk.start(b) + clk.gap]   # batch b-1 has closed: model on blocks 1..b-1
                    origin = clk.start(b + 1)
                    if k + 1 < len(windows):
                        nxt = windows[k + 1]
                        assert nxt["origin"] == origin
                        q = rf.fit_score(an, cfg, ctx.store, a, hp(a), origin, late, kind="reproduction",
                                         expect_hash=reg_hashes[f"lr_{a}"][k + 1]["model_sha256"],
                                         tag=f"w{nxt['window']}-on-b{b}")
                    else:
                        q = rf.fit_score(an, cfg_v, ctx.store, a, hp(a), origin, late, tag=f"b{b + 1}-on-b{b}")
                    p[pos[late]] = np.nan if q is None else q
                    if a == SENS_ARMS[0]:
                        switched += len(late)
                out[f"{an}/lr_{a}"] = p
            notes[an] = {"rows_scored_by_fresher_model": int(switched), "rows_kept_registered": int(len(A) - switched)}
        elif an == "S-MATCH":
            cfg_v = variant_config(cfg, an)
            donors = donor_maps(tab, cfg_v, ctx.frozen)
            store = FeatureStore(tab, cfg_v, ctx.frozen, donors)
            for r in reps("Dc_sh"):
                out[f"{an}/lr_Dc_sh_r{r}"] = per_window(an, cfg_v, store, "Dc_sh", rep=r)
            a_rows = A
            notes[an] = {"real_donor_unchanged": bool(np.array_equal(donors.real_donor, ctx.donors.real_donor)),
                         "match_level_registered": _levels(ctx.donors.match_level[a_rows]),
                         "match_level_variant": _levels(donors.match_level[a_rows]),
                         "donor_changed_share": float(np.mean([np.mean(donors.donor[i][a_rows] !=
                                                                       ctx.donors.donor[i][a_rows])
                                                               for i in range(len(donors.reps))]))}
            del store, donors
        else:   # S-AVAIL, S-POP, S-W30, S-W120, S-HOT
            cfg_v = variant_config(cfg, an)
            rule = CLOSED_BATCH
            if an == "S-AVAIL":
                store, rule = FeatureStore(tab, cfg_v, ctx.frozen, None, pop_mode=POP_OPEN_WINDOW), LABEL_HORIZON
            elif an in W_VARIANTS:
                store = FeatureStore(tab, cfg_v, ctx.frozen, None)
            else:
                store = ctx.store
            for a in SENS_ARMS:
                out[f"{an}/lr_{a}"] = per_window(an, cfg_v, store, a, rule=rule)
            if an == "S-AVAIL":
                notes[an] = {"pop_open_window_empty_assessment_rows": int(store.pop["pop_cb_empty"][A].sum()),
                             "fit_rows_per_window": [int(len(fit_rows(tab, cfg, w["origin"], LABEL_HORIZON)))
                                                     for w in windows]}
            elif an in W_VARIANTS:
                notes[an] = {"pop_clk_zero_assessment_rows": int((store.pop["pop_clk_count"][A] == 0).sum())}
            del store
        notes.setdefault(an, {})["seconds"] = round(time.perf_counter() - t0, 1)
        ctx.log(f"{an}: done in {notes[an]['seconds']:.0f}s")
    return {"preds": out, "records": rf.records, "notes": notes}


def _levels(level):
    u, c = np.unique(level, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(u, c)}


# ---------------------------------------------------------------------------------------------------------------
# Evaluation of the sensitivity predictions (paired article bootstrap, registered frame)
# ---------------------------------------------------------------------------------------------------------------

def _frame(ctx: Context):
    cfg, tab = ctx.cfg, ctx.tab
    A = assessment_rows(tab, cfg)
    seen = seen_in_fit(tab, cfg)[A]
    prof = ctx.donors.recipient[A]
    real = ctx.donors.real_donor[A]
    slices = {"all": np.ones(len(A), bool), "seen": seen, "unseen": ~seen, "real_donor": prof & real}
    return A, ctx.y[A], tab["block"][A], tab["article"][A], tab["omega"][A], slices


def _group(preds: dict, prefix: str) -> dict:
    """{arm: vector or list of replicate vectors} from stored keys `<prefix>lr_<arm>[_r<k>]`."""
    arms = {}
    for k in sorted(preds):
        if not k.startswith(prefix + "lr_"):
            continue
        name = k[len(prefix) + 3:]
        base, _, r = name.rpartition("_r")
        if base in SWAP_ARMS and r.isdigit():
            arms.setdefault(base, []).append((int(r), preds[k]))
        else:
            arms[name] = preds[k]
    return {a: [p for _, p in sorted(v, key=lambda x: x[0])] if isinstance(v, list) else v for a, v in arms.items()}


def _finite(p):
    return all(np.all(np.isfinite(q)) for q in (p if isinstance(p, list) else [p]))


def evaluate_sensitivity(ctx: Context, reg_preds: dict, sens_preds: dict, B: int, seed: int) -> dict:
    cfg = ctx.cfg
    A, y, blk, art, omega, slices = _frame(ctx)
    reg = _group(reg_preds, "")
    arms = {a: reg[a] for a in LR_ARMS_ALL + SWAP_ARMS}
    contrasts = {c: CONTRASTS[c] for c in LR_CONTRASTS}   # registered values, recomputed (must equal evaluation)
    analyses = sorted({k.split("/", 1)[0] for k in sens_preds})
    failed = {}
    for an in analyses:
        g = _group(sens_preds, an + "/")
        bad = sorted(a for a, p in g.items() if not _finite(p))
        if bad:
            failed[an] = bad
        for a, p in g.items():
            if a not in bad:
                arms[f"{an}/{a}"] = p
        names = LR_CONTRASTS if an == "S-STATIC" else ("cos_swap",) if an == "S-MATCH" else ("cos", "pers")
        for c in names:
            a, b = CONTRASTS[c]
            if an == "S-MATCH":
                a_name, b_name = a, f"{an}/{b}"          # registered Dc against Dc_sh with matching off
            else:
                a_name, b_name = f"{an}/{a}", f"{an}/{b}"
            if a_name in arms and b_name in arms:
                contrasts[f"{an}/{c}"] = (a_name, b_name)
    t0 = time.perf_counter()
    bs = paired_cluster_bootstrap(arms, y, blk, art, slices, B, seed, contrasts)
    ctx.log(f"sensitivity bootstrap B={B}: {time.perf_counter() - t0:.1f}s ({len(arms)} arms, "
            f"{len(contrasts)} contrasts)")
    dm = float(cfg["interpretation"]["delta_min"])
    readings = {}
    for key, v in bs.items():
        if key.startswith("auc:") or "/" not in key:
            continue
        an_c, s = key.split("|")
        an, c = an_c.split("/", 1)
        ref = bs.get(f"{c}|{s}")
        cat = interpret(v["ci_low"], v["ci_high"], dm)
        readings[key] = {"category": cat, "registered_category": interpret(ref["ci_low"], ref["ci_high"], dm)
                         if ref else None, "shift": v["estimate"] - ref["estimate"] if ref else None,
                         "reading": compare_categories(interpret(ref["ci_low"], ref["ci_high"], dm), cat)
                         if ref else None}
    # per-window point estimates (no intervals) where the analysis changes models over time
    per_window = {}
    for w in window_specs(cfg):
        m = blk == w["block"]
        for an in ("registered", "S-STATIC", "S-FRESH"):
            pre = "" if an == "registered" else an + "/"
            names = {a: (arms.get(pre + a) if an != "registered" else arms.get(a)) for a in ("C", "Dm", "Dc", "D")}
            if any(v is None for v in names.values()):
                continue
            v = {a: float(sauc(y[m], _first(p)[m], blk[m])) for a, p in names.items()}
            per_window[f"{an}|w{w['window']}"] = {"cos": v["Dc"] - v["Dm"], "pers": v["D"] - v["C"]}
    return {"bootstrap": bs, "readings": readings, "per_window": per_window, "failed_arms": failed,
            "counts": {s: _counts(y, art, m) for s, m in slices.items()}}


CATEGORY_ORDER = ["gain above the research threshold",
                  "gain; whether it reaches the research threshold is unresolved",
                  "gain below the research threshold",
                  "no gain at the research threshold",
                  "inconclusive at this sample size",
                  "small loss below the research threshold; no benefit",
                  "worsens discrimination (negative result)"]


def compare_categories(registered: str, variant: str) -> str:
    """Reporting convention for sensitivity results (implementation notes): same section-10 category -> 'same
    category'; a gain category (lower bound > 0) further from the threshold -> 'weaker gain' or 'stronger gain';
    otherwise 'no longer a demonstrated gain' (or 'gain where the registered result had none')."""
    if registered == variant:
        return "same category"
    gains = CATEGORY_ORDER[:3]
    if registered in gains and variant in gains:
        return "weaker gain" if gains.index(variant) > gains.index(registered) else "stronger gain"
    if registered in gains:
        return "no longer a demonstrated gain"
    if variant in gains:
        return "gain where the registered result had none"
    return "different non-gain category"


def _first(p):
    return p[0] if isinstance(p, list) else p


def _counts(y, art, m):
    return {"rows": int(m.sum()), "positives": int(y[m].sum()), "negatives": int((y[m] == 0).sum()),
            "articles": int(len(np.unique(art[m])))}


# ---------------------------------------------------------------------------------------------------------------
# Zero-fit aggregates for the figures
# ---------------------------------------------------------------------------------------------------------------

def dev_fold_deltas(ctx: Context, dev: dict, B: int, seed: int) -> dict:
    """Δ_cos and Δ_pers per development fold from the selected configurations' development predictions (9.2;
    mildly optimistic for the selected configurations)."""
    tab = ctx.tab
    rows = np.asarray(dev["rows"])
    y, blk, art = ctx.y[rows], tab["block"][rows], tab["article"][rows]
    arms = {a: np.asarray(dev[f"lr_{a}"]) for a in ("C", "Dm", "Dc", "D")}
    slices = {f"V{f['fold']}": blk == f["block"] for f in ctx.folds}
    slices["dev_all"] = np.ones(len(rows), bool)
    bs = paired_cluster_bootstrap(arms, y, blk, art, slices, B, seed, CORE)
    return {"bootstrap": bs, "counts": {s: _counts(y, art, m) for s, m in slices.items()},
            "folds": [{"fold": f["fold"], "validation_block": f["block"], "origin": f["origin"]} for f in ctx.folds]}


def reliability_bins(p_s, omega, retention: float, bins: int = 10):
    """Bin index per row at weighted quantiles of the population-scale prediction (the binning of
    metrics.population_metrics)."""
    pt = prior_correct(p_s, retention)
    order = np.argsort(pt, kind="mergesort")
    cw = np.cumsum(omega[order]) / omega.sum()
    b_sorted = np.minimum((cw * bins).astype(int), bins - 1)
    bin_of = np.empty(len(pt), dtype=np.int64)
    bin_of[order] = b_sorted
    return pt, bin_of, order, b_sorted


def calibration_bins_ci(y, p_s, omega, art, retention: float, B: int, seed: int, bins: int = 10) -> list:
    """Reliability bins with 95 % article-cluster bootstrap intervals of the observed weighted click rate; the bins
    stay fixed across replicates; the resamples are those of every other bootstrap here (same seed)."""
    omega = np.asarray(omega, dtype=np.float64)
    pt, bin_of, order, b_sorted = reliability_bins(p_s, omega, retention, bins)
    clusters, rc = np.unique(art, return_inverse=True)
    nc = len(clusters)
    rng = np.random.default_rng(seed)
    reps = np.full((B, bins), np.nan)
    yw = y.astype(np.float64)
    for b in range(B):
        mult = np.bincount(rng.integers(0, nc, nc), minlength=nc)[rc].astype(np.float64)
        ww = omega * mult
        num = np.bincount(bin_of, ww * yw, minlength=bins)
        den = np.bincount(bin_of, ww, minlength=bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps[b] = num / den
    out = []
    for k in range(bins):
        m = order[b_sorted == k]     # rows of the bin in sorted order (the summation order of population_metrics)
        if not len(m):
            continue
        v = reps[:, k]
        v = v[np.isfinite(v)]
        out.append({"bin": k, "p_low": float(pt[m].min()), "p_high": float(pt[m].max()),
                    "mean_pred": float(np.sum(omega[m] * pt[m]) / omega[m].sum()),
                    "obs_rate": float(np.sum(omega[m] * y[m]) / omega[m].sum()),
                    "ci_low": float(np.percentile(v, 2.5)), "ci_high": float(np.percentile(v, 97.5)),
                    "weight_sum": float(omega[m].sum()), "n_rows": int(len(m)), "n_pos": int(y[m].sum()),
                    "n_neg": int((y[m] == 0).sum()), "n_articles": int(len(np.unique(art[m])))})
    return out


def prediction_extremes(y, preds: dict, art, retention: float, scope: str, threshold=SAMPLE_SCALE_THRESHOLD) -> list:
    """Share of rows whose sample-scale prediction exceeds `threshold`, with the counts the disclosure rule needs.
    The population-scale equivalent of the threshold is sigma(logit(threshold) - ln(1/retention))."""
    eq = float(prior_correct(np.array([threshold]), retention)[0])
    out = []
    for arm, p in preds.items():
        p = np.asarray(_first(p))
        m = p > threshold
        out.append({"arm": arm, "scope": scope, "threshold_sample_scale": threshold,
                    "threshold_population_scale": eq, "n_rows": int(len(p)), "n_above": int(m.sum()),
                    "share_above": float(m.mean()), "n_pos_above": int(y[m].sum()),
                    "n_neg_above": int((y[m] == 0).sum()), "n_articles_above": int(len(np.unique(art[m])))})
    return out


def f5_exclusion(ctx: Context, reg_preds: dict) -> dict:
    """Post-hoc, zero-refit diagnostic of deviation F5 (owner decision (c)): recompute point estimates without the
    articles that hold every assessment row with a sample-scale logit above +5 under an LR arm with topic inputs.
    Point estimates only; article identities and their row counts are not reported (P1 cell rule, < 3 articles)."""
    A, y, blk, art, omega, slices = _frame(ctx)
    ext = np.zeros(len(A), bool)
    for a in SENS_ARMS:
        ext |= logit(np.clip(reg_preds[f"lr_{a}"], 1e-15, 1 - 1e-15)) > F5_LOGIT
    arts = np.unique(art[ext])
    keep = ~np.isin(art, arts)
    seen = slices["seen"]
    out = {"n_articles_excluded": int(len(arts)), "all_excluded_articles_unseen": bool(not np.any(ext & seen)),
           "label": "post-hoc diagnostic, point estimates only (no interval)", "estimates": {}}
    for s, m in (("all", np.ones(len(A), bool)), ("unseen", ~seen)):
        for tag, mm in (("registered", m), ("excluded", m & keep)):
            v = {a: float(sauc(y[mm], reg_preds[f"lr_{a}"][mm], blk[mm])) for a in ("B", "C", "Dm", "Dc", "D")}
            out["estimates"][f"{tag}|{s}"] = {"cos": v["Dc"] - v["Dm"], "pers": v["D"] - v["C"],
                                              "content": v["C"] - v["B"]}
    return out


def _utc(x: int) -> str:
    return datetime.fromtimestamp(int(x), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def split_timeline(ctx: Context) -> dict:
    """Block-level counts and roles for Figure 1 (P1: nothing finer than a 2-hour block; boundaries are design
    values)."""
    cfg, tab = ctx.cfg, ctx.tab
    clk = cfg.clock
    blk, y, art = tab["block"], ctx.y, tab["article"]
    A = assessment_rows(tab, cfg)
    seen = seen_in_fit(tab, cfg)
    blocks = []
    for b in range(clk.last_block + 1):
        m = blk == b
        row = {"block": f"b{b}", "start_utc": _utc(clk.start(b)), "end_utc": _utc(clk.start(b + 1)),
               "closes_utc": _utc(clk.closing_of_block(b)), "closed_end": bool(b == clk.last_block),
               "rows": int(m.sum()), "positives": int(y[m].sum()), "negatives": int((y[m] == 0).sum()),
               "articles": int(len(np.unique(art[m])))}
        for f in ctx.folds:
            row[f"fold{f['fold']}"] = ("fit" if b in f["fit_blocks"] else "gap" if b == f["gap"] else
                                       "validate" if b == f["block"] else "")
        for w in ctx.windows:
            row[f"window{w['window']}"] = ("fit" if b in w["fit_blocks"] else "gap" if b == w["gap"] else
                                           "score" if b == w["block"] else "")
        mA = np.zeros(tab.n, bool)
        mA[A] = True
        row["unseen_rows"] = int((m & mA & ~seen).sum()) if (m & mA).any() else None
        blocks.append(row)
    origins = []
    for kind, specs in (("fold", ctx.folds), ("window", ctx.windows)):
        for s in specs:
            FIT = fit_rows(tab, cfg, s["origin"])
            EV = block_rows(tab, s["block"])
            origins.append({"role": kind, "id": s.get("fold", s.get("window")), "origin_utc": _utc(s["origin"]),
                            "fit_first_block": f"b{min(s['fit_blocks'])}", "fit_last_block": f"b{max(s['fit_blocks'])}",
                            "gap_block": f"b{s['gap']}", "scored_block": f"b{s['block']}", "fit_rows": int(len(FIT)),
                            "fit_rows_label_horizon": int(len(fit_rows(tab, cfg, s["origin"], LABEL_HORIZON))),
                            "scored_rows": int(len(EV)), "scored_positives": int(ctx.y[EV].sum()),
                            "scored_articles": int(len(np.unique(art[EV]))),
                            "unseen_rows": int((~seen[EV]).sum()) if kind == "window" else None})
    return {"blocks": blocks, "origins": origins, "dev0_utc": _utc(clk.dev0)}
