"""Data audit (protocol test 12): reproduces the measured [M] facts of sections 2.2, 4.3, 4.5, 5 and 8.3 from the raw
extract, side by side with the expected values, plus the U13 check of section 2.4. Aggregates only."""
from __future__ import annotations

import numpy as np

from .config import Config, utc_to_unix
from .data import Dataset, Table, derive
from .inputs import read_articles
from .features import FeatureStore, donor_maps, frozen_constants, hist_n
from .splits import LABEL_HORIZON, fit_mask, fold_specs, seen_in_fit, window_specs

# Expected values: protocol-v1 [M] facts, measured before deduplication unless the key says otherwise.
EXPECTED = {
    "rows": 187314, "positives": 78208, "positive_rate": 0.4175,
    "first_row_within_first_minute": True, "last_row_at_end": True, "sorted_by_time": True, "batches": 15,
    "distinct_seconds": 72143, "rows_sharing_a_second": 164535, "max_rows_per_second": 15,
    "boundary_second_rows": 56,
    "dup_groups_key_without_vectors": 84, "dup_rows_key_without_vectors": 169, "dup_groups_on_boundary": 14,
    "dup_groups_positive": 83, "dup_offboundary_groups_all_positive": True, "dup_offboundary_blocks": 12,
    "full_row_duplicates_removed": 85,
    "article_keys": 383, "article_keys_split_by_other_fields": 0,
    "age_min_h": 0.0, "age_median_h": 7.2, "age_p99_h": 87,
    "updated_after_view": 0, "published_after_updated": 14422,
    "sections": 15, "sections_with_le5_articles": 6,
    "slot_min": 0, "slot_max": 121, "slot_missing": 11118, "click_rate_slot_missing": 0.353,
    "click_rate_slot_present": 0.422,
    "both_profiles": 170436, "both_profiles_rate": 0.428, "older_only": 4786, "older_only_rate": 0.275,
    "recent_only": 9362, "recent_only_rate": 0.353, "clicks_no_profile": 793, "clicks_no_profile_rate": 0.246,
    "no_history_click": 1937, "no_history_click_rate": 0.232, "history_length_2_when_no_history": True,
    "avg_click_min": 1, "avg_click_max": 863905, "min_seconds_since_last_click": 1,
    "hotness_values": [10, 20, 30, 40, 50, 60, 70, 80], "lifetime_values": [20, 40, 60],
    "prevalence_first_hour": 0.4139, "prevalence_second_hour": 0.4209,
    "rows_02_00_to_02_05": 66, "rows_at_02_05_00": 0, "rows_at_block_start_plus_300": 24,
    "warmup_rows_b0": 2040,
    "fit_rows_fold1": 52913, "fit_rows_fold2": 70284, "fit_rows_fold3": 87678,
    "fit_rows_window1": 109527, "fit_rows_window2": 127470, "fit_rows_window3": 144299,
    "fit_rows_window4": 162138, "fit_rows_window5": 172914, "fit_rows_window6": 175250,
    "prev_fit_rows_fold1": 69741, "prev_fit_rows_fold2": 86830, "prev_fit_rows_fold3": 108749,
    "prev_fit_rows_window1": 127015, "prev_fit_rows_window2": 143515, "prev_fit_rows_window3": 161439,
    "prev_fit_rows_window4": 172782, "prev_fit_rows_window5": 175261, "prev_fit_rows_window6": 176945,
    "hist_n_zero_iff_no_click": True, "hist_n_ge1_with_profile": True,
    "assessment_rows": 57738, "assessment_positives": 24009, "assessment_articles": 261,
    "unseen_rows_window1": 7845, "unseen_rows_window2": 7771, "unseen_rows_window3": 5373,
    "unseen_rows_window4": 280, "unseen_rows_window5": 249, "unseen_rows_window6": 2014,
    "unseen_rows": 23532, "unseen_positives": 11520, "unseen_articles": 68, "unseen_article_window_pairs": 87,
    "prev_unseen_rows": 10424,
    "pop_clk_zero": 2234, "pop_cb_empty": 11369, "pop_cb_empty_unseen": 11187,
    "seen_nonempty": 34024, "seen_empty": 182, "unseen_nonempty": 12345, "unseen_empty": 11187,
    "dev_rows_02_05_to_18_00": 127470, "dev_rows_cb_empty": 27434, "two_closed_batches_empty": 11289,
    "prev_open_window_empty": 1104,
    "assessment_profile_rows": 56919, "assessment_no_profile_rows": 819,
    "identity_assessment": 11109, "real_donor_assessment": 45810,
    "identity_window1": 5271, "profile_window1": 16570, "identity_window2": 2857, "profile_window2": 17572,
    "identity_window3": 1366, "profile_window3": 10637, "identity_window4": 13, "profile_window4": 2294,
    "identity_window5": 246, "profile_window5": 1699, "identity_window6": 1356, "profile_window6": 8147,
    "identity_from_02_05": 38302, "profile_rows_from_02_05": 182508, "identity_rate_from_02_05": 0.210,
    "median_window_pool": 148,
    "first_click_distinct_assessment": 26717, "assessment_rows_with_history": 57122,
    "sfresh_unseen_rows": 11187,
    "old_test_rows_in_assessment": 37463, "old_val_rows_in_assessment": 18732, "old_train_rows_in_assessment": 1543,
}
TOL = {"positive_rate": 5e-5, "age_median_h": 0.05, "age_p99_h": 0.5, "identity_rate_from_02_05": 5e-4}
RATE_KEYS = {k for k in EXPECTED if k.endswith("_rate") or k.startswith(("click_rate", "prevalence"))}


def _match(key, exp, obs):
    if isinstance(exp, bool) or isinstance(exp, list):
        return exp == obs
    if isinstance(exp, float):
        tol = TOL.get(key, 5e-4 if key in RATE_KEYS else 1e-9)
        return abs(float(obs) - exp) <= tol
    return int(obs) == exp


def _rate(y, m):
    return round(float(y[m].mean()), 4) if m.any() else float("nan")


def describe(tab: Table, cfg: Config, prefix_closing_strict=True) -> dict:
    """Every audited quantity, computed with production code on one table (raw or deduplicated)."""
    clk = cfg.clock
    t, y, blk = tab["t"], tab["y"].astype(np.int64), tab["block"]
    o = {}
    o["rows"], o["positives"] = int(tab.n), int(y.sum())
    o["positive_rate"] = round(float(y.mean()), 4)
    o["first_row_within_first_minute"] = bool(t.min() - clk.t0 < 60)
    o["last_row_at_end"] = bool(t.max() == clk.end)
    o["sorted_by_time"] = bool(np.all(np.diff(t) >= 0))
    o["batches"] = int(len(np.unique(blk)))
    _, cnt = np.unique(t, return_counts=True)
    o["distinct_seconds"], o["rows_sharing_a_second"], o["max_rows_per_second"] = \
        int(len(cnt)), int(cnt[cnt > 1].sum()), int(cnt.max())
    on_edge = ((t - clk.t0) % clk.block == 0) & (t > clk.t0)
    o["boundary_second_rows"] = int(on_edge.sum())
    o["boundary_second_rows_interior"] = int((on_edge & (t < clk.end)).sum())
    o["boundary_second_rows_at_end"] = int((t == clk.end).sum())
    # duplicates on the key without vectors (time, article, slot, click times, history length, label)
    key = np.stack([t, tab["created"], tab["published"], tab["slot"], tab["last_click"], tab["avg_click"],
                    tab["first_click"], tab["history_length"], y], axis=1)
    _, inv, kc = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    dup_groups = np.flatnonzero(kc > 1)
    first_of = {}
    for i, g in enumerate(inv):
        if kc[g] > 1 and g not in first_of:
            first_of[g] = i
    rep = np.array([first_of[g] for g in dup_groups], dtype=np.int64) if len(dup_groups) else np.zeros(0, int)
    o["dup_groups_key_without_vectors"] = int(len(dup_groups))
    o["dup_rows_key_without_vectors"] = int(kc[dup_groups].sum())
    o["dup_groups_on_boundary"] = int(on_edge[rep].sum())
    o["dup_groups_positive"] = int(y[rep].sum())
    off = rep[~on_edge[rep]]
    o["dup_offboundary_groups_all_positive"] = bool(np.all(y[off] == 1))
    o["dup_offboundary_blocks"] = int(len(np.unique(blk[off])))
    # articles
    akey = tab["created"].astype(np.int64) * (1 << 32) + tab["published"]
    o["article_keys"] = int(len(np.unique(akey)))
    full = np.concatenate([akey[:, None], tab["tags"], tab["updated"][:, None], tab["section"][:, None],
                           tab["art_vec"].view(np.int32).astype(np.int64)], axis=1)
    o["article_keys_split_by_other_fields"] = int(len(np.unique(full, axis=0)) - o["article_keys"])
    age_h = (t - tab["published"]) / 3600
    o["age_min_h"] = round(float(age_h.min()), 1)
    o["age_median_h"] = round(float(np.median(age_h)), 1)
    o["age_p99_h"] = round(float(np.percentile(age_h, 99)), 0)
    o["updated_after_view"] = int((tab["updated"] > t).sum())
    o["published_after_updated"] = int((tab["published"] > tab["updated"]).sum())
    secs = tab["section"]
    o["sections"] = int(len(np.unique(secs)))
    arts_per_sec = {int(s): len(np.unique(akey[secs == s])) for s in np.unique(secs)}
    small = [s for s, k in arts_per_sec.items() if k <= 5]
    o["sections_with_le5_articles"] = len(small)
    o["rows_of_smallest_sections"] = sorted(int((secs == s).sum()) for s in small)[:2]
    slot = tab["slot"]
    present = slot >= 0
    o["slot_min"], o["slot_max"] = int(slot[present].min()), int(slot.max())
    o["slot_missing"] = int((~present).sum())
    o["click_rate_slot_missing"] = round(_rate(y, ~present), 3)
    o["click_rate_slot_present"] = round(_rate(y, present), 3)
    ho, hr = tab["has_older"].astype(bool), tab["has_recent"].astype(bool)
    hc = tab["last_click"] != 0
    groups = {"both_profiles": ho & hr, "older_only": ho & ~hr, "recent_only": ~ho & hr,
              "clicks_no_profile": hc & ~ho & ~hr, "no_history_click": ~hc}
    for k, m in groups.items():
        o[k], o[f"{k}_rate"] = int(m.sum()), round(_rate(y, m), 3)
    o["history_length_2_when_no_history"] = bool(np.all(tab["history_length"][~hc] == 2))
    o["avg_click_min"], o["avg_click_max"] = int(tab["avg_click"][hc].min()), int(tab["avg_click"][hc].max())
    o["min_seconds_since_last_click"] = int((t - tab["last_click"])[hc].min())
    o["hotness_values"] = sorted(int(v) for v in np.unique(tab["hotness"]))
    o["lifetime_values"] = sorted(int(v) for v in np.unique(tab["lifetime"]))
    first_hour = (t - clk.start(blk)) < 3600
    o["prevalence_first_hour"] = _rate(y, first_hour & (t < clk.end))
    o["prevalence_second_hour"] = _rate(y, ~first_hour & (t < clk.end))
    o["prevalence_by_batch_hour"] = {int(b): [_rate(y, (blk == b) & first_hour), _rate(y, (blk == b) & ~first_hour)]
                                     for b in np.unique(blk)}
    o["rows_02_00_to_02_05"] = int(((t >= clk.start(1)) & (t < clk.dev0)).sum())
    o["rows_at_02_05_00"] = int((t == clk.dev0).sum())
    o["rows_at_block_start_plus_300"] = int((((t - clk.t0) % clk.block) == clk.gap).sum())
    o["warmup_rows_b0"] = int((blk == 0).sum())
    o["block_table"] = [{"block": int(b), "rows": int((blk == b).sum()), "positives": int(y[blk == b].sum()),
                         "articles": int(len(np.unique(akey[blk == b])))} for b in range(clk.last_block + 1)]
    for f in fold_specs(cfg):
        o[f"fit_rows_fold{f['fold']}"] = int(fit_mask(tab, cfg, f["origin"]).sum())
        o[f"prev_fit_rows_fold{f['fold']}"] = int(fit_mask(tab, cfg, f["origin"], LABEL_HORIZON).sum())
    for w in window_specs(cfg):
        o[f"fit_rows_window{w['window']}"] = int(fit_mask(tab, cfg, w["origin"]).sum())
        o[f"prev_fit_rows_window{w['window']}"] = int(fit_mask(tab, cfg, w["origin"], LABEL_HORIZON).sum())
    hn = hist_n(tab, cfg)
    prof = ho | hr
    o["hist_n_min"] = int(hn.min())
    o["hist_n_zero_iff_no_click"] = bool(np.all(hn[~hc] == 0) and np.all(hn[hc] >= 1) if hc.any() else True)
    o["hist_n_ge1_with_profile"] = bool(np.all(hn[prof] >= 1))
    # assessment coverage
    frozen = frozen_constants(tab, cfg)
    o["frozen_p_bar"], o["frozen_tercile_cuts"] = frozen.p_bar, list(frozen.tercile_cuts)
    A = np.isin(blk, [w["block"] for w in window_specs(cfg)])
    o["assessment_rows"], o["assessment_positives"] = int(A.sum()), int(y[A].sum())
    o["assessment_articles"] = int(len(np.unique(akey[A])))
    seen = seen_in_fit(tab, cfg)
    un = A & ~seen
    for w in window_specs(cfg):
        o[f"unseen_rows_window{w['window']}"] = int((un & (blk == w["block"])).sum())
    o["unseen_rows"], o["unseen_positives"] = int(un.sum()), int(y[un].sum())
    o["unseen_articles"] = int(len(np.unique(akey[un])))
    o["unseen_article_window_pairs"] = int(sum(len(np.unique(akey[un & (blk == w["block"])]))
                                               for w in window_specs(cfg)))
    prev_seen = np.zeros(tab.n, bool)
    for w in window_specs(cfg):
        ev = blk == w["block"]
        prev_seen[ev] = np.isin(tab["article"][ev], np.unique(tab["article"][fit_mask(tab, cfg, w["origin"],
                                                                                        LABEL_HORIZON)]))
    o["prev_unseen_rows"] = int((A & ~prev_seen).sum())
    store = FeatureStore(tab, cfg, frozen)
    pop = store.pop
    empty = pop["pop_cb_empty"].astype(bool)
    o["pop_clk_zero"] = int((A & (pop["pop_clk_count"] == 0)).sum())
    o["pop_cb_empty"] = int((A & empty).sum())
    o["pop_cb_empty_unseen"] = int((un & empty).sum())
    o["seen_nonempty"], o["seen_empty"] = int((A & seen & ~empty).sum()), int((A & seen & empty).sum())
    o["unseen_nonempty"], o["unseen_empty"] = int((un & ~empty).sum()), int((un & empty).sum())
    dev = (t > clk.dev0) & (blk <= 8)
    o["dev_rows_02_05_to_18_00"] = int(dev.sum())
    o["dev_rows_cb_empty"] = int((dev & empty).sum())
    o.update(_popularity_variants(tab, cfg, frozen, A))
    dm = donor_maps(tab, cfg, frozen)
    rec, real = dm.recipient, dm.real_donor
    o["assessment_profile_rows"], o["assessment_no_profile_rows"] = int((A & rec).sum()), int((A & ~rec).sum())
    o["identity_assessment"], o["real_donor_assessment"] = int((A & rec & ~real).sum()), int((A & rec & real).sum())
    for w in window_specs(cfg):
        m = rec & (blk == w["block"])
        o[f"identity_window{w['window']}"], o[f"profile_window{w['window']}"] = int((m & ~real).sum()), int(m.sum())
    m = rec & (t > clk.dev0)
    o["identity_from_02_05"], o["profile_rows_from_02_05"] = int((m & ~real).sum()), int(m.sum())
    o["identity_rate_from_02_05"] = round(o["identity_from_02_05"] / max(o["profile_rows_from_02_05"], 1), 3)
    # protocol 4.5 "the median pool in the last closed batch holds 148 eligible rows": median over assessment
    # profile rows, identity rows counted with pool 0 (the reading that reproduces the [M] value); other readings
    # are kept as diagnostics
    o["median_window_pool"] = float(np.median(dm.window_pool[A & rec]))
    o["median_window_pool_nonzero_assessment"] = float(np.median(dm.window_pool[A & rec & (dm.window_pool > 0)]))
    o["median_window_pool_from_02_05"] = float(np.median(dm.window_pool[m]))
    # design-time non-strict closing variant (a batch closing in the same second as t counted as closed)
    c_ns = (t - clk.t0 - clk.gap) // clk.block - 1
    o["dev_rows_cb_empty_nonstrict_closing"] = int((dev & _closed_exposure_empty(tab, cfg, c_ns)).sum())
    dm_ns = donor_maps(tab, cfg, frozen, reps=(1,), closed_block=c_ns)
    o["identity_from_02_05_nonstrict_closing"] = int((m & ~dm_ns.real_donor).sum())
    o["rows_from_02_05_at_block_start_plus_300"] = int(((t > clk.dev0) & (((t - clk.t0) % clk.block) == clk.gap)).sum())
    o["donor_extension_used_assessment"] = int((A & dm.extended).sum())
    o["donor_match_levels_assessment"] = {str(k): int((A & rec & real & (dm.match_level == k)).sum())
                                          for k in (0, 1, 2)}
    o["donor_positive_and_negative_donors"] = _donor_label_mix(tab, dm)
    o["first_click_distinct_assessment"] = int(len(np.unique(tab["first_click"][A & hc])))
    o["assessment_rows_with_history"] = int((A & hc).sum())
    o["sfresh_unseen_rows"] = _sfresh_unseen(tab, cfg, A)
    o.update(_old_split(tab, A))
    o.update(_negative_trend(tab, cfg, store))
    return o


def _popularity_variants(tab, cfg, frozen, A):
    """Two-batch window, previous open-window denominator, and the non-strict closing variant used by the
    design-time checks (a batch closing in the same second as t counted as closed)."""
    clk = cfg.clock
    t, art, blk, w = tab["t"], tab["article"], tab["block"], tab["omega"]
    c = clk.last_closed_block(t)
    nb = clk.last_block + 1
    sw = np.zeros((int(art.max()) + 1, nb))
    np.add.at(sw, (art, blk), w)
    one = np.where(c >= 0, sw[art, np.clip(c, 0, nb - 1)], 0)
    two = one + np.where(c >= 1, sw[art, np.clip(c - 1, 0, nb - 1)], 0)
    c_ns = (t - clk.t0 - clk.gap) // clk.block - 1
    ns = np.where(c_ns >= 0, sw[art, np.clip(c_ns, 0, nb - 1)], 0)
    old = np.zeros(tab.n)
    order = np.argsort(art, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(art[order])) + 1):
        ti = t[idx]
        cw = np.concatenate([[0], np.cumsum(w[idx])])
        hi = np.searchsorted(ti, ti - clk.gap, side="left")
        lo = np.searchsorted(ti, ti - clk.gap - int(cfg["features"]["popularity_window_seconds"]), side="left")
        old[idx] = cw[hi] - cw[lo]
    return {"two_closed_batches_empty": int((A & (two == 0)).sum()),
            "prev_open_window_empty": int((A & (old == 0)).sum()),
            "pop_cb_empty_nonstrict_closing": int((A & (ns == 0)).sum()),
            "assessment_rows_at_block_start_plus_300": int((A & (((t - clk.t0) % clk.block) == clk.gap)).sum())}


def _closed_exposure_empty(tab, cfg, c):
    clk = cfg.clock
    art, blk, w = tab["article"], tab["block"], tab["omega"]
    nb = clk.last_block + 1
    sw = np.zeros((int(art.max()) + 1, nb))
    np.add.at(sw, (art, blk), w)
    return np.where(c >= 0, sw[art, np.clip(c, 0, nb - 1)], 0) == 0


# Mismatches that a named, documented variant reproduces exactly. The protocol rule is unchanged; the variant only
# explains how the design-time [M] value was produced.
EXPLAINED_BY = {
    "dev_rows_cb_empty": ("dev_rows_cb_empty_nonstrict_closing",
                          "design-time count treated a batch closing in the same second as t as closed (A_j <= t); "
                          "the protocol rule A_j < t differs only for rows at exactly start(b)+300"),
    "identity_from_02_05": ("identity_from_02_05_nonstrict_closing",
                            "same non-strict closing in the design-time donor-pool count"),
}


def _donor_label_mix(tab, dm):
    used = np.unique(dm.donor[:, dm.real_donor])
    return {"positive_donors": int((tab["y"][used] == 1).sum()), "negative_donors": int((tab["y"][used] == 0).sum())}


def _sfresh_unseen(tab, cfg, A):
    """Unseen rows if each block after its first 300 s is scored by the model fitted when the previous batch closed
    (sensitivity S-FRESH, protocol 12.3)."""
    clk = cfg.clock
    t, blk, art = tab["t"], tab["block"], tab["article"]
    un = np.zeros(tab.n, bool)
    for w in window_specs(cfg):
        b = w["block"]
        late = (blk == b) & (t > clk.start(b) + clk.gap)
        early = (blk == b) & (t <= clk.start(b) + clk.gap)
        fit_late = np.unique(art[(t > clk.dev0) & (blk <= b - 1)])
        fit_early = np.unique(art[(t > clk.dev0) & (blk <= b - 2)])
        un[late] = ~np.isin(art[late], fit_late)
        un[early] = ~np.isin(art[early], fit_early)
    return int((A & un).sum())


def _old_split(tab, A):
    """Row-index split (70/10/20) of an earlier analysis and its overlap with the assessment blocks (protocol 5)."""
    n = tab.n
    cut1, cut2 = int(n * 0.7), int(n * 0.8)
    idx = np.arange(n)
    return {"old_test_rows_in_assessment": int((A & (idx >= cut2)).sum()),
            "old_val_rows_in_assessment": int((A & (idx >= cut1) & (idx < cut2)).sum()),
            "old_train_rows_in_assessment": int((A & (idx < cut1)).sum())}


def _negative_trend(tab, cfg, store):
    """U2 check: feature means of retained negatives in the first vs second hour of their batch (pooled; descriptive,
    not adjusted for time of day)."""
    clk = cfg.clock
    t, blk = tab["t"], tab["block"]
    neg = (tab["y"] == 0) & (t < clk.end)
    first = (t - clk.start(blk)) < 3600
    out = {}
    for nm in ("slot_num", "log_age_pub", "has_older", "has_recent", "log_hist_n"):
        x = store.cols[nm]
        a, b = x[neg & first], x[neg & ~first]
        out[nm] = [round(float(np.nanmean(a)), 4), round(float(np.nanmean(b)), 4)]
    return {"u2_negative_means_first_vs_second_hour": out}


def u13_check(cfg: Config, data_dir) -> dict:
    """Protocol U13: among the article records of the later snapshot ("cache B") published in the 30 days before the
    reference time, the share with `updated` after that time (input: articles.npz and sections.json)."""
    recs, sections = read_articles(data_dir)
    ref = utc_to_unix(cfg["data"]["u13_reference_utc"])
    lo = ref - int(cfg["data"]["u13_lookback_days"]) * 86400
    pub = recs["published"].astype(np.int64)
    upd = recs["updated"].astype(np.int64)
    m = (pub >= lo) & (pub < ref)
    later = m & (upd > ref)
    lag_days = (upd[later] - ref) / 86400
    ten = (pub >= ref - 10 * 86400) & (pub < ref)
    return {"cache_articles": int(len(recs["published"])), "published_in_window": int(m.sum()),
            "updated_after_reference": int(later.sum()),
            "share_updated_after_reference": round(float(later.sum() / max(m.sum(), 1)), 4),
            "lag_days_quartiles": [round(float(q), 1) for q in np.percentile(lag_days, [25, 50, 75])]
            if later.any() else [],
            "supplementary_last_10_days": {"published": int(ten.sum()),
                                           "updated_after_reference": int((ten & (upd > ref)).sum())},
            "published_after_updated_in_window": int((m & (pub > upd)).sum()),
            "section_names_loaded": len(sections)}


def run_audit(ds: Dataset, cfg: Config, data_dir, expected=True) -> dict:
    raw = derive(Table(dict(ds.raw.cols)), cfg)
    obs_raw = describe(raw, cfg)
    obs_raw["full_row_duplicates_removed"] = int(len(ds.removed))
    removed_on_edge = ((ds.raw["t"][ds.removed] - cfg.clock.t0) % cfg.clock.block == 0)
    obs_raw["full_row_duplicates_removed_on_boundary"] = int(removed_on_edge.sum())
    obs_dedup = describe(ds.table, cfg)
    rows = []
    if expected:
        for k, exp in EXPECTED.items():
            ob = obs_raw.get(k)
            row = {"check": k, "expected": exp, "observed_raw": ob, "observed_dedup": obs_dedup.get(k),
                   "match": _match(k, exp, ob) if ob is not None else False, "explained": None, "note": ""}
            if not row["match"] and k in EXPLAINED_BY:
                vk, why = EXPLAINED_BY[k]
                vo = obs_raw.get(vk)
                ok = vo is not None and _match(k, exp, vo)
                row["explained"] = bool(ok)
                row["note"] = f"{vk} = {vo} ({'reproduces' if ok else 'does not reproduce'} [M]): {why}"
            rows.append(row)
    u13 = u13_check(cfg, data_dir)
    unexplained = [r["check"] for r in rows if not r["match"] and not r["explained"]]
    return {"observed_raw": obs_raw, "observed_dedup": obs_dedup, "comparison": rows, "u13": u13,
            "all_match": all(r["match"] for r in rows) if rows else None,
            "mismatches": [r["check"] for r in rows if not r["match"]],
            "explained_mismatches": [r["check"] for r in rows if not r["match"] and r["explained"]],
            "unexplained_mismatches": unexplained,
            "passed": (not unexplained) if rows else None}


def comparison_markdown(audit: dict) -> str:
    lines = ["| Check | Expected [M] | Observed (raw) | Observed (deduplicated) | Match | Note |",
             "|---|---:|---:|---:|---|---|"]
    for r in audit["comparison"]:
        status = "yes" if r["match"] else ("explained" if r.get("explained") else "**no**")
        lines.append(f"| {r['check']} | {r['expected']} | {r['observed_raw']} | {r['observed_dedup']} | "
                     f"{status} | {r.get('note', '')} |")
    return "\n".join(lines) + "\n"


def split_timeline(tab: Table, cfg: Config) -> list:
    """Block-level split timeline (artifact contract figure 1 source); counts per 2-hour block only."""
    clk = cfg.clock
    seen = seen_in_fit(tab, cfg)
    akey = tab["article"]
    out = []
    folds, wins = fold_specs(cfg), window_specs(cfg)
    for b in range(clk.last_block + 1):
        m = tab["block"] == b
        roles = {}
        for f in folds:
            roles[f"fold{f['fold']}"] = ("validate" if b == f["block"] else "gap" if b == f["gap"]
                                         else "fit" if f["fit_blocks"][0] <= b <= f["fit_blocks"][1] else "")
        for w in wins:
            roles[f"window{w['window']}"] = ("score" if b == w["block"] else "gap" if b == w["gap"]
                                             else "fit" if w["fit_blocks"][0] <= b <= w["fit_blocks"][1] else "")
        out.append({"block": b, "start_unix": clk.start(b), "end_unix": clk.start(b + 1),
                    "closes_unix": clk.closing_of_block(b), "rows": int(m.sum()), "positives": int(tab["y"][m].sum()),
                    "negatives": int((tab["y"][m] == 0).sum()), "articles": int(len(np.unique(akey[m]))),
                    "unseen_rows": int((m & ~seen).sum()) if b >= wins[0]["block"] else None, **roles})
    return out
