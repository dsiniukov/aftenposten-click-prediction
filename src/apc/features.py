"""Point-in-time feature builder (protocol 3.2, 4.2-4.5).

Every dynamic feature of a row is computed at its own view time `t` from (i) its own fields, (ii) positive rows with
`t_j < t - 300` (R5, real-time click count only) and (iii) retained rows whose batch closed before `t`
(`A_j < t`, closed-batch exposure and donor pools). The two frozen constants (R3) are parameters. The same code path
serves fitting, validation and assessment rows, synthetic and real data.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .data import Table

SWAPPABLE = ("cos_older", "cos_recent", "older_topic", "recent_topic")

# Field table of protocol 4.2: (transformation for LR/MLP, transformation for HGB).
KIND = {
    "slot": ("slot_onehot", "slot_num"),
    "log_age_pub": ("std", "raw"),
    "section": ("section_onehot", "section_cat"),
    "daypart": ("daypart_onehot", "daypart_cat"),
    "pop_clk": ("raw", "raw"),
    "pop_cb_imp": ("raw", "raw"),
    "pop_cb_ctr": ("raw", "raw"),
    "pop_cb_empty": ("raw", "raw"),
    "art_topic": ("std", "raw"),
    "has_older": ("raw", "raw"),
    "has_recent": ("raw", "raw"),
    "has_click": ("raw", "raw"),
    "log_hist_n": ("std", "raw"),
    "log_recency": ("std", "raw"),
    "log_mean_age": ("std", "raw"),
    "log_first_age": ("std", "raw"),
    "shape_older": ("std", "raw"),
    "shape_recent": ("std", "raw"),
    "cos_older": ("std", "raw"),
    "cos_recent": ("std", "raw"),
    "older_topic": ("std", "raw"),
    "recent_topic": ("std", "raw"),
    # exploratory S-HOT only (protocol 12.3; excluded from every registered arm, U7): numeric editorial settings
    "hotness": ("std", "raw"),
    "lifetime": ("std", "raw"),
}
SLOT_LEVELS = 8
POP_CLOSED_BATCH = "closed-batch"   # protocol 4.3 (registered)
POP_OPEN_WINDOW = "open-window"     # previous design, exploratory S-AVAIL only


# ---------------------------------------------------------------------------------------------------------------
# Frozen constants (R3)
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Frozen:
    p_bar: float
    tercile_cuts: tuple

    def as_dict(self):
        return {"p_bar": self.p_bar, "tercile_cuts": list(self.tercile_cuts)}


def hist_n(tab: Table, cfg: Config) -> np.ndarray:
    """Corrected history count (protocol 4.4)."""
    h3 = int(cfg["data"]["history_split_seconds"])
    t = tab["t"]
    hc = tab["last_click"] != 0
    clk_recent = hc & (t - tab["last_click"] <= h3)
    clk_older = hc & (t - tab["first_click"] >= h3)
    return tab["history_length"] - (clk_older | ~hc).astype(np.int64) - (clk_recent | ~hc).astype(np.int64)


def frozen_constants(tab: Table, cfg: Config) -> Frozen:
    from .splits import fit_mask, fold_specs
    fold = next(f for f in fold_specs(cfg) if f["fold"] == cfg["splits"]["frozen_constants_fold"])
    m = fit_mask(tab, cfg, fold["origin"])
    w, y = tab["omega"][m], tab["y"][m]
    p_bar = float(np.sum(w * y) / np.sum(w))
    hn = hist_n(tab, cfg)[m & (tab["last_click"] != 0)]
    c1, c2 = np.percentile(hn, [100.0 / 3.0, 200.0 / 3.0])  # linear interpolation (numpy default)
    return Frozen(p_bar=p_bar, tercile_cuts=(float(c1), float(c2)))


# ---------------------------------------------------------------------------------------------------------------
# Popularity (protocol 4.3)
# ---------------------------------------------------------------------------------------------------------------

def logit(p):
    p = np.asarray(p, dtype=np.float64)
    return np.log(p) - np.log1p(-p)


def popularity(tab: Table, cfg: Config, frozen: Frozen, window=None, mode=POP_CLOSED_BATCH) -> dict:
    """Fields 5-8 of protocol 4.3. mode=open-window (S-AVAIL only): exposure, click rate and empty flag come from the
    same open window as the click count, [t - 300 - W, t - 300), over all retained rows of the article, including
    negatives whose batch has not closed (the previous design; uses information not available at t)."""
    if mode not in (POP_CLOSED_BATCH, POP_OPEN_WINDOW):
        raise ValueError(mode)
    clk = cfg.clock
    fc = cfg["features"]
    delay = int(fc["popularity_label_delay_seconds"])
    W = int(window if window is not None else fc["popularity_window_seconds"])
    m = float(fc["prior_strength"])
    t, y, art, w, blk = tab["t"], tab["y"], tab["article"], tab["omega"], tab["block"]
    n = tab.n
    pop_clk = np.zeros(n, dtype=np.int64)
    open_imp = np.zeros(n) if mode == POP_OPEN_WINDOW else None
    open_y = np.zeros(n) if mode == POP_OPEN_WINDOW else None
    order = np.argsort(art, kind="stable")  # within an article, file (= time) order
    bounds = np.flatnonzero(np.diff(art[order])) + 1
    for idx in np.split(order, bounds):
        if not len(idx):
            continue
        ti = t[idx]
        pos = np.sort(ti[y[idx] == 1])
        pop_clk[idx] = np.searchsorted(pos, ti - delay, side="left") - np.searchsorted(pos, ti - delay - W, side="left")
        if open_imp is not None:
            hi = np.searchsorted(ti, ti - delay, side="left")
            lo = np.searchsorted(ti, ti - delay - W, side="left")
            cw = np.concatenate([[0.0], np.cumsum(w[idx])])
            cy = np.concatenate([[0.0], np.cumsum(y[idx])])
            open_imp[idx] = cw[hi] - cw[lo]
            open_y[idx] = cy[hi] - cy[lo]
    c = clk.last_closed_block(t)
    nb = clk.last_block + 1
    n_art = int(art.max()) + 1 if n else 0
    sw = np.zeros((n_art, nb))
    sy = np.zeros((n_art, nb))
    np.add.at(sw, (art, blk), w)
    np.add.at(sy, (art, blk), y)
    ok = c >= 0
    cc = np.clip(c, 0, nb - 1)
    imp = np.where(ok, sw[art, cc], 0.0)
    ysum = np.where(ok, sy[art, cc], 0.0)
    if open_imp is not None:
        imp, ysum = open_imp, open_y
    ctr = logit((ysum + m * frozen.p_bar) / (imp + m))
    return {"pop_clk_count": pop_clk, "pop_cb_imp_sum": imp, "pop_cb_y_sum": ysum, "pop_cb_ctr": ctr,
            "pop_cb_empty": (imp == 0).astype(np.int8), "closed_block": c}


# ---------------------------------------------------------------------------------------------------------------
# Profile shape and cosines (protocol 4.2 fields 14b, 15)
# ---------------------------------------------------------------------------------------------------------------

def profile_shape(vec: np.ndarray, present: np.ndarray, dim: int) -> np.ndarray:
    v = vec.astype(np.float64)
    out = np.full((len(v), 3), np.nan)
    s = v.sum(1)
    norm = np.sqrt((v * v).sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(s[:, None] > 0, v / s[:, None], 0.0)
        ent = -np.where(q > 0, q * np.log(np.where(q > 0, q, 1.0)), 0.0).sum(1) / np.log(dim)
    mx = v.max(1)
    p = present.astype(bool)
    out[p, 0], out[p, 1], out[p, 2] = norm[p], ent[p], mx[p]
    return out


def cosine(a: np.ndarray, b: np.ndarray, present: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    na = np.sqrt((a * a).sum(1))
    nb = np.sqrt((b * b).sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where((na > 0) & (nb > 0), (a * b).sum(1) / (na * nb), 0.0)
    return np.where(present.astype(bool), c, np.nan)


# ---------------------------------------------------------------------------------------------------------------
# Swap donors (protocol 4.5)
# ---------------------------------------------------------------------------------------------------------------

def _digest_u64(b: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def row_keys(tab: Table) -> np.ndarray:
    """k_i: 64-bit BLAKE2b of the row's own fields available at t_i (view time, article key, slot, click-time fields,
    history length, profile bytes); never the label, row_id or any other row."""
    ints = np.stack([tab[k].astype("<i8") for k in ("t", "created", "published", "slot", "last_click", "avg_click",
                                                     "first_click", "history_length")], axis=1)
    o = np.ascontiguousarray(tab["older_vec"].astype("<f4"))
    r = np.ascontiguousarray(tab["recent_vec"].astype("<f4"))
    return np.array([_digest_u64(ints[i].tobytes() + o[i].tobytes() + r[i].tobytes()) for i in range(tab.n)],
                    dtype=np.uint64)


def profile_digest(tab: Table) -> np.ndarray:
    o = np.ascontiguousarray(tab["older_vec"].astype("<f4"))
    r = np.ascontiguousarray(tab["recent_vec"].astype("<f4"))
    d = np.zeros((tab.n, 2), dtype=np.uint64)
    for i in range(tab.n):
        h = hashlib.blake2b(o[i].tobytes() + r[i].tobytes(), digest_size=16).digest()
        d[i, 0] = int.from_bytes(h[:8], "little")
        d[i, 1] = int.from_bytes(h[8:], "little")
    return d


def recency_bucket(tab: Table, cfg: Config) -> np.ndarray:
    edges = np.asarray(cfg["features"]["recency_bucket_edges"], dtype=np.int64)
    return np.searchsorted(edges, tab["t"] - tab["last_click"], side="right")


def tercile(hn: np.ndarray, frozen: Frozen) -> np.ndarray:
    c1, c2 = frozen.tercile_cuts
    return np.where(hn <= c1, 0, np.where(hn <= c2, 1, 2))


@dataclass
class DonorMaps:
    reps: tuple
    donor: np.ndarray          # (R, n): donor row index; i itself for identity rows and rows without profile
    real_donor: np.ndarray     # (n,) recipient has at least one eligible donor
    recipient: np.ndarray      # (n,) row has at least one profile
    window_pool: np.ndarray    # (n,) eligible donors in the last closed batch
    extended: np.ndarray       # (n,) last closed batch empty, extension to b0..c(i) used
    match_level: np.ndarray    # (n,) 0 tercile+recency, 1 tercile only, 2 whole pool, -1 no donor
    final_pool: np.ndarray     # (n,) size of the pool the draw used
    activity_matching: bool = True
    keys: np.ndarray = field(default=None, repr=False)

    def rep_index(self, r):
        return self.reps.index(r)


def donor_maps(tab: Table, cfg: Config, frozen: Frozen, reps=None, activity_matching=None,
               closed_block=None) -> DonorMaps:
    """closed_block: audit-only override of c(i) (design-time non-strict closing variant); None = protocol rule."""
    sw = cfg["swap"]
    reps = tuple(reps if reps is not None else range(1, int(sw["replicates"]) + 1))
    matching = bool(sw["activity_matching"] if activity_matching is None else activity_matching)
    seed = int(sw["seed"])
    clk = cfg.clock
    n = tab.n
    t, y, w, art, blk = tab["t"], tab["y"], tab["omega"], tab["article"], tab["block"]
    fc = tab["first_click"]
    pattern = tab["has_older"].astype(np.int64) * 2 + tab["has_recent"].astype(np.int64)
    c = clk.last_closed_block(t) if closed_block is None else np.asarray(closed_block, dtype=np.int64)
    terc = tercile(hist_n(tab, cfg), frozen)
    rb = recency_bucket(tab, cfg)
    keys = row_keys(tab)
    pdig = profile_digest(tab)

    donor = np.tile(np.arange(n, dtype=np.int64), (len(reps), 1))
    real = np.zeros(n, dtype=bool)
    window_pool = np.zeros(n, dtype=np.int64)
    extended = np.zeros(n, dtype=bool)
    level = np.full(n, -1, dtype=np.int8)
    final_pool = np.zeros(n, dtype=np.int64)
    recipient = pattern > 0

    order = np.argsort(art, kind="stable")
    bounds = np.flatnonzero(np.diff(art[order])) + 1
    for idx_a in np.split(order, bounds):
        if not len(idx_a):
            continue
        rec_a = idx_a[recipient[idx_a] & (c[idx_a] >= 0)]
        if not len(rec_a):
            continue
        b_a = blk[idx_a]
        for cval in np.unique(c[rec_a]):
            cand_w = idx_a[b_a == cval]
            cand_x = idx_a[b_a <= cval]
            for i in rec_a[c[rec_a] == cval]:
                pool = _eligible(cand_w, i, pattern, fc, pdig)
                window_pool[i] = len(pool)
                if not len(pool):
                    pool = _eligible(cand_x, i, pattern, fc, pdig)
                    extended[i] = len(pool) > 0
                if not len(pool):
                    continue
                real[i] = True
                lev = 2
                if matching:
                    mm = (terc[pool] == terc[i]) & (rb[pool] == rb[i])
                    if mm.any():
                        pool, lev = pool[mm], 0
                    else:
                        mm = terc[pool] == terc[i]
                        if mm.any():
                            pool, lev = pool[mm], 1
                level[i] = lev
                pool = pool[np.lexsort((y[pool], keys[pool], t[pool]))]
                final_pool[i] = len(pool)
                p = w[pool] / w[pool].sum()
                ki = int(keys[i])
                for ri, r in enumerate(reps):
                    rng = np.random.default_rng([seed, int(r), ki])
                    donor[ri, i] = pool[rng.choice(len(pool), p=p)]
    return DonorMaps(reps=reps, donor=donor, real_donor=real, recipient=recipient, window_pool=window_pool,
                     extended=extended, match_level=level, final_pool=final_pool, activity_matching=matching,
                     keys=keys)


def _eligible(cand, i, pattern, fc, pdig):
    m = (pattern[cand] == pattern[i]) & (fc[cand] != fc[i]) & \
        ((pdig[cand, 0] != pdig[i, 0]) | (pdig[cand, 1] != pdig[i, 1]))
    return cand[m]


# ---------------------------------------------------------------------------------------------------------------
# Feature store
# ---------------------------------------------------------------------------------------------------------------

class FeatureStore:
    """Raw per-row feature values (NaN = missing) for every row of a table; swap variants on demand."""

    def __init__(self, tab: Table, cfg: Config, frozen: Frozen, donors: DonorMaps | None = None, window=None,
                 pop_mode=POP_CLOSED_BATCH):
        self.tab, self.cfg, self.frozen, self.donors = tab, cfg, frozen, donors
        fc = cfg["features"]
        dim = int(fc["profile_vector_dim"])
        t = tab["t"]
        c = {}
        slot = tab["slot"]
        c["slot_num"] = np.where(slot >= 0, slot, np.nan).astype(np.float64)
        edges = np.asarray(fc["slot_bucket_edges"])
        c["slot_bucket"] = np.where(slot >= 0, np.searchsorted(edges, slot, side="right"), 0).astype(np.int64)
        age_h = (t - tab["published"]) / 3600.0
        c["log_age_pub"] = np.log1p(np.maximum(age_h, 0.0))
        c["section"] = tab["section"].astype(np.int64)
        c["daypart"] = ((t % 86400) // int(fc["daypart_seconds"])).astype(np.int64)
        self.pop = popularity(tab, cfg, frozen, window=window, mode=pop_mode)
        c["pop_clk"] = np.log1p(self.pop["pop_clk_count"].astype(np.float64))
        c["pop_cb_imp"] = np.log1p(self.pop["pop_cb_imp_sum"])
        c["pop_cb_ctr"] = self.pop["pop_cb_ctr"]
        c["pop_cb_empty"] = self.pop["pop_cb_empty"].astype(np.float64)
        c["art_topic"] = tab["art_vec"]
        ho, hr = tab["has_older"].astype(bool), tab["has_recent"].astype(bool)
        hc = tab["last_click"] != 0
        c["has_older"], c["has_recent"], c["has_click"] = ho.astype(float), hr.astype(float), hc.astype(float)
        hn = hist_n(tab, cfg)
        self.hist_n = hn
        c["log_hist_n"] = np.log1p(np.maximum(hn, 0).astype(np.float64))
        c["log_recency"] = np.where(hc, np.log1p(np.maximum(t - tab["last_click"], 0)), np.nan)
        c["log_mean_age"] = np.where(hc, np.log1p(np.maximum(tab["avg_click"], 0)), np.nan)
        c["log_first_age"] = np.where(hc, np.log1p(np.maximum(t - tab["first_click"], 0)), np.nan)
        c["shape_older"] = profile_shape(tab["older_vec"], ho, dim)
        c["shape_recent"] = profile_shape(tab["recent_vec"], hr, dim)
        c["hotness"] = tab["hotness"].astype(np.float64)     # S-HOT only (U7)
        c["lifetime"] = tab["lifetime"].astype(np.float64)   # S-HOT only (U7)
        self.cols = c
        self._swap_cache = {}

    def _profiles(self, rep):
        tab = self.tab
        if rep is None:
            idx = None
        else:
            if self.donors is None:
                raise ValueError("swap replicate requested but no donor maps were built")
            idx = self.donors.donor[self.donors.rep_index(rep)]
        ov = tab["older_vec"] if idx is None else tab["older_vec"][idx]
        rv = tab["recent_vec"] if idx is None else tab["recent_vec"][idx]
        # donors share the recipient's availability pattern, so missingness is the recipient's own
        ho, hr = tab["has_older"].astype(bool), tab["has_recent"].astype(bool)
        return ov, rv, ho, hr

    def swappable(self, name, rep=None):
        key = (name, rep)
        if key not in self._swap_cache:
            ov, rv, ho, hr = self._profiles(rep)
            a = self.tab["art_vec"]
            if name == "cos_older":
                v = cosine(a, ov, ho)
            elif name == "cos_recent":
                v = cosine(a, rv, hr)
            elif name == "older_topic":
                v = np.where(ho[:, None], ov, np.nan).astype(np.float32)
            elif name == "recent_topic":
                v = np.where(hr[:, None], rv, np.nan).astype(np.float32)
            else:
                raise KeyError(name)
            self._swap_cache[key] = v
        return self._swap_cache[key]

    def get(self, name, rep=None):
        if name in SWAPPABLE:
            return self.swappable(name, rep)
        if name == "slot":
            return self.cols["slot_num"]
        return self.cols[name]

    def row_inputs(self, i, names, rep=None) -> dict:
        """All raw inputs of row i (for invariance tests)."""
        return {nm: np.atleast_1d(self.get(nm, rep)[i]).astype(np.float64) for nm in names} | \
               {"slot_bucket": np.atleast_1d(float(self.cols["slot_bucket"][i]))}


def arm_features(cfg: Config, arm: str):
    """(feature names, swap replicate flag) for an arm; swap arms map to the columns of their base arm."""
    arms = cfg["arms"]
    if arm in arms.get("swap_arms", {}):
        base = arms["swap_arms"][arm]["base"]
        donor_groups = arms["swap_arms"][arm]["donor_groups"]
    else:
        base, donor_groups = arm, []
    names = [f for g in arms["arms"][base] for f in arms["groups"][g]]
    donor_names = {f for g in donor_groups for f in arms["groups"][g]}
    return names, donor_names


# ---------------------------------------------------------------------------------------------------------------
# Learned preprocessing, fitted on the fitting rows of one origin only (R2, L4)
# ---------------------------------------------------------------------------------------------------------------

class Prep:
    """Learned preprocessing for one (family kind, arm). kind 'linear' (LR and MLP) or 'tree' (HGB)."""

    def __init__(self, cfg: Config, arm: str, kind: str):
        assert kind in ("linear", "tree")
        self.cfg, self.arm, self.kind = cfg, arm, kind
        self.names, self.donor_names = arm_features(cfg, arm)
        self.params = {}
        self.columns = []

    def _rep(self, name, rep, swap_names=None):
        names = self.donor_names if swap_names is None else set(swap_names)
        return rep if name in names else None

    def fit(self, store: FeatureStore, idx, rep=None) -> "Prep":
        fc = self.cfg["features"]
        k = 0 if self.kind == "linear" else 1
        cols = []
        for nm in self.names:
            how = KIND[nm][k]
            if how == "std":
                x = np.asarray(store.get(nm, self._rep(nm, rep))[idx], dtype=np.float64)
                x2 = x.reshape(len(idx), -1)
                with np.errstate(invalid="ignore"):
                    cnt = np.sum(~np.isnan(x2), axis=0)
                    mean = np.where(cnt > 0, np.nansum(x2, axis=0) / np.maximum(cnt, 1), 0.0)
                    var = np.where(cnt > 0, np.nansum((x2 - mean) ** 2, axis=0) / np.maximum(cnt, 1), 1.0)
                std = np.sqrt(var)
                std = np.where(std > 0, std, 1.0)
                self.params[nm] = {"mean": mean, "std": std}
                cols += [f"{nm}_{j}" for j in range(x2.shape[1])] if x2.shape[1] > 1 else [nm]
            elif how in ("section_onehot", "section_cat"):
                sec = store.get("section")[idx]
                art = store.tab["article"][idx]
                keep = []
                for s in np.unique(sec):
                    m = sec == s
                    if len(np.unique(art[m])) >= int(fc["section_pool_min_articles"]) and \
                            m.sum() >= int(fc["section_pool_min_rows"]):
                        keep.append(int(s))
                self.params[nm] = {"keep": keep}
                cols += [f"section_{s}" for s in keep] + ["section_other"] if how == "section_onehot" else ["section"]
            elif how in ("daypart_onehot", "daypart_cat"):
                levels = [int(v) for v in np.unique(store.get("daypart")[idx])]
                self.params[nm] = {"levels": levels}
                cols += [f"daypart_{v}" for v in levels] if how == "daypart_onehot" else ["daypart"]
            elif how == "slot_onehot":
                cols += [f"slot_level_{j}" for j in range(SLOT_LEVELS)]
            elif how in ("raw", "slot_num"):
                x = np.asarray(store.get(nm, self._rep(nm, rep))[:1])
                width = 1 if x.ndim == 1 else x.shape[1]
                cols += [nm] if width == 1 else [f"{nm}_{j}" for j in range(width)]
            else:  # pragma: no cover
                raise ValueError(how)
        self.columns = cols
        return self

    def transform(self, store: FeatureStore, idx, rep=None, dtype=np.float64, swap_names=None):
        """swap_names overrides which inputs come from the donor profile (evaluation-only reliance diagnostic:
        preprocessing fitted on true profiles, rows scored with swapped ones)."""
        k = 0 if self.kind == "linear" else 1
        parts = []
        for nm in self.names:
            how = KIND[nm][k]
            if how == "std":
                x = np.asarray(store.get(nm, self._rep(nm, rep, swap_names))[idx], dtype=np.float64).reshape(len(idx), -1)
                p = self.params[nm]
                z = (x - p["mean"]) / p["std"]
                z[np.isnan(z)] = 0.0
                parts.append(z)
            elif how == "section_onehot":
                sec = store.get("section")[idx]
                keep = self.params[nm]["keep"]
                oh = np.zeros((len(idx), len(keep) + 1))
                pos = {s: j for j, s in enumerate(keep)}
                col = np.array([pos.get(int(s), len(keep)) for s in sec], dtype=np.int64)
                oh[np.arange(len(idx)), col] = 1.0
                parts.append(oh)
            elif how == "section_cat":
                sec = store.get("section")[idx]
                keep = self.params[nm]["keep"]
                pos = {s: j for j, s in enumerate(keep)}
                parts.append(np.array([pos.get(int(s), len(keep)) for s in sec], dtype=np.float64)[:, None])
            elif how == "daypart_onehot":
                dp = store.get("daypart")[idx]
                levels = self.params[nm]["levels"]
                parts.append(np.stack([(dp == v).astype(np.float64) for v in levels], axis=1)
                             if levels else np.zeros((len(idx), 0)))
            elif how == "daypart_cat":
                dp = store.get("daypart")[idx]
                levels = self.params[nm]["levels"]
                pos = {v: j for j, v in enumerate(levels)}
                parts.append(np.array([pos.get(int(v), np.nan) for v in dp], dtype=np.float64)[:, None])
            elif how == "slot_onehot":
                b = store.cols["slot_bucket"][idx]
                oh = np.zeros((len(idx), SLOT_LEVELS))
                oh[np.arange(len(idx)), b] = 1.0
                parts.append(oh)
            elif how in ("raw", "slot_num"):
                x = np.asarray(store.get(nm, self._rep(nm, rep, swap_names))[idx], dtype=np.float64).reshape(len(idx), -1)
                if self.kind == "linear" and np.isnan(x).any():
                    raise ValueError(f"linear input {nm} has missing values")
                parts.append(x)
        X = np.concatenate(parts, axis=1) if parts else np.zeros((len(idx), 0))
        return X.astype(dtype, copy=False)

    def categorical_mask(self):
        return np.array([c in ("section", "daypart") for c in self.columns], dtype=bool)

    def params_hash(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.arm}|{self.kind}|{self.columns}".encode())
        for nm in sorted(self.params):
            for key in sorted(self.params[nm]):
                v = self.params[nm][key]
                h.update(f"{nm}.{key}=".encode())
                h.update(np.asarray(v, dtype=np.float64).tobytes() if not isinstance(v, list) else repr(v).encode())
        return h.hexdigest()
