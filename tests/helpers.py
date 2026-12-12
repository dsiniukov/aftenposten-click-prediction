"""Builders for hand-made and synthetic test tables."""
from __future__ import annotations

import copy

import numpy as np

from apc.config import Config, with_overrides
from apc.data import COLUMNS, Table, deduplicate, derive, empty_columns


def small_config(cfg: Config) -> Config:
    """Same protocol constants, reduced model grids and synthetic volume, for fast tests."""
    models = copy.deepcopy(cfg["models"])
    models["lr"]["C_grid"] = [0.1, 1.0]
    models["hgb"].update({"learning_rate": [0.1], "max_leaf_nodes": [7], "min_samples_leaf": [20],
                          "checkpoints": {"0.1": [10, 20]}})
    models["mlp"].update({"hidden": [[8]], "learning_rate": [0.001], "dropout": [0.0], "epochs": 2,
                          "checkpoints": [1, 2], "seeds": [101], "threads": 1})
    syn = dict(cfg["synthetic"], views=40000, readers=1500)
    sw = dict(cfg["swap"], replicates=2)
    return with_overrides(cfg, models=models, synthetic=syn, swap=sw)


def rows_to_table(rows: list, cfg: Config, uid=True) -> Table:
    """rows: dicts with any subset of the raw columns; missing fields get neutral defaults."""
    n = len(rows)
    cols = empty_columns(n)
    rng = np.random.default_rng(12345)
    for i, r in enumerate(rows):
        t = int(r["t"])
        d = {"y": 0, "slot": 3, "last_click": 0, "avg_click": 0, "first_click": 0,
             "created": cfg.clock.t0 - 90000, "published": cfg.clock.t0 - 86400,
             "updated": cfg.clock.t0 - 86000, "lifetime": 40, "hotness": 40, "section": 1, "history_length": 2}
        d.update({k: v for k, v in r.items() if k not in ("art_vec", "older_vec", "recent_vec", "tags")})
        for k, v in d.items():
            if k in cols:
                cols[k][i] = v
        cols["tags"][i] = r.get("tags", [-1] * 7)
        cols["art_vec"][i] = r.get("art_vec", rng.dirichlet(np.full(100, 0.3)) * 0.7)
        for k in ("older_vec", "recent_vec"):
            if k in r:
                cols[k][i] = r[k]
            else:
                v = np.zeros(100, np.float32)
                v[0] = -1
                cols[k][i] = v
        cols["t"][i] = t
    order = np.argsort(cols["t"], kind="stable")
    cols = {k: v[order] for k, v in cols.items()}
    if uid:
        cols["uid"] = np.asarray([rows[i].get("uid", i) for i in order], dtype=np.int64)
    return derive(Table(cols), cfg)


def profile(rng, scale=0.7):
    return (rng.dirichlet(np.full(100, 0.3)) * scale).astype(np.float32)


def with_uid(tab: Table) -> Table:
    cols = dict(tab.cols)
    cols["uid"] = np.arange(tab.n, dtype=np.int64)
    return Table(cols)


def rebuild(tab: Table, cfg: Config) -> Table:
    """Re-sort by time (stable) and re-derive bookkeeping after insertions or deletions."""
    keep = COLUMNS + (["uid"] if "uid" in tab.cols else [])
    order = np.argsort(tab["t"], kind="stable")
    return derive(Table({k: tab.cols[k][order] for k in keep}), cfg)


def synthetic_table(cfg: Config, seed=11, retention=None):
    from apc.synthetic import collect_stream, generate_stream
    stream = generate_stream(cfg, seed=seed)
    raw, side = collect_stream(stream, cfg, retention=retention, seed=seed + 1)
    tab, kept, _ = deduplicate(raw)
    cols = dict(tab.cols)
    cols["uid"] = np.arange(tab.n, dtype=np.int64)
    return derive(Table(cols), cfg), {k: v[kept] for k, v in side.items()}, stream


# ---------------------------------------------------------------------------------------------------------------
# Raw event-stream editing (tests 13 and 14)
# ---------------------------------------------------------------------------------------------------------------

def add_article(stream, published: int, section: int = 0, seed: int = 0, updated=None):
    """Append one cached article; returns (stream, article index)."""
    import dataclasses
    rng = np.random.default_rng(seed)
    k = stream.body.shape[1]
    theme = rng.dirichlet(np.full(k, 0.1))
    vals = {
        "in_cache": True, "created": published - 600, "published": published,
        "updated": published + 300 if updated is None else updated, "lifetime": 40, "hotness": 40,
        "section": section, "body": (0.9 * theme).astype(np.float32), "title": (0.5 * theme).astype(np.float32),
        "tags": np.full(7, -1, dtype=np.int64),
    }
    d = {f.name: getattr(stream, f.name) for f in dataclasses.fields(stream)}
    for name, v in vals.items():
        arr = d[name]
        d[name] = np.concatenate([arr, np.asarray(v, dtype=arr.dtype).reshape((1,) + arr.shape[1:])])
    return type(stream)(**d), len(d["in_cache"]) - 1


def history_articles(stream, before: int, n: int, skip=()):
    """Cached articles published before `before`, first n (deterministic)."""
    ok = np.flatnonzero(stream.in_cache & (stream.published < before))
    ok = [int(a) for a in ok if int(a) not in set(skip)]
    return ok[:n]


def new_reader(stream, offset=0):
    return int(max(stream.v_reader.max(), stream.c_reader.max() if len(stream.c_reader) else 0)) + 1 + offset


def new_view_id(stream, offset=0):
    return int(stream.v_id.max()) + 1 + offset



# ---------------------------------------------------------------------------------------------------------------
# Every input of a row (tests 1, 8, 13, 14)
# ---------------------------------------------------------------------------------------------------------------

from apc.features import SWAPPABLE, FeatureStore, donor_maps  # noqa: E402


def build(tab, cfg, frozen):
    d = donor_maps(tab, cfg, frozen)
    return FeatureStore(tab, cfg, frozen, d)


def row_inputs(store, idx):
    """Every raw input of rows idx: feature columns, popularity parts, hist_n, donor identity (by uid), donor
    weight, donor-based cosines and profile columns per replicate, donor-pool bookkeeping."""
    tab, d = store.tab, store.donors
    out = {f"col:{k}": v[idx] for k, v in store.cols.items()}
    out |= {f"pop:{k}": v[idx] for k, v in store.pop.items()}
    out["hist_n"] = store.hist_n[idx]
    for nm in SWAPPABLE:
        out[f"{nm}:own"] = store.swappable(nm)[idx]
    for a in ("real_donor", "window_pool", "extended", "match_level", "final_pool"):
        out[f"donor:{a}"] = getattr(d, a)[idx]
    for r in d.reps:
        di = d.donor[d.rep_index(r)][idx]
        out[f"donor_uid:{r}"] = tab["uid"][di]
        real = d.real_donor[idx]
        out[f"donor_w:{r}"] = np.where(real, tab["omega"][di], np.nan)   # identity rows have no donor weight
        out[f"donor_y:{r}"] = np.where(real, tab["y"][di], -1)
        for nm in SWAPPABLE:
            out[f"{nm}:{r}"] = store.swappable(nm, r)[idx]
    return out


def assert_same_inputs(s1, s2, uids, label=""):
    i1 = locate(s1.tab, uids)
    i2 = locate(s2.tab, uids)
    a, b = row_inputs(s1, i1), row_inputs(s2, i2)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=f"{label}: input {k} changed")


def locate(tab, uids):
    pos = {int(u): i for i, u in enumerate(tab["uid"])}
    return np.array([pos[int(u)] for u in uids], dtype=np.int64)


def differing_uids(s1, s2, uids, keys):
    i1, i2 = locate(s1.tab, uids), locate(s2.tab, uids)
    a, b = row_inputs(s1, i1), row_inputs(s2, i2)
    bad = np.zeros(len(uids), dtype=bool)
    for k in keys:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        eq = x == y
        if np.issubdtype(x.dtype, np.floating):
            eq |= np.isnan(x) & np.isnan(y)
        bad |= ~eq.reshape(len(uids), -1).all(1)
    return np.asarray(uids)[bad]


