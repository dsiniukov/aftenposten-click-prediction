"""Synthetic event streams and extracts with a planted reader-article similarity effect.

The stream lives on the same calendar as the real extract (15 two-hour batches from 2018-11-01T00:00:00Z), is passed
through the reference collector (apc.collector) and written in the public input layout apc-input/1 (apc.inputs), so
the loader, feature, split, model and evaluation code run unchanged on it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import inputs
from .collector import Stream, collect
from .config import Config
from .data import COLUMNS, Table

K = 100
# Bump when the generator or the reference collector changes, so a cached synthetic dataset is never reused across
# code versions (the dataset directory name hashes this together with the configuration it depends on).
GENERATOR_VERSION = "synthetic-v3: keyed per-view negative retention; apc-input/1 files"


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1)


def generate_stream(cfg: Config, seed=None, n_views=None) -> Stream:
    sc = cfg["synthetic"]
    clk = cfg.clock
    rng = np.random.default_rng(int(sc["seed"] if seed is None else seed))
    H = int(cfg["data"]["history_seconds"])
    n_live, n_hist = int(sc["live_articles"]), int(sc["history_articles"])
    n_art = n_live + n_hist
    n_read = int(sc["readers"])
    n_views = int(sc["views"] if n_views is None else n_views)
    t0, end = clk.t0, clk.end

    # ---- articles: themes from a few shared topic clusters (so reader-article affinity varies), body and title
    # vectors on the scale of the real article topic vectors
    n_clu = int(sc["topic_clusters"])
    cluster_theme = rng.dirichlet(np.full(K, 0.05), size=n_clu)
    art_cluster = rng.integers(0, n_clu, n_art)
    theme = 0.75 * cluster_theme[art_cluster] + 0.25 * rng.dirichlet(np.full(K, 0.1), size=n_art)
    body = 0.94 * (0.8 * theme + 0.2 * rng.dirichlet(np.full(K, 0.5), size=n_art))
    title = 0.57 * (0.7 * theme + 0.3 * rng.dirichlet(np.full(K, 0.3), size=n_art))
    published = np.empty(n_art, dtype=np.int64)
    published[:n_hist] = rng.integers(t0 - 12 * 86400, t0 - 86400, n_hist)
    published[n_hist:] = rng.integers(t0 - 20 * 3600, end - 3 * 3600, n_live)
    created = published - rng.integers(0, 7200, n_art)
    updated = published + rng.integers(0, 1800, n_art)
    late = rng.random(n_art) < float(sc["late_update_rate"])
    updated[late] = published[late] + rng.integers(5 * 3600, 40 * 3600, late.sum())
    earlier = (~late) & (rng.random(n_art) < 0.15)
    updated[earlier] = published[earlier] - rng.integers(1, 3600, earlier.sum())
    in_cache = rng.random(n_art) >= float(sc["cache_miss_rate"])
    n_sec = int(sc["sections"])
    section = rng.choice(n_sec, size=n_art, p=_zipf(n_sec))
    lifetime = rng.choice([20, 40, 60], size=n_art)
    hotness = rng.choice(np.arange(10, 90, 10), size=n_art)
    tags = np.full((n_art, 7), -1, dtype=np.int64)
    ntag = rng.integers(0, 8, n_art)
    for a in range(n_art):
        tags[a, :ntag[a]] = rng.choice(60, ntag[a], replace=False)
    appeal = rng.normal(0, 0.6, n_art)
    exposure = rng.integers(8 * 3600, 30 * 3600, n_art)
    art_vec = 0.3 * body + 0.7 * title

    # ---- readers: interests concentrated on one or two topic clusters, activity heterogeneous
    picks = rng.integers(0, n_clu, (n_read, 2))
    mix = rng.uniform(0.5, 1.0, n_read)[:, None]
    interest = _unit(mix * cluster_theme[picks[:, 0]] + (1 - mix) * cluster_theme[picks[:, 1]])
    activity = rng.lognormal(0, 0.8, n_read)
    affinity = _unit(art_vec) @ interest.T   # (n_art, n_read) cosine of article and reader interest

    # ---- pre-period clicks (history) on articles already published
    c_t, c_r, c_a = [], [], []
    n_h = rng.poisson(4 * activity)
    for r in np.flatnonzero(n_h):
        times = rng.integers(t0 - H, t0, n_h[r])
        for tc in times:
            ok = np.flatnonzero(published < tc)
            w = np.exp(6 * affinity[ok, r])
            c_t.append(tc)
            c_r.append(r)
            c_a.append(ok[rng.choice(len(ok), p=w / w.sum())])

    # ---- teaser views over the extract window, with a night trough
    hours = np.arange((end - t0) // 3600 + 1)
    hour_w = np.where(((hours % 24) >= 0) & ((hours % 24) < 5), 0.15, 1.0)
    hour_of = rng.choice(len(hours), size=n_views, p=hour_w / hour_w.sum())
    v_t = np.minimum(t0 + hour_of * 3600 + rng.integers(0, 3600, n_views), end)
    per_edge = int(sc["boundary_views_per_edge"])
    edges = t0 + 7200 * np.arange(1, clk.last_block + 2)
    v_t = np.concatenate([v_t, np.repeat(edges, per_edge)])
    v_t.sort()
    n_v = len(v_t)
    v_r = rng.choice(n_read, size=n_v, p=activity / activity.sum())
    v_a = np.empty(n_v, dtype=np.int64)
    v_pos = np.empty(n_v, dtype=np.int64)
    live_idx = np.arange(n_hist, n_art)
    base = float(sc["base_click_logit"])
    beta_cos = float(sc["cosine_effect"])
    late_rate = float(sc["late_click_rate"])
    for i in range(n_v):
        t = v_t[i]
        live = live_idx[(published[live_idx] <= t) & (t <= published[live_idx] + exposure[live_idx])]
        if not len(live):
            live = live_idx[np.argsort(np.abs(published[live_idx] - t))[:5]]
        prom = np.exp(appeal[live])
        a = live[rng.choice(len(live), p=prom / prom.sum())]
        rank = int(np.sum(appeal[live] > appeal[a]))
        pos = min(rank * 2 + int(rng.geometric(0.3)) - 1, 121)
        v_a[i] = a
        v_pos[i] = -1 if rng.random() < 0.06 else pos
        r = v_r[i]
        z = base + 0.8 * appeal[a] - 0.35 * np.log1p(max(pos, 0)) + beta_cos * (affinity[a, r] - 0.3) \
            + 0.15 * np.log(activity[r])
        u = rng.random()
        if u < 1 / (1 + np.exp(-z)):
            c_t.append(t + rng.integers(1, 301)); c_r.append(r); c_a.append(a)
        elif u > 1 - late_rate:
            c_t.append(t + rng.integers(301, 7800)); c_r.append(r); c_a.append(a)
        elif u > 1 - late_rate - 0.01:
            c_t.append(t - rng.integers(60, 86400)); c_r.append(r); c_a.append(a)
    # double-logged events: exact duplicate views
    dup = np.flatnonzero(rng.random(n_v) < float(sc["duplicate_rate"]))
    v_id = np.arange(n_v, dtype=np.int64)
    v_t, v_r, v_a, v_pos = (np.concatenate([x, x[dup]]) for x in (v_t, v_r, v_a, v_pos))
    v_id = np.concatenate([v_id, n_v + np.arange(len(dup))])
    return Stream(in_cache=in_cache, created=created, published=published, updated=updated, lifetime=lifetime,
                  hotness=hotness, section=section, body=body.astype(np.float32), title=title.astype(np.float32),
                  tags=tags, v_t=v_t.astype(np.int64), v_reader=v_r.astype(np.int64), v_art=v_a, v_pos=v_pos,
                  v_id=v_id, c_t=np.asarray(c_t, dtype=np.int64), c_reader=np.asarray(c_r, dtype=np.int64),
                  c_art=np.asarray(c_a, dtype=np.int64))


def _zipf(n):
    w = 1.0 / np.arange(1, n + 1)
    return w / w.sum()


def collect_stream(stream: Stream, cfg: Config, retention=None, seed=None, batches=None, keep_ids=()):
    clk = cfg.clock
    d = cfg["data"]
    return collect(stream, clk.t0, range(clk.last_block + 1) if batches is None else batches,
                   int(d["history_seconds"]), int(d["history_split_seconds"]),
                   float(d["negative_retention"] if retention is None else retention),
                   seed=seed, block_seconds=clk.block, keep_ids=keep_ids)


def stream_articles(stream: Stream) -> dict:
    """Article records of the synthetic snapshot (articles present in it), for the U13 check."""
    idx = np.flatnonzero(stream.in_cache)
    return {"published": stream.published[idx].astype(np.int64), "updated": stream.updated[idx].astype(np.int64)}


def write_synthetic_inputs(tab: Table, stream: Stream, n_sections: int, out_dir: Path, seed: int) -> Path:
    """Write a collected synthetic table and its article snapshot as an apc-input/1 directory."""
    return inputs.write_inputs(out_dir, {k: tab[k] for k in COLUMNS}, stream_articles(stream),
                               {s: f"section{s}" for s in range(n_sections)},
                               source={"description": "synthetic (apc.synthetic)", "generator": GENERATOR_VERSION,
                                       "seed": seed})


def dataset_dir(cfg: Config) -> Path:
    from .config import canonical_json
    import hashlib
    key = {"generator": GENERATOR_VERSION, "synthetic": cfg["synthetic"], "data": cfg["data"], "time": cfg["time"]}
    tag = hashlib.sha256(canonical_json(key).encode()).hexdigest()[:8]
    return cfg.output_dir() / "synthetic" / f"seed-{cfg['synthetic']['seed']}-{tag}"


def materialize(cfg: Config, out_dir: Path, seed=None) -> Path:
    """Generate the synthetic dataset (an apc-input/1 directory) into out_dir; idempotent for a given seed."""
    out_dir = Path(out_dir)
    if (out_dir / inputs.META).exists():
        return out_dir
    sc = cfg["synthetic"]
    seed = int(sc["seed"] if seed is None else seed)
    stream = generate_stream(cfg, seed=seed)
    tab, _ = collect_stream(stream, cfg, seed=seed + 1)
    import os
    import shutil
    tmp = out_dir.with_name(f"{out_dir.name}.tmp-{os.getpid()}")   # per process: concurrent builders never mix files
    write_synthetic_inputs(tab, stream, int(sc["sections"]), tmp, seed)
    try:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp.rename(out_dir)
    except OSError:
        if not (out_dir / inputs.META).exists():
            raise
        shutil.rmtree(tmp)                                          # another process finished the same dataset
    return out_dir
