"""Reference implementation of the collector rule (protocol 1.2 and 2.2) for synthetic event streams.

Per 2-hour batch [s, e]: views with s <= t <= e (inclusive at both ends); clicks of those readers in
[s - H, e + 300]. A view is skipped if the reader's earliest fetched click on the article is before t or more than
300 s after t, if the article is missing from the cache, or if the article was updated after t; a view without a
fetched click is a negative kept with probability `retention`. History: the reader's fetched clicks with
0 <= t - t_c <= H, bucketed as recent (age < H/3) and older (age > H/3) with the empty-token quirk of the original
collection query (protocol 4.4), profiles = mean of 0.6 body + 0.4 title over cached history articles.

Written in 2026 from the protocol's description of the collection rule; no code of the original collector is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import INT_FIELDS, TAGS, VEC_FIELDS, Table, empty_columns

ARTICLE_TITLE_FRAC = 0.7      # article vector = 0.3 body + 0.7 title
PROFILE_TITLE_FRAC = 0.4      # history article vector = 0.6 body + 0.4 title
LABEL_LAG = 300


@dataclass
class Stream:
    """Raw synthetic events. Articles are integer indices into the cache arrays."""
    # article cache (one entry per article index)
    in_cache: np.ndarray
    created: np.ndarray
    published: np.ndarray
    updated: np.ndarray
    lifetime: np.ndarray
    hotness: np.ndarray
    section: np.ndarray
    body: np.ndarray
    title: np.ndarray
    tags: np.ndarray
    # teaser views
    v_t: np.ndarray
    v_reader: np.ndarray
    v_art: np.ndarray
    v_pos: np.ndarray
    v_id: np.ndarray
    # clicks (Article / SalesPoster views)
    c_t: np.ndarray
    c_reader: np.ndarray
    c_art: np.ndarray

    def with_events(self, views=None, clicks=None, drop_clicks=None) -> "Stream":
        """Copy with extra views (t, reader, art, pos, id) / clicks (t, reader, art) appended or clicks removed."""
        d = dict(self.__dict__)
        if views is not None:
            v = np.asarray(views, dtype=np.int64).reshape(-1, 5)
            for k, col in zip(("v_t", "v_reader", "v_art", "v_pos", "v_id"), v.T):
                d[k] = np.concatenate([d[k], col])
        if clicks is not None:
            c = np.asarray(clicks, dtype=np.int64).reshape(-1, 3)
            for k, col in zip(("c_t", "c_reader", "c_art"), c.T):
                d[k] = np.concatenate([d[k], col])
        if drop_clicks is not None:
            keep = np.ones(len(d["c_t"]), dtype=bool)
            for (tt, rr, aa) in np.asarray(drop_clicks, dtype=np.int64).reshape(-1, 3):
                keep &= ~((d["c_t"] == tt) & (d["c_reader"] == rr) & (d["c_art"] == aa))
            d = d | {k: d[k][keep] for k in ("c_t", "c_reader", "c_art")}
        return Stream(**d)


def keyed_uniform(seed: int, batch: int, ids) -> np.ndarray:
    """U[0, 1) per (seed, batch, view id) by SplitMix64: one independent draw per fetched view that does not depend on
    which other views exist, so test scenarios that differ by one event keep every other retention draw."""
    golden = np.uint64(0x9E3779B97F4A7C15)
    base = np.uint64((int(seed) * 0x100000001B3 + int(batch) * 0x1000193) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        z = base + (np.asarray(ids, dtype=np.int64).astype(np.uint64) + np.uint64(1)) * golden
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def collect(stream: Stream, t0: int, batches, H: int, H3: int, retention: float = 0.05, seed=None,
            block_seconds: int = 7200, keep_ids=()):
    """Run the collector over the given batches. Returns (Table of extract rows in file order, side info dict with
    the view id, reader and batch of every row). Negative retention is an independent keyed draw per (seed, batch,
    view id) (the original draw was unseeded); retention=1 keeps every negative; views in keep_ids are always retained
    (tests that need a specific negative row)."""
    seed = 0 if seed is None else int(seed)
    keep_ids = set(int(v) for v in keep_ids)
    rows, side = [], {"v_id": [], "reader": [], "batch": []}
    c_order = np.lexsort((stream.c_art, stream.c_t, stream.c_reader))
    c_reader, c_t, c_art = stream.c_reader[c_order], stream.c_t[c_order], stream.c_art[c_order]
    r_bounds = {}
    if len(c_reader):
        starts = np.flatnonzero(np.r_[True, c_reader[1:] != c_reader[:-1]])
        ends = np.r_[starts[1:], len(c_reader)]
        r_bounds = {int(c_reader[s]): (s, e) for s, e in zip(starts, ends)}
    for b in batches:
        s = t0 + b * block_seconds
        e = s + block_seconds
        vm = np.flatnonzero((stream.v_t >= s) & (stream.v_t <= e))
        vm = vm[np.lexsort((stream.v_id[vm], stream.v_art[vm], stream.v_reader[vm], stream.v_t[vm]))]
        lo_c, hi_c = s - H, e + LABEL_LAG
        u = keyed_uniform(seed, b, stream.v_id[vm])
        for v, uv in zip(vm, u):
            t, r, a = int(stream.v_t[v]), int(stream.v_reader[v]), int(stream.v_art[v])
            if r in r_bounds:
                i0, i1 = r_bounds[r]
                ct, ca = c_t[i0:i1], c_art[i0:i1]
                f = (ct >= lo_c) & (ct <= hi_c)
                ct, ca = ct[f], ca[f]
            else:
                ct = ca = np.zeros(0, dtype=np.int64)
            same = ct[ca == a]
            ec = int(same.min()) if len(same) else None
            if ec is not None and (ec < t or ec > t + LABEL_LAG):
                continue
            if not stream.in_cache[a]:
                continue
            if stream.updated[a] > t:
                continue
            label = 1 if ec is not None else 0
            if label == 0 and retention < 1 and uv >= retention and int(stream.v_id[v]) not in keep_ids:
                continue
            rows.append(_row(stream, t, a, int(stream.v_pos[v]), label, ct, ca, H, H3))
            side["v_id"].append(int(stream.v_id[v]))
            side["reader"].append(r)
            side["batch"].append(b)
    cols = empty_columns(len(rows))
    for i, row in enumerate(rows):
        for k in INT_FIELDS:
            cols[k][i] = row[k]
        cols[TAGS][i] = row[TAGS]
        for k in VEC_FIELDS:
            cols[k][i] = row[k]
    return Table(cols), {k: np.asarray(v, dtype=np.int64) for k, v in side.items()}


def _row(stream, t, a, pos, label, ct, ca, H, H3):
    age = t - ct
    hm = (age >= 0) & (age <= H)
    ages, arts, times = age[hm], ca[hm], ct[hm]
    if len(ages):
        recent_ids = sorted(set(arts[ages < H3].tolist()))
        older_ids = sorted(set(arts[ages > H3].tolist()))
        recent_tokens = len(recent_ids) + int((ages >= H3).any())
        older_tokens = len(older_ids) + int((ages <= H3).any())
        first, last = int(times.min()), int(times.max())
        avg = int(np.mean(np.unique(ages)))  # AVG(DISTINCT datediff), truncated by int()
    else:
        recent_ids, older_ids = [], []
        recent_tokens = older_tokens = 1   # ['', ''] is never reset by the original collector's check
        first = last = avg = 0
    art_vec = (1 - ARTICLE_TITLE_FRAC) * stream.body[a].astype(np.float64) + \
        ARTICLE_TITLE_FRAC * stream.title[a].astype(np.float64)
    return {
        "t": t, "y": label, "slot": pos, "last_click": last, "avg_click": avg, "first_click": first,
        "created": int(stream.created[a]), "published": int(stream.published[a]), "updated": int(stream.updated[a]),
        "lifetime": int(stream.lifetime[a]), "hotness": int(stream.hotness[a]), "section": int(stream.section[a]),
        "history_length": recent_tokens + older_tokens, TAGS: stream.tags[a],
        "art_vec": art_vec.astype(np.float32), "older_vec": _profile(stream, older_ids),
        "recent_vec": _profile(stream, recent_ids),
    }


def _profile(stream, ids):
    acc = np.zeros(stream.body.shape[1], dtype=np.float64)
    k = 0
    for a in ids:
        if stream.in_cache[a]:
            acc += (1 - PROFILE_TITLE_FRAC) * stream.body[a].astype(np.float64) + \
                PROFILE_TITLE_FRAC * stream.title[a].astype(np.float64)
            k += 1
    if k == 0:
        acc[0] = -1.0
    else:
        acc /= k
    return acc.astype(np.float32)
