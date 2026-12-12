"""Chronological splits (protocol 3.2 R1 and section 5): closed-batch admission with one gap block per origin."""
from __future__ import annotations

import hashlib

import numpy as np

from .config import Config, utc_to_unix
from .data import Table

CLOSED_BATCH = "closed-batch-v1"
LABEL_HORIZON = "label-horizon"   # previous design, sensitivity S-AVAIL only


def fold_specs(cfg: Config):
    return [dict(fold=f["fold"], origin=utc_to_unix(f["origin_utc"]), block=f["validation_block"],
                 gap=f["gap_block"], fit_blocks=tuple(f["fit_blocks"])) for f in cfg["splits"]["folds"]]


def window_specs(cfg: Config):
    return [dict(window=w["window"], origin=utc_to_unix(w["origin_utc"]), block=w["scored_block"],
                 gap=w["gap_block"], fit_blocks=tuple(w["fit_blocks"])) for w in cfg["splits"]["windows"]]


def fit_mask(tab: Table, cfg: Config, origin: int, rule: str = CLOSED_BATCH) -> np.ndarray:
    clk = cfg.clock
    t = tab["t"]
    if rule == CLOSED_BATCH:
        return (t > clk.dev0) & (tab["A"] < origin)
    if rule == LABEL_HORIZON:
        return (t >= clk.start(1)) & (t < origin - clk.gap)
    raise ValueError(rule)


def fit_rows(tab: Table, cfg: Config, origin: int, rule: str = CLOSED_BATCH) -> np.ndarray:
    return np.flatnonzero(fit_mask(tab, cfg, origin, rule))


def block_rows(tab: Table, b: int) -> np.ndarray:
    return np.flatnonzero(tab["block"] == b)


def assessment_rows(tab: Table, cfg: Config) -> np.ndarray:
    blocks = [w["block"] for w in window_specs(cfg)]
    return np.flatnonzero(np.isin(tab["block"], blocks))


def validation_rows(tab: Table, cfg: Config) -> np.ndarray:
    blocks = [f["block"] for f in fold_specs(cfg)]
    return np.flatnonzero(np.isin(tab["block"], blocks))


def index_hash(idx) -> str:
    return hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest()


def seen_in_fit(tab: Table, cfg: Config, specs=None) -> np.ndarray:
    """seen_in_fit(i): the article of row i has at least one row in the fitting set of the origin that scores
    row i (assessment windows by default; development folds when specs=fold_specs(cfg)). False elsewhere."""
    specs = specs if specs is not None else window_specs(cfg)
    seen = np.zeros(tab.n, dtype=bool)
    for s in specs:
        ev = tab["block"] == s["block"]
        fa = np.unique(tab["article"][fit_mask(tab, cfg, s["origin"])])
        seen[ev] = np.isin(tab["article"][ev], fa)
    return seen


def role_summary(tab: Table, cfg: Config) -> list:
    """Row counts per role and origin, fitting-row hash and latest closing time (run manifest, test 3)."""
    out = []
    for kind, specs in (("fold", fold_specs(cfg)), ("window", window_specs(cfg))):
        for s in specs:
            fit = fit_rows(tab, cfg, s["origin"])
            ev = block_rows(tab, s["block"])
            out.append({
                "role": kind, "id": s.get("fold", s.get("window")), "origin": s["origin"], "scored_block": s["block"],
                "fit_rows": int(len(fit)), "fit_positives": int(tab["y"][fit].sum()),
                "fit_blocks": [int(tab["block"][fit].min()), int(tab["block"][fit].max())] if len(fit) else None,
                "fit_rows_sha256": index_hash(fit),
                "fit_latest_closing": int(tab["A"][fit].max()) if len(fit) else None,
                "scored_rows": int(len(ev)), "scored_positives": int(tab["y"][ev].sum()),
            })
    return out
