"""Follow-up features (exploratory; not part of protocol-v1).

* Extra past-only popularity horizons, used simultaneously with the protocol's 60-minute count (the earlier
  sensitivity check S-W30 replaced the 60-minute window instead):
    pop_clk10 = log1p(n10), pop_clk30 = log1p(n30), with n_W the number of positive rows of the same article with
    t - 300 - W <= t_j < t - 300 (rule R5: a positive is settled 300 s after its view; strict, integer seconds);
    pop_trend = n10 / 10 - (n30 - n10) / 20, resolved clicks per minute in the most recent 10 minutes minus the
    preceding 20 minutes. Counts of positives only: no denominator, because the impressions of the open batch
    (negatives) are not available before the batch closes.
* Element-wise article x profile products, one 100-vector per available profile:
    ix_older = art_vec * older_vec, ix_recent = art_vec * recent_vec; NaN when the profile is missing (HGB keeps NaN;
    the linear preprocessing standardizes on the fitting rows and sets missing values to 0, as for the profile
    vectors themselves, with the availability flags already in every arm from Dm on).

The base `FeatureStore` is used unchanged for every protocol-v1 feature, so arm D is byte-identical to the
registered D inputs on the same rows.
"""
from __future__ import annotations

import copy

import numpy as np

from ..config import Config, with_overrides
from ..data import Table
from ..features import KIND, FeatureStore, Frozen, Prep

FOLLOWUP_KIND = {
    "pop_clk10": ("raw", "raw"),
    "pop_clk30": ("raw", "raw"),
    "pop_trend": ("std", "raw"),
    "ix_older": ("std", "raw"),
    "ix_recent": ("std", "raw"),
}
FOLLOWUP_GROUPS = {"pop_extra": ["pop_clk10", "pop_clk30", "pop_trend"], "interaction": ["ix_older", "ix_recent"]}


def register_kinds() -> None:
    """Add the follow-up names to the transformation table; never changes a protocol-v1 entry."""
    for k, v in FOLLOWUP_KIND.items():
        if k in KIND and KIND[k] != v:
            raise RuntimeError(f"follow-up feature {k} would change a registered transformation")
        KIND[k] = v


def followup_config(cfg: Config, fcfg: dict) -> Config:
    """Protocol config with the follow-up feature sets added as arms (D keeps its registered column order)."""
    register_kinds()
    arms = copy.deepcopy(cfg["arms"])
    arms["feature_list_version"] = "followup-features-1"
    arms["groups"].update(FOLLOWUP_GROUPS)
    for name, groups in fcfg["feature_sets"].items():
        if name in arms["arms"] and arms["arms"][name] != groups:
            raise RuntimeError(f"feature set {name} differs from the registered arm")
        arms["arms"][name] = list(groups)
    return with_overrides(cfg, arms=arms)


def click_counts(tab: Table, delay: int, window: int) -> np.ndarray:
    """Resolved positives of the same article with t - delay - window <= t_j < t - delay (as protocol 4.3)."""
    t, y, art = tab["t"], tab["y"], tab["article"]
    out = np.zeros(tab.n, dtype=np.int64)
    order = np.argsort(art, kind="stable")
    bounds = np.flatnonzero(np.diff(art[order])) + 1
    for idx in np.split(order, bounds):
        if not len(idx):
            continue
        ti = t[idx]
        pos = np.sort(ti[y[idx] == 1])
        out[idx] = np.searchsorted(pos, ti - delay, side="left") - np.searchsorted(pos, ti - delay - window,
                                                                                   side="left")
    return out


class FollowupStore(FeatureStore):
    def __init__(self, tab: Table, cfg: Config, frozen: Frozen, fcfg: dict):
        super().__init__(tab, cfg, frozen, donors=None)
        fp = fcfg["features"]
        delay = int(cfg["features"]["popularity_label_delay_seconds"])
        short, long_ = (int(w) for w in fp["popularity_horizons_seconds"])
        n_s = click_counts(tab, delay, short)
        n_l = click_counts(tab, delay, long_)
        self.extra_counts = {short: n_s, long_: n_l}
        c = self.cols
        c["pop_clk10"] = np.log1p(n_s.astype(np.float64))
        c["pop_clk30"] = np.log1p(n_l.astype(np.float64))
        c["pop_trend"] = n_s / (short / 60.0) - (n_l - n_s) / ((long_ - short) / 60.0)
        a = tab["art_vec"].astype(np.float32)
        ho, hr = tab["has_older"].astype(bool), tab["has_recent"].astype(bool)
        c["ix_older"] = np.where(ho[:, None], a * tab["older_vec"], np.nan).astype(np.float32)
        c["ix_recent"] = np.where(hr[:, None], a * tab["recent_vec"], np.nan).astype(np.float32)


def std_column_mask(prep: Prep, store: FeatureStore) -> np.ndarray:
    """Columns of a linear-kind design matrix that come from standardized ("std") inputs (F5 clipping variant)."""
    assert prep.kind == "linear"
    mask = []
    for nm in prep.names:
        how = KIND[nm][0]
        if how == "std":
            width = int(np.prod(np.asarray(store.get(nm)[:1]).shape[1:])) or 1
            mask += [True] * width
        elif how == "section_onehot":
            mask += [False] * (len(prep.params[nm]["keep"]) + 1)
        elif how == "daypart_onehot":
            mask += [False] * len(prep.params[nm]["levels"])
        elif how == "slot_onehot":
            mask += [False] * 8
        else:
            x = np.asarray(store.get(nm)[:1])
            mask += [False] * (1 if x.ndim == 1 else x.shape[1])
    mask = np.asarray(mask, dtype=bool)
    if len(mask) != len(prep.columns):
        raise RuntimeError("column mask does not match the design matrix")
    return mask
