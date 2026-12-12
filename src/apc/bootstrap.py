"""Paired cluster bootstrap (protocol 9.1): one common resample of whole clusters (articles) per replicate, shared by
every arm, contrast and slice; repeat draws kept as multiplicities; strata (windows) never resampled."""
from __future__ import annotations

import numpy as np

from .metrics import SAUCEngine

# Contrasts of protocol 1.4: name -> (arm a, arm b); value = sAUC(a) - sAUC(b). Arms given as lists (swap replicates,
# network seeds) enter as the mean of per-member sAUC.
CONTRASTS = {
    "cos": ("Dc", "Dm"),            # primary
    "pers": ("D", "C"),             # key secondary
    "cos_swap": ("Dc", "Dc_sh"),
    "swap": ("D", "Dsh"),
    "meta": ("Dm", "C"),
    "prof": ("D", "Dc"),
    "ctx": ("A", "S"),
    "pop": ("B", "A"),
    "content": ("C", "B"),
    "cos_hgb": ("hgb_Dc", "hgb_Dm"),
    "pers_hgb": ("hgb_D", "hgb_C"),
    "cap": ("Dsh", "Dm"),
    "rel": ("D", "D_rel"),
}


def contrast_estimates(values: dict, contrasts=CONTRASTS) -> dict:
    return {c: values[a] - values[b] for c, (a, b) in contrasts.items() if a in values and b in values}


class PairedBootstrap:
    """Precomputes one SAUCEngine per (arm member, slice); evaluates any weight vector over all of them."""

    def __init__(self, preds: dict, y, stratum, slices: dict, contrasts=CONTRASTS):
        self.contrasts = contrasts
        self.slices = slices
        self.engines = {}
        for arm, p in preds.items():
            members = p if isinstance(p, list) else [p]
            for name, m in slices.items():
                idx = np.flatnonzero(m)
                self.engines[(arm, name)] = (idx, [SAUCEngine(y[idx], np.asarray(q)[idx], stratum[idx])
                                                   for q in members])
        self.arms = list(preds)

    def evaluate(self, w) -> dict:
        out = {}
        for name in self.slices:
            vals = {}
            for arm in self.arms:
                idx, engs = self.engines[(arm, name)]
                ww = w[idx]
                vals[arm] = float(np.mean([e(ww) for e in engs]))
            out.update({f"auc:{arm}|{name}": v for arm, v in vals.items()})
            out.update({f"{c}|{name}": v for c, v in contrast_estimates(vals, self.contrasts).items()})
        return out


def paired_cluster_bootstrap(preds: dict, y, stratum, cluster, slices: dict, B: int, seed: int,
                             contrasts=CONTRASTS) -> dict:
    y = np.asarray(y)
    stratum = np.asarray(stratum)
    clusters, row_cluster = np.unique(np.asarray(cluster), return_inverse=True)
    pb = PairedBootstrap(preds, y, stratum, slices, contrasts)
    point = pb.evaluate(np.ones(len(y)))
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, len(clusters), len(clusters)), minlength=len(clusters))
        reps.append(pb.evaluate(mult[row_cluster].astype(np.float64)))
    out = {}
    for key, est in point.items():
        vals = np.array([r[key] for r in reps], dtype=np.float64)
        ok = np.isfinite(vals)
        v = vals[ok]
        out[key] = {"estimate": est, "ci_low": float(np.percentile(v, 2.5)) if len(v) else float("nan"),
                    "ci_high": float(np.percentile(v, 97.5)) if len(v) else float("nan"),
                    "se": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                    "share_le_0": float(np.mean(v <= 0)) if len(v) else float("nan"),
                    "dropped": int((~ok).sum()), "B": int(B), "seed": int(seed)}
    return out


def interpret(ci_low: float, ci_high: float, delta_min: float) -> str:
    """The seven exhaustive cases of protocol section 10 for an interval [L, U]."""
    L, U = ci_low, ci_high
    if L > delta_min:
        return "gain above the research threshold"
    if 0 < L <= delta_min < U:
        return "gain; whether it reaches the research threshold is unresolved"
    if 0 < L and U <= delta_min:
        return "gain below the research threshold"
    if -delta_min < L <= 0 <= U < delta_min:
        return "no gain at the research threshold"
    if L <= 0 <= U:
        return "inconclusive at this sample size"
    if U < 0 and L > -delta_min:
        return "small loss below the research threshold; no benefit"
    return "worsens discrimination (negative result)"
