"""Metrics (protocol 1.3, 8.1-8.2): weighted window-stratified ROC AUC and population-scale metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def _auc_parts(y, p, w):
    """Numerator and denominator of the weighted Mann-Whitney statistic (ties count 1/2)."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    uniq, inv = np.unique(p, return_inverse=True)
    wp = np.bincount(inv, weights=w * (y == 1), minlength=len(uniq))
    wn = np.bincount(inv, weights=w * (y == 0), minlength=len(uniq))
    below = np.cumsum(wn) - wn
    return float(np.sum(wp * (below + 0.5 * wn))), float(wp.sum() * wn.sum())


def sauc(y, p, stratum, w=None) -> float:
    """Window-stratified ROC AUC: pairs only within a stratum; pair (i, j) weighs w_i * w_j."""
    y = np.asarray(y)
    stratum = np.asarray(stratum)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    num = den = 0.0
    for s in np.unique(stratum):
        m = stratum == s
        a, b = _auc_parts(y[m], np.asarray(p)[m], w[m])
        num += a
        den += b
    return num / den if den > 0 else float("nan")


def per_stratum(y, p, stratum, w=None):
    """[{stratum, auc, pair_weight, n_pos, n_neg}] with pair weights pi_s summing to 1."""
    y = np.asarray(y)
    stratum = np.asarray(stratum)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    rows, total = [], 0.0
    for s in np.unique(stratum):
        m = stratum == s
        a, b = _auc_parts(y[m], np.asarray(p)[m], w[m])
        rows.append({"stratum": int(s), "auc": a / b if b > 0 else float("nan"), "pairs": b,
                     "n_pos": int((y[m] == 1).sum()), "n_neg": int((y[m] == 0).sum())})
        total += b
    for r in rows:
        r["pair_weight"] = r["pairs"] / total if total > 0 else float("nan")
    return rows


class SAUCEngine:
    """sAUC of one fixed score vector under many weight vectors (bootstrap): the sort order and tie groups do not
    depend on the weights, so each evaluation is two bincounts and a cumulative sum."""

    def __init__(self, y, p, stratum):
        y = np.asarray(y)
        p = np.asarray(p, dtype=np.float64)
        stratum = np.asarray(stratum, dtype=np.int64)
        order = np.lexsort((p, stratum))
        ps, ss = p[order], stratum[order]
        new = np.ones(len(order), dtype=bool)
        new[1:] = (ps[1:] != ps[:-1]) | (ss[1:] != ss[:-1])
        gid_sorted = np.cumsum(new) - 1
        self.n_groups = int(gid_sorted[-1]) + 1 if len(order) else 0
        self.gid = np.empty(len(order), dtype=np.int64)
        self.gid[order] = gid_sorted
        self.gstratum = ss[new]
        _, self.sidx = np.unique(self.gstratum, return_inverse=True)
        self.first = np.searchsorted(self.gstratum, self.gstratum, side="left")  # first group of each stratum
        self.yp = (y == 1).astype(np.float64)
        self.yn = (y == 0).astype(np.float64)

    def __call__(self, w):
        wp = np.bincount(self.gid, weights=w * self.yp, minlength=self.n_groups)
        wn = np.bincount(self.gid, weights=w * self.yn, minlength=self.n_groups)
        cn = np.cumsum(wn)
        below = cn - wn - np.concatenate([[0.0], cn])[self.first]
        num = np.sum(wp * (below + 0.5 * wn))
        den = np.sum(np.bincount(self.sidx, weights=wp) * np.bincount(self.sidx, weights=wn))
        return num / den if den > 0 else float("nan")


# ---------------------------------------------------------------------------------------------------------------
# Population-scale metrics (protocol 8.2)
# ---------------------------------------------------------------------------------------------------------------

def prior_correct(p_s, retention: float):
    """p~ = sigma(logit p_s - ln(1/retention)); exact for models trained unweighted on the retained sample."""
    p = np.clip(np.asarray(p_s, dtype=np.float64), 1e-15, 1 - 1e-15)
    z = np.log(p) - np.log1p(-p) - np.log(1.0 / retention)
    return 1.0 / (1.0 + np.exp(-z))


def weighted_logistic(x, y, w, iters=50):
    """Unpenalized weighted logistic regression of y on [1, x] by Newton-Raphson; returns (intercept, slope)."""
    X = np.stack([np.ones_like(x), x], axis=1)
    beta = np.zeros(2)
    for _ in range(iters):
        z = X @ beta
        mu = 1 / (1 + np.exp(-z))
        g = X.T @ (w * (y - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def population_metrics(y, p_s, stratum, omega, retention: float, bins: int = 10) -> dict:
    y = np.asarray(y)
    stratum = np.asarray(stratum)
    omega = np.asarray(omega, dtype=np.float64)
    pt = prior_correct(p_s, retention)
    pc = np.clip(pt, 1e-7, 1 - 1e-7)
    ll = float(np.sum(omega * -(y * np.log(pc) + (1 - y) * np.log(1 - pc))) / omega.sum())
    brier = float(np.sum(omega * (y - pt) ** 2) / omega.sum())
    ap_s, ap_p, wts = [], [], []
    for s in np.unique(stratum):
        m = stratum == s
        if y[m].min() == y[m].max():
            continue
        ap_s.append(average_precision_score(y[m], p_s[m]))
        ap_p.append(average_precision_score(y[m], pt[m], sample_weight=omega[m]))
        wts.append((y[m] == 1).sum())
    wts = np.asarray(wts, dtype=float)
    lo = np.log(pc) - np.log1p(-pc)
    intercept, slope = weighted_logistic(lo, y.astype(float), omega)
    order = np.argsort(pt, kind="mergesort")
    cw = np.cumsum(omega[order]) / omega.sum()
    bin_of = np.minimum((cw * bins).astype(int), bins - 1)
    rel = []
    for b in range(bins):
        m = order[bin_of == b]
        if not len(m):
            continue
        rel.append({"bin": b, "p_low": float(pt[m].min()), "p_high": float(pt[m].max()),
                    "mean_pred": float(np.sum(omega[m] * pt[m]) / omega[m].sum()),
                    "obs_rate": float(np.sum(omega[m] * y[m]) / omega[m].sum()),
                    "weight_sum": float(omega[m].sum()), "n_rows": int(len(m)), "n_pos": int(y[m].sum())})
    return {"log_loss": ll, "brier": brier,
            "ap_sample": float(np.sum(np.asarray(ap_s) * wts) / wts.sum()) if len(wts) else float("nan"),
            "ap_population": float(np.sum(np.asarray(ap_p) * wts) / wts.sum()) if len(wts) else float("nan"),
            "base_rate_population": float(np.sum(omega * y) / omega.sum()),
            "calibration_intercept": intercept, "calibration_slope": slope, "reliability": rel}
