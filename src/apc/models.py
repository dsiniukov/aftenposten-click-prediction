"""Model families (protocol section 6). All are trained unweighted on the sample scale; no class or sample weights
(protocol 8.2), which the training entry point enforces."""
from __future__ import annotations

import hashlib
import itertools
import time
import warnings

import numpy as np


class FitFailure(Exception):
    pass


def refuse_weights(sample_weight=None, class_weight=None):
    """Protocol 8.2 / test 10: the analytic prior correction is only valid for unweighted training."""
    if sample_weight is not None or class_weight is not None:
        raise ValueError("training weights are not allowed: models are trained unweighted and the prior correction "
                         "sigma(logit p - ln 20) is applied analytically")


# ---------------------------------------------------------------------------------------------------------------
# Grids in complexity order (protocol 7.1)
# ---------------------------------------------------------------------------------------------------------------

def lr_grid(cfg):
    return [{"C": float(c)} for c in sorted(cfg["models"]["lr"]["C_grid"])]


def hgb_grid(cfg):
    h = cfg["models"]["hgb"]
    grid = [{"learning_rate": float(lr), "max_leaf_nodes": int(lv), "min_samples_leaf": int(ms)}
            for lr, lv, ms in itertools.product(h["learning_rate"], h["max_leaf_nodes"], h["min_samples_leaf"])]
    return sorted(grid, key=lambda g: (g["max_leaf_nodes"], -g["min_samples_leaf"], -g["learning_rate"]))


def hgb_checkpoints(cfg, learning_rate):
    cps = cfg["models"]["hgb"]["checkpoints"]
    key = next(k for k in cps if abs(float(k) - learning_rate) < 1e-12)
    return [int(k) for k in cps[key]]


def mlp_grid(cfg):
    m = cfg["models"]["mlp"]
    grid = [{"hidden": tuple(int(x) for x in h), "learning_rate": float(lr), "dropout": float(d)}
            for h, lr, d in itertools.product(m["hidden"], m["learning_rate"], m["dropout"])]
    return sorted(grid, key=lambda g: (len(g["hidden"]), sum(g["hidden"]), -g["dropout"], -g["learning_rate"]))


def complexity_key(family, cfg):
    """Sort key over (hyperparameters, checkpoint); earlier = cheaper (protocol 7.1)."""
    if family == "lr":
        return lambda c: (c[0]["C"],)
    if family == "hgb":
        return lambda c: (c[0]["max_leaf_nodes"], -c[0]["min_samples_leaf"], -c[0]["learning_rate"], c[1])
    if family == "mlp":
        return lambda c: (len(c[0]["hidden"]), sum(c[0]["hidden"]), -c[0]["dropout"], -c[0]["learning_rate"], c[1])
    raise ValueError(family)


def grid(family, cfg):
    return {"lr": lr_grid, "hgb": hgb_grid, "mlp": mlp_grid}[family](cfg)


# ---------------------------------------------------------------------------------------------------------------
# Logistic regression
# ---------------------------------------------------------------------------------------------------------------

def fit_lr(X, y, C, cfg, sample_weight=None, class_weight=None):
    """L2 logistic regression (scikit-learn 1.9: `l1_ratio=0` is the L2 penalty; the `penalty` argument is deprecated
    there). Convergence check: no ConvergenceWarning and n_iter_ < max_iter; else refit with the retry cap; else
    FitFailure."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    refuse_weights(sample_weight, class_weight)
    p = cfg["models"]["lr"]
    info = {"retried": False}
    for attempt, max_iter in enumerate((int(p["max_iter"]), int(p["retry_max_iter"]))):
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            m = LogisticRegression(C=float(C), l1_ratio=0.0, solver="lbfgs", max_iter=max_iter, tol=float(p["tol"]),
                                   fit_intercept=True, class_weight=None)
            m.fit(X, y)
        conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        n_iter = int(np.max(m.n_iter_))
        info.update({"n_iter": n_iter, "max_iter": max_iter, "seconds": time.perf_counter() - t0,
                     "convergence_warning": conv_warn})
        if not conv_warn and n_iter < max_iter:
            return m, info
        info["retried"] = True
    raise FitFailure(f"LR did not converge (C={C}, n_iter={info['n_iter']})")


def lr_hash(m) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(m.coef_, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(m.intercept_, dtype=np.float64).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Histogram gradient boosting
# ---------------------------------------------------------------------------------------------------------------

def fit_hgb(X, y, cat_mask, hp, max_iter, cfg, sample_weight=None, class_weight=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    refuse_weights(sample_weight, class_weight)
    h = cfg["models"]["hgb"]
    t0 = time.perf_counter()
    m = HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=hp["learning_rate"], max_iter=int(max_iter),
        max_leaf_nodes=hp["max_leaf_nodes"], max_depth=None, min_samples_leaf=hp["min_samples_leaf"],
        l2_regularization=0.0, max_features=1.0, max_bins=int(h["max_bins"]),
        categorical_features=cat_mask if cat_mask.any() else None, early_stopping=False,
        random_state=int(h["random_state"]), class_weight=None)
    m.fit(X, y)
    return m, {"seconds": time.perf_counter() - t0, "n_iter": int(m.n_iter_)}


def hgb_staged(m, X, checkpoints):
    keep = set(int(k) for k in checkpoints)
    out = {}
    for k, p in enumerate(m.staged_predict_proba(X), 1):
        if k in keep:
            out[k] = p[:, 1].astype(np.float64)
    return out


def hgb_hash(m) -> str:
    h = hashlib.sha256()
    for stage in m._predictors:
        for pred in stage:
            h.update(np.ascontiguousarray(pred.nodes).tobytes())
    h.update(np.asarray(m._baseline_prediction, dtype=np.float64).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Feed-forward network (PyTorch, CPU)
# ---------------------------------------------------------------------------------------------------------------

def _torch(threads):
    import torch
    torch.set_num_threads(int(threads))
    torch.use_deterministic_algorithms(True)
    return torch


def build_mlp(torch, n_in, hidden, dropout):
    layers, prev = [], n_in
    for h in hidden:
        layers += [torch.nn.Linear(prev, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        prev = h
    layers.append(torch.nn.Linear(prev, 1))
    return torch.nn.Sequential(*layers)


def train_mlp(X, y, hp, seed, epochs, cfg, X_eval=None, record=(), sample_weight=None, class_weight=None):
    """Adam, batch 512 reshuffled each epoch, BCEWithLogits, no early stopping. Returns (model, {epoch: p_eval})."""
    refuse_weights(sample_weight, class_weight)
    m = cfg["models"]["mlp"]
    torch = _torch(m["threads"])
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    net = build_mlp(torch, X.shape[1], hp["hidden"], hp["dropout"])
    opt = torch.optim.Adam(net.parameters(), lr=hp["learning_rate"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    Xe = torch.from_numpy(np.ascontiguousarray(X_eval, dtype=np.float32)) if X_eval is not None else None
    bs = int(m["batch_size"])
    rec = set(int(e) for e in record)
    out = {}
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for b in range(0, len(Xt), bs):
            idx = perm[b:b + bs]
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]).squeeze(1), yt[idx])
            loss.backward()
            opt.step()
        if epoch in rec and Xe is not None:
            out[epoch] = mlp_predict(net, Xe, torch)
    return net, out, {"seconds": time.perf_counter() - t0}


def mlp_predict(net, X, torch=None):
    import torch as _t
    torch = torch or _t
    Xt = X if isinstance(X, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Xt).squeeze(1)).numpy().astype(np.float64)


def mlp_hash(net) -> str:
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
