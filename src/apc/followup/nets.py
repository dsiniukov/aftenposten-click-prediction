"""Interaction-aware feed-forward network (exploratory follow-up).

Input: the linear-kind design matrix of a feature set (fold-local standardization, missing profile values set to 0).
The article topic vector a, the older profile o and the recent profile r are projected separately (no bias) into a
shared k-dimensional space; their element-wise products carry the reader-article interaction:

    pa = a W_a,  po = (o W_o) m_o,  pr = (r W_r) m_r          (m = profile availability flag, 0 or 1)
    h  = [context, pa, po, pr, pa * po, pa * pr]
    logit = head(h)                                            (Linear -> ReLU -> Dropout per hidden layer)

`context` is every other column (slot, section, daypart, popularity, activity, profile shape, the two cosines).
Training mirrors the protocol's network loop: Adam, BCEWithLogits, batch 512 reshuffled per epoch with a seeded
generator, deterministic algorithms, no class or sample weights; predictions are recorded at fixed epoch checkpoints.
"""
from __future__ import annotations

import time

import numpy as np

from ..models import _torch, build_mlp, refuse_weights


def layout_from_columns(columns) -> dict:
    cols = list(columns)
    pick = lambda pre: [i for i, c in enumerate(cols) if c.startswith(pre)]
    art, old, rec = pick("art_topic_"), pick("older_topic_"), pick("recent_topic_")
    if not (len(art) == len(old) == len(rec) == 100):
        raise ValueError("interaction network needs art_topic, older_topic and recent_topic (100 columns each)")
    fo, fr = cols.index("has_older"), cols.index("has_recent")
    used = set(art) | set(old) | set(rec)
    ctx = [i for i in range(len(cols)) if i not in used]
    return {"art": art, "older": old, "recent": rec, "flag_older": fo, "flag_recent": fr, "context": ctx}


def build_ianet(torch, layout: dict, proj_dim: int, head, dropout: float):
    nn = torch.nn

    class IANet(nn.Module):
        def __init__(self):
            super().__init__()
            for k in ("art", "older", "recent", "context"):
                self.register_buffer(f"i_{k}", torch.tensor(layout[k], dtype=torch.long))
            self.fo, self.fr = int(layout["flag_older"]), int(layout["flag_recent"])
            self.pa = nn.Linear(len(layout["art"]), proj_dim, bias=False)
            self.po = nn.Linear(len(layout["older"]), proj_dim, bias=False)
            self.pr = nn.Linear(len(layout["recent"]), proj_dim, bias=False)
            self.head = build_mlp(torch, len(layout["context"]) + 5 * proj_dim, tuple(head), dropout)

        def forward(self, x):
            mo = x[:, self.fo:self.fo + 1]
            mr = x[:, self.fr:self.fr + 1]
            a = self.pa(x.index_select(1, self.i_art))
            o = self.po(x.index_select(1, self.i_older)) * mo
            r = self.pr(x.index_select(1, self.i_recent)) * mr
            h = torch.cat([x.index_select(1, self.i_context), a, o, r, a * o, a * r], dim=1)
            return self.head(h)

    return IANet()


def n_params(net) -> int:
    return int(sum(p.numel() for p in net.parameters() if p.requires_grad))


def train_net(build, X, y, seed, epochs, lr, weight_decay, batch_size, threads, X_eval=None, record=(),
              sample_weight=None, class_weight=None):
    """Generic deterministic training loop. build(torch) -> nn.Module. Returns (net, {epoch: p_eval}, info)."""
    refuse_weights(sample_weight, class_weight)
    torch = _torch(threads)
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    net = build(torch)
    opt = torch.optim.Adam(net.parameters(), lr=float(lr), betas=(0.9, 0.999), eps=1e-8,
                           weight_decay=float(weight_decay))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    Xe = torch.from_numpy(np.ascontiguousarray(X_eval, dtype=np.float32)) if X_eval is not None else None
    rec = set(int(e) for e in record)
    out, train_loss = {}, {}
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen)
        total, nb = 0.0, 0
        for b in range(0, len(Xt), int(batch_size)):
            idx = perm[b:b + int(batch_size)]
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]).squeeze(1), yt[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        train_loss[epoch] = total / max(nb, 1)
        if epoch in rec and Xe is not None:
            net.eval()
            with torch.no_grad():
                out[epoch] = torch.sigmoid(net(Xe).squeeze(1)).numpy().astype(np.float64)
    return net, out, {"seconds": time.perf_counter() - t0, "params": n_params(net), "train_loss": train_loss}
