"""FusionNet: feed-forward branch, graph-convolution branch and adaptive gated fusion."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionNet(nn.Module):
    """Two parallel encoders (DNN and two-layer GCN) fused by a learned per-dimension gate.

    ``d`` is the embedding width ``d_z``, ``p`` the dropout rate and ``hidden`` the first DNN layer width ``d_h``.
    ``fixed_gate`` (0 = graph only, 1 = DNN only) disables the gate for the ablation study.
    """

    def __init__(self, in_dim: int, graph: dict, d: int = 64, p: float = 0.2, hidden: int = 256,
                 fixed_gate: Optional[float] = None):
        super().__init__()
        self.G, self.fixed_gate = graph, fixed_gate
        v = graph["Avv"].shape[0]
        self.dnn = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden, d), nn.LayerNorm(d), nn.GELU())
        self.proj = nn.Linear(in_dim, d)
        self.vemb = nn.Parameter(torch.randn(v, d) * 0.02)
        self.W1, self.W2 = nn.Linear(d, d), nn.Linear(d, d)
        self.ln1, self.ln2, self.lnv = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.gate, self.lnz, self.drop = nn.Linear(2 * d, d), nn.LayerNorm(d), nn.Dropout(p)
        self.head_fused, self.head_dnn, self.head_gcn = nn.Linear(d, 2), nn.Linear(d, 2), nn.Linear(d, 2)

    @torch.no_grad()
    def vocab_state(self, x: torch.Tensor) -> torch.Tensor:
        """First-layer state of the motif and Q-pattern nodes; aggregates all samples, recomputed every epoch."""
        self.eval()
        h0 = torch.cat([F.gelu(self.proj(x[i:i + 20000])) for i in range(0, len(x), 20000)])
        z = self.G["Asv"].t() @ h0 + self.G["Avv"] @ self.vemb
        return F.relu(self.lnv(self.W1(z)))

    def forward(self, xb: torch.Tensor, rows: torch.Tensor, h1v: torch.Tensor):
        a_sv, self_s = self.G["Asv"][rows], self.G["self_s"][rows, None]
        h0 = F.gelu(self.proj(xb))
        h1 = F.relu(self.ln1(self.W1(self.drop(self_s * h0 + a_sv @ self.vemb))))
        hg = self.ln2(self.W2(self.drop(self_s * h1 + a_sv @ h1v)))
        hd = self.dnn(xb)
        a = torch.sigmoid(self.gate(torch.cat([hd, hg], 1)))
        if self.fixed_gate is not None:
            a = torch.full_like(a, float(self.fixed_gate))
        z = self.lnz(a * hd + (1 - a) * hg)
        return self.head_fused(z), self.head_dnn(hd), self.head_gcn(hg), z, a


def logit(o: torch.Tensor) -> torch.Tensor:
    """Log-odds of the cancer class from two-class logits."""
    return o[:, 1] - o[:, 0]


def _eval(net: FusionNet, x, rows, h1v, bs: int = 8192):
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            r = rows[i:i + bs]
            outs.append(net(x[r], r, h1v))
    return [torch.cat([o[k] for o in outs]) for k in range(5)]


def train_net(x, y, graph, tr_rows, va_rows, seed: int, hp: dict, epochs: int = 30, patience: int = 5,
              fixed_gate: Optional[float] = None, record: bool = False):
    """Train one network with early stopping on the validation cross-entropy and restore the best state.

    ``hp`` keys: ``lr``, ``wd``, ``p``, ``d``, ``aux`` (auxiliary loss weight), ``bs`` and optionally ``hidden``.
    With ``record`` the per-epoch training/validation loss and accuracy are returned as well.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = FusionNet(x.shape[1], graph, d=int(hp["d"]), p=float(hp["p"]), hidden=int(hp.get("hidden", 256)),
                    fixed_gate=fixed_gate)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    yt = torch.from_numpy(y).long()
    tr_t, va_t = torch.from_numpy(tr_rows), torch.from_numpy(va_rows)
    sub = torch.from_numpy(rng.choice(tr_rows, min(20000, len(tr_rows)), replace=False))
    best, bad, state, hist, t0 = 1e9, 0, None, [], time.time()
    bs = int(hp["bs"])
    for ep in range(epochs):
        h1v = net.vocab_state(x)
        net.train()
        perm = tr_t[torch.from_numpy(rng.permutation(len(tr_rows)))]
        for i in range(0, len(perm), bs):
            r = perm[i:i + bs]
            of, od, og, _, _ = net(x[r], r, h1v)
            loss = F.cross_entropy(of, yt[r]) + hp["aux"] * (F.cross_entropy(od, yt[r]) + F.cross_entropy(og, yt[r]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        h1v = net.vocab_state(x)
        of = _eval(net, x, va_t, h1v)[0]
        vl = F.cross_entropy(of, yt[va_t]).item()
        if record:
            ot = _eval(net, x, sub, h1v)[0]
            hist.append(dict(epoch=ep + 1, train_loss=F.cross_entropy(ot, yt[sub]).item(), val_loss=vl,
                             train_acc=(ot.argmax(1) == yt[sub]).float().mean().item(),
                             val_acc=(of.argmax(1) == yt[va_t]).float().mean().item()))
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return (net, best, hist) if record else (net, best)


def predict_meta(net: FusionNet, x, rows: np.ndarray) -> np.ndarray:
    """Four meta-features per row: log-odds of the DNN, GCN and fused heads and the mean gate value."""
    h1v = net.vocab_state(x)
    of, od, og, _, a = _eval(net, x, torch.from_numpy(rows), h1v)
    return torch.stack([logit(od), logit(og), logit(of), a.mean(1)], 1).numpy()
