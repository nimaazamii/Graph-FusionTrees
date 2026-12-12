"""Heterogeneous sample - motif - Q-pattern graph without label nodes."""
from __future__ import annotations

import numpy as np
import torch

from .data import N_MOTIFS, TOP_K

N_Q = 24                                                      # 4! orderings of the NMF components
_QPERM = {p: i for i, p in enumerate(__import__("itertools").permutations([1, 2, 3, 4]))}


def build_graph(rank: np.ndarray, q: np.ndarray, fit_rows: np.ndarray,
                pmi: bool = True, idf: bool = True, qnodes: bool = True) -> dict:
    """Normalised adjacency blocks of ``A_hat = D^-1/2 (A + I) D^-1/2`` for the node set
    ``[samples | 256 motifs | 24 Q-patterns]``.

    IDF and PMI statistics are estimated from ``fit_rows`` only and use no label.  The switches ``pmi``,
    ``idf`` and ``qnodes`` remove one edge family for the ablation study.
    """
    n, v = len(rank), N_MOTIFS + N_Q
    present = (rank > 0).astype(np.float32)
    df, n_fit = present[fit_rows].sum(0), len(fit_rows)
    idf_w = np.log((1 + n_fit) / (1 + df)) + 1.0
    if not idf:
        idf_w = np.ones_like(idf_w)
    a_sv = np.zeros((n, v), np.float32)
    a_sv[:, :N_MOTIFS] = rank / float(TOP_K) * idf_w[None, :]            # sample-motif: rank score x IDF
    qid = np.array([_QPERM[tuple(int(t) for t in r)] for r in q])
    if qnodes:
        a_sv[np.arange(n), N_MOTIFS + qid] = 1.0                           # sample-Q-pattern membership
    b = present[fit_rows]
    co = b.T @ b
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi_m = np.log((co / n_fit) / (np.outer(df, df) / (n_fit * n_fit)))
    pmi_m = np.where(np.isfinite(pmi_m) & (pmi_m > 0), pmi_m, 0).astype(np.float32)
    np.fill_diagonal(pmi_m, 0)
    if not pmi:
        pmi_m = np.zeros_like(pmi_m)
    a_vv = np.zeros((v, v), np.float32)
    a_vv[:N_MOTIFS, :N_MOTIFS] = pmi_m                                     # motif-motif: positive PMI
    d_s = a_sv.sum(1) + 1.0
    d_v = a_sv.sum(0) + a_vv.sum(1) + 1.0
    a_sv_n = a_sv / np.sqrt(d_s[:, None] * d_v[None, :])
    a_vv_n = a_vv / np.sqrt(d_v[:, None] * d_v[None, :]) + np.diag(1.0 / d_v).astype(np.float32)
    return dict(Asv=torch.from_numpy(a_sv_n), Avv=torch.from_numpy(a_vv_n.astype(np.float32)),
                self_s=torch.from_numpy((1.0 / d_s).astype(np.float32)))
