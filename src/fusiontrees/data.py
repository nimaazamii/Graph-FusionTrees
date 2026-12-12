"""Loading, feature construction and patient-grouped splitting of cfDNA end-motif data."""
from __future__ import annotations

import gzip
import itertools
import json
import re
from typing import Dict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

N_MOTIFS = 256                      # 4**4 four-nucleotide end motifs
TOP_K = 64                          # ranked motifs stored per sample in the source files
MOTIFS = ["".join(p) for p in itertools.product("ACGT", repeat=4)]
_MOTIF_INDEX = {m: i for i, m in enumerate(MOTIFS)}
_SENTENCE = re.compile(
    r"^End-motif sentence: (.*?)\. Fragmentation profile: (.*?)\. Motif diversity score: ([\d.eE+-]+?)\.?$")


def load_json(path: str) -> Dict[str, np.ndarray]:
    """Read one ``*.json.gz`` file and return the arrays used by the pipeline.

    Returned keys: ``rank`` (n x 256 rank scores ``k + 1 - rank``), ``q`` (n x 4 order of the NMF
    components), ``div`` (motif diversity score), ``y`` (0 = control, 1 = cancer), ``pat`` (patient
    identifier) and ``ds`` (assay / dataset name without the ``.csv`` suffix).
    """
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = json.load(fh)
    rank, q, div, y, pat, ds = [], [], [], [], [], []
    for r in rows:
        m = _SENTENCE.match(str(r.get("input", "")))
        if m is None or "is_cancer" not in r:        # generic instruction rows carry no sample
            continue
        v = np.zeros(N_MOTIFS, np.float32)
        for i, motif in enumerate(m.group(1).split()):
            v[_MOTIF_INDEX[motif]] = TOP_K - i
        rank.append(v)
        q.append([int(s[1]) for s in re.findall(r"Q[1-4]", m.group(2))])
        div.append(float(m.group(3)))
        y.append(int(r["is_cancer"]))
        pat.append(str(r["patient_barcode"]))
        ds.append(re.sub(r"\.csv$", "", str(r["dataset"])))
    return dict(rank=np.array(rank), q=np.array(q, np.int8), div=np.array(div, np.float32),
                y=np.array(y), pat=np.array(pat), ds=np.array(ds))


def concat(*parts: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def build_features(d: Dict[str, np.ndarray]) -> np.ndarray:
    """Sample representation (before the assay indicator): ``M`` rank scores, 1 diversity score and
    ``d_q = 15`` Q-pattern features (4 slot ranks, 4 position ranks, 6 pairwise orders, 1 permutation id)."""
    rank, q, div = d["rank"], d["q"].astype(np.float32), d["div"][:, None]
    pos = np.zeros((len(q), 4), np.float32)
    for j in range(4):
        pos[np.arange(len(q)), q[:, j].astype(int) - 1] = j
    pair = np.stack([pos[:, i] < pos[:, j] for i, j in itertools.combinations(range(4), 2)], 1).astype(np.float32)
    qid = (q[:, 0] * 1000 + q[:, 1] * 100 + q[:, 2] * 10 + q[:, 3])[:, None]
    return np.hstack([rank, div, q, pos, pair, qid]).astype(np.float32)


def restrict_top_k(X: np.ndarray, rank: np.ndarray, k: int):
    """Keep only the ``k`` highest-ranked motifs of every sample (``k`` <= 64)."""
    if k >= TOP_K:
        return X, rank
    X = X.copy()
    X[:, :N_MOTIFS] = np.where(X[:, :N_MOTIFS] > TOP_K - k, X[:, :N_MOTIFS], 0)
    return X, np.where(rank > TOP_K - k, rank, 0)


def patient_groups(d: Dict[str, np.ndarray]) -> np.ndarray:
    """Group id per sample. Patients whose samples are exact duplicates of each other (same rank vector and
    Q-pattern) are merged into one group so that no duplicated profile can cross a split boundary."""
    pats = d["pat"]
    parent = {p: p for p in set(pats)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    keys = zip([r.tobytes() for r in d["rank"]], [q.tobytes() for q in d["q"]])
    for k, p in zip(keys, pats):
        if k in first:
            ra, rb = find(first[k]), find(p)
            if ra != rb:
                parent[rb] = ra
        else:
            first[k] = p
    return np.array([find(p) for p in pats])


def stratum(d: Dict[str, np.ndarray]) -> np.ndarray:
    """Stratification label: assay and class."""
    return np.array([f"{a}|{b}" for a, b in zip(d["ds"], d["y"])])


def patient_split(d: Dict[str, np.ndarray], seed: int = 42):
    """Patient-grouped 70 / 15 / 15 split stratified by assay and class.

    Returns sorted index arrays ``(train, validation, test)``. Every patient belongs to exactly one part.
    """
    n, group, strat = len(d["y"]), patient_groups(d), stratum(d)
    rest, test = next(iter(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(np.arange(n), strat, group)))
    tr, va = next(iter(StratifiedGroupKFold(6, shuffle=True, random_state=seed + 1).split(rest, strat[rest], group[rest])))
    train, val, test = np.sort(rest[tr]), np.sort(rest[va]), np.sort(test)
    pats = d["pat"]
    assert not (set(pats[train]) & set(pats[val]) or set(pats[train]) & set(pats[test]) or set(pats[val]) & set(pats[test])), \
        "patient leakage between partitions"
    return train, val, test
