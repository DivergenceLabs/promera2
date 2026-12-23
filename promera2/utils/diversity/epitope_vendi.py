"""Epitope-diverse constrained top-k: the k-subset of designs with the highest mean score subject to an epitope Vendi floor.

Two modes. Given n designs with a scalar score q_i (higher is better; any monotone quality score, e.g. the mean four-critic ipTM) and
one epitope footprint F_i per design (a set of target residue labels), find

    S* = argmax_{|S| = k} mean_{i in S} q_i    subject to    Vendi_K(S) >= tau,

or, in the dual mode, the most diverse k-set whose mean score is at least a floor:

    S* = argmax_{|S| = k} Vendi_K(S)    subject to    mean_{i in S} q_i >= s_min,

with the overlap-coefficient kernel K_ij = |F_i & F_j| / min(|F_i|, |F_j|) (two empty footprints 1, empty vs non-empty 0) and
Vendi_K(S) = exp(H(eig(K_S / k))), the effective number of distinct epitopes in S (Friedman & Dieng 2023). A footprint nested
inside another counts as the same patch. Sweeping tau gives the Pareto frontier of mean score against diversity.

The footprint is the caller's nomination: one residue list per design, built upstream for the data source (contact definition,
threshold, surface restriction, reduction over critics or folds). This module makes none of those choices.

Search (heuristic; exact when the unconstrained top-k already satisfies the floor):
  1. start from the top-k by score, or from a warm-start set;
  2. repair: while Vendi < tau, apply the single swap (remove one of the most redundant members, add one of the least
     similar high-scoring non-members) with the best Vendi gain per unit of score lost;
  3. fallback if repair stalls: greedy by score with a cap on the maximum similarity to the set, loosening the cap 0.9 -> 0.2;
  4. improve: swap a member for a higher-scoring non-member whenever the set stays feasible, until no swap helps; per entering
     design only the 8 members ranked best by a second-order Taylor prediction of the post-swap Vendi are checked exactly.
`feasible = False` means the search found no set, not that none exists. The dual mode walks the diversity floor up from the
unconstrained top-k (coarse step 1, each rung warm-started from the last), stops at the first floor whose set falls below s_min
or is infeasible, then bisects between the last good floor and that one to a resolution of 0.01 Vendi; it returns the most
diverse set found with mean >= s_min (infeasible when even the unconstrained top-k is below s_min).

A nominated set is scored with score_set: k, mean / min / max score and Vendi_K, with no search.

Library:
    from .epitope_vendi import select_constrained_top_k, compute_top_k_pareto_frontier, score_set
    sel = select_constrained_top_k("designs.parquet", k=48, min_diversity=8.0)
    sel = select_constrained_top_k("designs.parquet", k=48, min_mean_score=0.92)     # dual mode
    frontier, sets = compute_top_k_pareto_frontier("designs.parquet", k=48)
    scored = score_set("designs.parquet", ["d17", "d42", "d108"])

CLI:
    python epitope_vendi.py select   designs.csv --k 48 --min-diversity 8 [--warm-start ids.json] [--out sel.json]
    python epitope_vendi.py select   designs.csv --k 48 --min-mean-score 0.92
    python epitope_vendi.py frontier designs.csv --k 48 [--step 1] [--max-diversity 48] [--out-prefix out/epitope_k48]
    python epitope_vendi.py score    designs.csv --ids ids.json [--out scored.json]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import builder as _b
from .builder import BuilderStrategy  # noqa: F401  (re-exported: the strategy type of every select / frontier call)

TOL = 1e-9
N_TRY = 8   # improve phase: members checked exactly per entering design

# ---------------------------------------------------------------------------------------------------------------- input

def read_table(designs) -> pd.DataFrame:
    """A DataFrame, or a path to .csv / .csv.gz / .parquet."""
    if isinstance(designs, pd.DataFrame):
        return designs
    path = Path(designs)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _as_list(value):
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return list(value)


def parse_footprints(column) -> list[frozenset]:
    """One footprint per design: a residue-label list, or its JSON string. Nested lists are rejected; reduce several footprints
    per design (critics, folds) to the one you mean upstream."""
    out = []
    for value in column:
        items = _as_list(value)
        if any(isinstance(x, (list, tuple, np.ndarray)) for x in items):
            raise ValueError("footprint must be one flat residue list per design; reduce per-critic footprints upstream")
        out.append(frozenset(items))
    return out


def load_designs(designs, id_col="design_id", score_col="score", footprint_col="footprint"):
    """(ids, scores, footprints) from a table; checks unique ids and finite scores."""
    df = read_table(designs)
    missing = [c for c in (id_col, score_col, footprint_col) if c not in df.columns]
    if missing:
        raise KeyError(f"missing columns {missing}; have {list(df.columns)}")
    ids = df[id_col].astype(str).to_numpy()
    if len(set(ids)) != len(ids):
        raise ValueError("design ids are not unique")
    scores = df[score_col].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    return ids, scores, parse_footprints(df[footprint_col])


def footprint_masks(footprints: list[frozenset]):
    """Boolean (n, L) masks over the union of residue labels, and the label order."""
    labels = sorted({r for f in footprints for r in f}, key=lambda x: (str(type(x)), x))
    where = {r: i for i, r in enumerate(labels)}
    masks = np.zeros((len(footprints), len(labels)), dtype=bool)
    for i, f in enumerate(footprints):
        masks[i, [where[r] for r in f]] = True
    return masks, labels

# ----------------------------------------------------------------------------------------------------- vendi utilities

def vendi(K: np.ndarray) -> float:
    """Vendi score exp(H(eig(K / n))) of a similarity matrix with unit diagonal: the effective number of distinct items."""
    n = len(K)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    lam = np.linalg.eigvalsh((K + K.T) / 2.0 / n)
    lam = lam[lam > 1e-12]
    lam = lam / lam.sum()
    return float(np.exp(-(lam * np.log(lam)).sum()))


def _vendi_batch(M: np.ndarray) -> np.ndarray:
    """Vendi of each matrix in a stack (m, k, k) with unit diagonal."""
    k = M.shape[-1]
    lam = np.linalg.eigvalsh(M / k)
    lam = np.where(lam > 1e-12, lam, 0.0)
    lam = lam / lam.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(lam > 0, lam * np.log(np.where(lam > 0, lam, 1.0)), 0.0)).sum(-1)
    return np.exp(ent)


def epitope_kernel(masks: np.ndarray) -> np.ndarray:
    """(n, n) overlap-coefficient kernel |A & B| / min(|A|, |B|) of boolean (n, L) footprints; two empty footprints 1, empty vs
    non-empty 0; unit diagonal."""
    M = masks.astype(np.float32)
    sizes = M.sum(1).astype(np.float64)
    inter = (M @ M.T).astype(np.float64)
    den = np.minimum(sizes[:, None], sizes[None, :])
    both_empty = (sizes[:, None] == 0) & (sizes[None, :] == 0)
    K = np.where(both_empty, 1.0, np.where(den > 0, inter / np.maximum(den, 1e-12), 0.0))
    np.fill_diagonal(K, 1.0)
    return np.clip(K, 0.0, 1.0)


# ------------------------------------------------------------------------------------------------------------- search

@dataclass
class Selection:
    ids: list                    # selected design ids, by descending score
    indices: list                # their row positions in the input table
    mean_score: float
    diversity: float             # Vendi (or coverage for surface_coverage) of the selected set
    feasible: bool               # False: the search found no set meeting the floor (not a proof that none exists)
    min_diversity: float         # the diversity floor the set was searched at
    k: int
    min_mean_score: float | None = None   # set in the dual mode (most diverse set with mean score >= this)
    n_swaps: int = 0
    n_eval: int = 0              # exact diversity evaluations
    seconds: float = 0.0
    swaps: list = field(default_factory=list, repr=False)   # (removed index, added index, diversity after); (-1, -1, v) = greedy restart
    cdr_vendi: float | None = None   # CDR Vendi of the set (when the designed CDRs are available)
    builder: str = "exact"           # BuilderStrategy label the set was built under

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("swaps")
        return d


class _Set:
    """Current k-set with its Gram matrix K[S][:, S] maintained incrementally."""

    def __init__(self, K, S):
        self.K = K
        self.S = list(S)
        self.KS = K[np.ix_(self.S, self.S)].copy()
        self.pos = {int(x): p for p, x in enumerate(self.S)}
        self._eig = None

    def swap_matrices(self, outs, j):
        k, m = len(self.S), len(outs)
        M = np.broadcast_to(self.KS, (m, k, k)).copy()
        rows = np.broadcast_to(self.K[j, self.S], (m, k)).copy()
        p = np.fromiter((self.pos[int(i)] for i in outs), int, m)
        rows[np.arange(m), p] = self.K[j, j]
        M[np.arange(m), p, :] = rows
        M[np.arange(m), :, p] = rows
        return M

    def apply(self, i, j):
        p = self.pos.pop(int(i))
        self.S[p] = int(j)
        self.pos[int(j)] = p
        row = self.K[j, self.S]
        self.KS[p, :] = row
        self.KS[:, p] = row
        self._eig = None

    def predict(self, outs, j):
        """Second-order Taylor estimate of the Vendi after each swap i -> j, from the eigenbasis of A = K_S / k (used only to
        rank candidates; accurate to ~0.1 Vendi at k = 96)."""
        k = len(self.S)
        if self._eig is None:
            lam, U = np.linalg.eigh(self.KS / k)
            lamc = np.clip(lam, 1e-6, None)
            ll = np.log(lamc)
            la, lb = lamc[:, None], lamc[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                G = np.where(np.abs(la - lb) > 1e-10, (ll[:, None] - ll[None, :]) / (la - lb), 1.0 / la)
            self._eig = (U, (U * ll) @ U.T, G, float(-(lamc * ll).sum()))
        U, L, G, H = self._eig
        p = np.fromiter((self.pos[int(i)] for i in outs), int, len(outs))
        d = (self.K[j, self.S][None, :] - self.KS[p, :]) / k
        d[np.arange(len(p)), p] = 0.0
        dH = -2.0 * (L[p, :] * d).sum(1)
        u, w = U[p, :], d @ U
        dH = dH - (np.einsum("ma,ab,mb->m", u * u, G, w * w) + np.einsum("ma,ab,mb->m", u * w, G, u * w))
        return np.exp(H + dH)


def search_vendi(score, K, k, tau, init=None, n_try=N_TRY, n_remove=4, n_add=40, n_screen=400, max_swaps=None, improve=True,
                 eps=1e-3, chunk=16):
    """Repair -> fallback -> improve local search on a precomputed kernel. Returns (indices, vendi, feasible, swaps, n_eval)."""
    q = np.asarray(score, float)
    n = len(q)
    if not 1 <= k <= n:
        raise ValueError(f"k={k} must be in [1, {n}]")
    K = np.asarray(K, np.float64)
    K = (K + K.T) * 0.5
    order = np.argsort(-q, kind="stable")
    S = list(order[:k]) if init is None else [int(x) for x in init]
    if len(S) != k or len(set(S)) != k:
        raise ValueError(f"warm start must name {k} distinct designs, got {len(set(S))}")
    inS = np.zeros(n, bool)
    inS[S] = True
    cur = _Set(K, S)
    v = float(_vendi_batch(cur.KS[None])[0]) if k > 1 else 1.0
    n_eval, swaps = 1, []
    max_swaps = max_swaps or 4 * k

    def try_swaps(outs, j):
        nonlocal n_eval
        if len(outs) == 0:
            return np.empty(0)
        n_eval += len(outs)
        return _vendi_batch(cur.swap_matrices(outs, j))

    # repair
    while v < tau - TOL and len(swaps) < max_swaps and k > 1:
        Sarr = np.array(cur.S)
        redund = cur.KS.sum(1) - 1.0
        rem = Sarr[np.lexsort((q[Sarr], -redund))][:n_remove]
        best = None
        for width, screen in ((n_add, n_screen), (4 * n_add, None)):
            pool = order[~inS[order]][:screen]
            if len(pool) == 0:
                break
            add = pool[np.argsort(K[np.ix_(pool, Sarr)].max(1), kind="stable")[:width]]
            for j in add:
                for i, v2 in zip(rem, try_swaps(rem, j)):
                    gain = v2 - v
                    if gain <= 0:
                        continue
                    loss = q[i] - q[j]
                    ratio = np.inf if loss <= 0 else gain / max(loss, eps)
                    if best is None or ratio > best[0]:
                        best = (ratio, i, j, v2)
                if best is not None and best[0] == np.inf:
                    break
            if best is not None or screen is None or len(pool) >= (~inS).sum():
                break
        if best is None:
            break
        _, i, j, v2 = best
        cur.apply(i, j)
        inS[i], inS[j] = False, True
        v = float(v2)
        swaps.append((int(i), int(j), v))
    feasible = v >= tau - TOL
    # fallback: score-ordered greedy with a similarity cap
    if not feasible:
        for cap in (0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2):
            T = []
            for j in order:
                if not T or K[j, T].max() <= cap:
                    T.append(int(j))
                    if len(T) == k:
                        break
            if len(T) < k:
                break
            vT = vendi(K[np.ix_(T, T)])
            n_eval += 1
            if vT >= tau - TOL:
                cur = _Set(K, T)
                inS[:] = False
                inS[T] = True
                v, feasible = float(vT), True
                swaps.append((-1, -1, v))
                break
    # improve
    if feasible and improve:
        changed = True
        while changed and len(swaps) < max_swaps:
            changed = False
            Sarr = np.array(cur.S)
            low = Sarr[np.argsort(q[Sarr])]
            for j in order[~inS[order]]:
                if q[j] <= q[low[0]]:
                    break
                cands = [i for i in low if q[i] < q[j]]
                if n_try is not None and len(cands) > n_try:
                    keep = sorted(np.argsort(-cur.predict(cands, j), kind="stable")[:n_try].tolist())
                    cands = [cands[r] for r in keep]
                for c0 in range(0, len(cands), chunk):
                    sub = cands[c0:c0 + chunk]
                    v2s = try_swaps(sub, j)
                    ok = np.flatnonzero(v2s >= tau - TOL)
                    if len(ok):
                        i = sub[int(ok[0])]
                        cur.apply(i, j)
                        inS[i], inS[j] = False, True
                        v = float(v2s[ok[0]])
                        swaps.append((int(i), int(j), v))
                        changed = True
                        break
                if changed:
                    break
    Sarr = np.array(cur.S)
    Sarr = Sarr[np.argsort(-q[Sarr], kind="stable")]
    return Sarr, float(v), bool(feasible), swaps, n_eval


def _indices(ids, wanted, what="warm-start"):
    """Row positions of `wanted` ids; unknown or repeated ids raise."""
    where = {x: i for i, x in enumerate(ids)}
    wanted = [str(x) for x in wanted]
    missing = [x for x in wanted if x not in where]
    if missing:
        raise KeyError(f"{what} ids not in the table: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    if len(set(wanted)) != len(wanted):
        raise ValueError(f"{what} ids are not unique")
    return [where[x] for x in wanted]


def _prepare(designs, id_col, score_col, footprint_col):
    ids, scores, footprints = load_designs(designs, id_col, score_col, footprint_col)
    masks, _ = footprint_masks(footprints)
    return ids, scores, epitope_kernel(masks)


def _builder(designs, k, strategy, id_col, score_col, footprint_col, cdr_kw):
    """A Builder for a non-legacy strategy on the overlap kernel."""
    table = read_table(designs)
    ids, scores, footprints = load_designs(table, id_col, score_col, footprint_col)
    K = epitope_kernel(footprint_masks(footprints)[0]).astype(np.float64)
    cdrs = _b.load_cdrs(table, ids, id_col=id_col, required=strategy.needs_cdrs, **cdr_kw)
    sub = lambda keep: K[np.ix_(keep, keep)]
    return _b.Builder(ids, scores, k, strategy, cdrs=cdrs, novelty=sub, make_model=lambda keep: _b.VendiModel(sub(keep)),
                      exact_search=lambda keep: (lambda tau, init: search_vendi(scores[keep], sub(keep), k, tau, init=init)))


def _builder_select(b, k):
    """select(tau, warm_ids) -> Selection under a Builder (shared by both modules)."""
    def select(tau, warm):
        t0 = time.time()
        ids, idx, mean, v, feasible, swaps, n_eval, cv = _b.run_select(b, float(tau), warm)
        return Selection(ids=ids, indices=idx, mean_score=mean, diversity=v, feasible=feasible, min_diversity=float(tau), k=int(k),
                         n_swaps=len(swaps), n_eval=n_eval, seconds=time.time() - t0, swaps=swaps, cdr_vendi=cv,
                         builder=b.strategy.label)
    return select


def most_diverse_at_score(select, top_k_mean: float, min_mean_score: float, start: float, step: float, resolution: float,
                          max_value: float) -> Selection:
    """Dual mode on top of a floor-constrained selector. `select(tau, warm_ids)` returns the best set with diversity >= tau.
    Walks tau up from `start` by `step` (warm-started) until a set is infeasible or its mean < min_mean_score, bisects between
    the last good and first bad floor to `resolution`, and returns the most diverse good set. Shared by both modules."""
    t0 = time.time()
    good = select(start, None)
    if top_k_mean < min_mean_score - TOL or not good.feasible:
        good.feasible = False
    else:
        lo, hi, prev = start, None, good
        tau = start + step
        while tau <= max_value + 1e-9:
            s = select(tau, prev.ids)
            if s.feasible and s.mean_score >= min_mean_score - TOL:
                good = s if s.diversity > good.diversity else good
                lo, prev = tau, s
                tau += step
            else:
                hi = tau
                break
        while hi is not None and hi - lo > resolution:
            mid = (lo + hi) / 2
            s = select(mid, prev.ids)
            if s.feasible and s.mean_score >= min_mean_score - TOL:
                good = s if s.diversity > good.diversity else good
                lo, prev = mid, s
            else:
                hi = mid
    good.min_mean_score = float(min_mean_score)
    good.seconds = time.time() - t0
    return good


def _check_mode(min_diversity, min_mean_score):
    if (min_diversity is None) == (min_mean_score is None):
        raise ValueError("give exactly one of min_diversity (max mean score) and min_mean_score (max diversity)")


def select_constrained_top_k(designs, k: int, min_diversity: float | None = None, warm_start=None, *,
                             min_mean_score: float | None = None, id_col: str = "design_id", score_col: str = "score",
                             footprint_col: str = "footprint", builder_strategy: BuilderStrategy | None = None,
                             cdr_col: str = "cdrs", design_json_col: str = "design_json", design_root=None,
                             _prepared=None) -> Selection:
    """Either the highest-mean-score k designs whose epitope Vendi (overlap kernel) is >= min_diversity, or (dual mode,
    min_mean_score given instead) the most diverse k designs whose mean score is >= min_mean_score.

    designs: DataFrame or .csv/.parquet path with `id_col`, `score_col` (higher is better) and `footprint_col` (one residue list
    per design; JSON strings accepted). warm_start: k design ids to start from (e.g. the solution at a neighboring floor, or on
    a sub-pool); in the dual mode it seeds nothing (the walk starts from the top-k). builder_strategy: how the set is built
    (builder.py); default BuilderStrategy() = CDR pre-cluster 0.4 + pair swaps, which needs a `cdr_col` column or `design_json_col`
    paths (relative to design_root); BuilderStrategy.legacy() = exact swaps, no pre-cluster."""
    _check_mode(min_diversity, min_mean_score)
    strategy = BuilderStrategy() if builder_strategy is None else builder_strategy
    if not strategy.is_legacy:
        b = _builder(designs, k, strategy, id_col, score_col, footprint_col,
                     dict(cdr_col=cdr_col, design_json_col=design_json_col, design_root=design_root))
        select = _builder_select(b, k)
        if min_mean_score is None:
            return select(min_diversity, warm_start)
        top = float(np.sort(b.sub)[-k:].mean())
        return most_diverse_at_score(select, top, float(min_mean_score), start=1.0, step=1.0, resolution=0.01, max_value=float(k))
    prepared = _prepared or _prepare(designs, id_col, score_col, footprint_col)
    ids, scores, K = prepared

    def select(tau, warm):
        t0 = time.time()
        init = _indices(ids, warm) if warm is not None else None
        idx, v, feasible, swaps, n_eval = search_vendi(scores, K, k, float(tau), init=init)
        return Selection(ids=ids[idx].tolist(), indices=idx.tolist(), mean_score=float(scores[idx].mean()), diversity=v,
                         feasible=feasible, min_diversity=float(tau), k=int(k), n_swaps=len(swaps), n_eval=n_eval,
                         seconds=time.time() - t0, swaps=swaps)

    if min_mean_score is None:
        return select(min_diversity, warm_start)
    top = float(np.sort(scores)[-k:].mean())
    return most_diverse_at_score(select, top, float(min_mean_score), start=1.0, step=1.0, resolution=0.01, max_value=float(k))


def ladder(step: float, max_value: float, floor: float | None) -> list[float]:
    """Diversity floors swept by the frontier: `floor` (the unconstrained point) then step, 2 step, ... up to max_value."""
    taus = [] if floor is None else [float(floor)]
    taus += [round(float(t), 10) for t in np.arange(step, max_value + 1e-9, step)]
    return sorted(set(taus))


def compute_top_k_pareto_frontier(designs, k: int, *, step: float = 1.0, max_diversity: float | None = None,
                                  warm_start_sets: dict | None = None, stop_after: int = 2, id_col: str = "design_id",
                                  score_col: str = "score", footprint_col: str = "footprint",
                                  builder_strategy: BuilderStrategy | None = None, cdr_col: str = "cdrs",
                                  design_json_col: str = "design_json", design_root=None):
    """The whole ladder: for tau = 1 (unconstrained), step, 2 step, ... <= max_diversity (default k), the best k-set with
    Vendi >= tau. Each rung warm-starts from the previous feasible rung; the ladder stops after `stop_after` consecutive
    infeasible rungs (the ceiling). warm_start_sets: {tau: [ids]} from a ladder on a sub-pool (e.g. fewer design hours); a
    rung uses it when every id is present, which makes the super-pool's frontier >= the sub-pool's at that rung.

    builder_strategy (builder.py): default BuilderStrategy() = CDR pre-cluster 0.4 + pair swaps (needs a `cdr_col` column or
    `design_json_col` paths); BuilderStrategy.legacy() = exact swaps, no pre-cluster. Under a non-legacy strategy a warm-start
    set's non-leader members are replaced by their cluster leaders, and the frame gains `cdr_vendi`.

    Returns (frontier DataFrame: tau, k, mean_score, diversity, feasible, n_swaps, n_eval, seconds, warm_start[, cdr_vendi];
             attrs["builder"] = strategy, pool sizes and CPU time; sets: {tau: [ids by descending score]})."""
    strategy = BuilderStrategy() if builder_strategy is None else builder_strategy
    if not strategy.is_legacy:
        b = _builder(designs, k, strategy, id_col, score_col, footprint_col,
                     dict(cdr_col=cdr_col, design_json_col=design_json_col, design_root=design_root))
        rows, sets = _b.run_frontier(b, ladder(step, float(max_diversity or k), 1.0), warm_start_sets, stop_after)
        fr = pd.DataFrame(rows); fr.attrs["builder"] = b.info()
        return fr, sets
    prepared = _prepare(designs, id_col, score_col, footprint_col)
    ids = prepared[0]
    present = set(ids.tolist())
    base = {float(t): v for t, v in (warm_start_sets or {}).items()}
    rows, sets, prev, fails = [], {}, None, 0
    for tau in ladder(step, float(max_diversity or k), 1.0):
        if fails >= stop_after:
            break
        init, source = prev, ("previous_rung" if prev is not None else "top_k")
        if tau in base and all(str(x) in present for x in base[tau]):
            init, source = list(base[tau]), "warm_start_sets"
        sel = select_constrained_top_k(None, k, tau, init, _prepared=prepared, builder_strategy=BuilderStrategy.legacy())
        if sel.feasible:
            prev, fails = sel.ids, 0
        else:
            fails += 1
        rows.append(dict(tau=tau, k=k, mean_score=sel.mean_score, diversity=sel.diversity, feasible=sel.feasible,
                         n_swaps=sel.n_swaps, n_eval=sel.n_eval, seconds=sel.seconds, warm_start=source))
        sets[tau] = sel.ids
    fr = pd.DataFrame(rows); fr.attrs["builder"] = {"strategy": strategy.to_dict(), "n_pool": int(len(ids))}
    if isinstance(designs, (pd.DataFrame, str, Path)):
        fr = _b.add_cdr_vendi(fr, sets, read_table(designs), id_col=id_col, cdr_col=cdr_col, design_json_col=design_json_col,
                              design_root=design_root)
    return fr, sets

# ------------------------------------------------------------------------------------------------------- fixed sets

@dataclass
class SetScore:
    ids: list                    # the nominated ids, in the order given
    indices: list                # their row positions in the input table
    k: int
    mean_score: float
    min_score: float
    max_score: float
    diversity: float             # Vendi (or coverage for surface_coverage) of the set, as Selection.diversity

    def to_dict(self) -> dict:
        return asdict(self)


def set_score(ids, scores, set_ids, diversity) -> SetScore:
    """SetScore of the nominated `set_ids` (validated); `diversity(idx)` gives the set's diversity from row positions."""
    idx = _indices(ids, set_ids, "set")
    if not idx:
        raise ValueError("the set is empty")
    q = scores[idx]
    return SetScore(ids=ids[idx].tolist(), indices=idx, k=len(idx), mean_score=float(q.mean()), min_score=float(q.min()),
                    max_score=float(q.max()), diversity=float(diversity(idx)))


def score_set(designs, ids, *, id_col: str = "design_id", score_col: str = "score",
              footprint_col: str = "footprint") -> SetScore:
    """Score a nominated set of design ids (no search): k, mean / min / max score and the set's epitope Vendi (overlap kernel),
    on the same footing as a Selection. Unknown, repeated or no ids raise."""
    all_ids, scores, footprints = load_designs(designs, id_col, score_col, footprint_col)
    return set_score(all_ids, scores, ids,
                     lambda idx: vendi(epitope_kernel(footprint_masks([footprints[i] for i in idx])[0])))


def _read_ids(path):
    """A JSON list of ids, or a JSON object with an `ids` list (e.g. a `select --out` file)."""
    ids = json.load(open(path))
    return ids["ids"] if isinstance(ids, dict) else ids

# ---------------------------------------------------------------------------------------------------------------- CLI

def _cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "frontier", "score"):
        p = sub.add_parser(name)
        p.add_argument("designs")
        if name != "score":
            p.add_argument("--k", type=int, required=True)
        p.add_argument("--id-col", default="design_id")
        p.add_argument("--score-col", default="score")
        p.add_argument("--footprint-col", default="footprint")
    s = sub.choices["select"]
    mode = s.add_mutually_exclusive_group(required=True)
    mode.add_argument("--min-diversity", type=float, help="maximize mean score subject to Vendi >= this")
    mode.add_argument("--min-mean-score", type=float, help="maximize Vendi subject to mean score >= this")
    s.add_argument("--warm-start", help="JSON file with a list of k design ids")
    s.add_argument("--out", help="write the selection as JSON")
    _b.add_strategy_args(s)
    f = sub.choices["frontier"]
    f.add_argument("--step", type=float, default=1.0)
    f.add_argument("--max-diversity", type=float)
    f.add_argument("--warm-start-sets", help="JSON {tau: [ids]} from a sub-pool ladder")
    f.add_argument("--out-prefix", help="write <prefix>_frontier.csv, <prefix>_sets.json and <prefix>_builder.json")
    _b.add_strategy_args(f)
    c = sub.choices["score"]
    c.add_argument("--ids", required=True, help="JSON file: a list of design ids, or a `select --out` file")
    c.add_argument("--out", help="write the scores as JSON")
    a = ap.parse_args(argv)
    cols = dict(id_col=a.id_col, score_col=a.score_col, footprint_col=a.footprint_col)
    if a.cmd in ("select", "score"):
        if a.cmd == "select":
            warm = json.load(open(a.warm_start)) if a.warm_start else None
            res = select_constrained_top_k(a.designs, a.k, a.min_diversity, warm, min_mean_score=a.min_mean_score, **cols,
                                           builder_strategy=_b.strategy_from_args(a), **_b.cdr_kwargs(a))
        else:
            res = score_set(a.designs, _read_ids(a.ids), **cols)
        print(json.dumps({x: y for x, y in res.to_dict().items() if x not in ("ids", "indices")}))
        if a.out:
            json.dump(res.to_dict(), open(a.out, "w"), indent=1)
    else:
        base = json.load(open(a.warm_start_sets)) if a.warm_start_sets else None
        fr, sets = compute_top_k_pareto_frontier(a.designs, a.k, step=a.step, max_diversity=a.max_diversity,
                                                 warm_start_sets=base, **cols, builder_strategy=_b.strategy_from_args(a),
                                                 **_b.cdr_kwargs(a))
        print(json.dumps(fr.attrs.get("builder", {})))
        print(fr.to_string(index=False))
        if a.out_prefix:
            Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
            fr.to_csv(f"{a.out_prefix}_frontier.csv", index=False)
            json.dump({f"{t:g}": v for t, v in sets.items()}, open(f"{a.out_prefix}_sets.json", "w"))
            json.dump(fr.attrs.get("builder", {}), open(f"{a.out_prefix}_builder.json", "w"), indent=1)


if __name__ == "__main__":
    _cli()
