"""Ladder / selection builder strategies, shared by epitope_vendi and surface_coverage.

Every set this package builds is described by three choices, carried by a BuilderStrategy:

  1. pre-cluster    greedy leader clustering by score on the designed CDRs: a design joins the first better-scoring leader within
                    boundary-constrained normalized Levenshtein distance `precluster_max_distance` (sum of the independent
                    per-CDR edit distances / sum of the per-CDR longer lengths), else leads its own cluster. Only leaders stay in the pool, so every pair in every
                    selected set is more than that distance apart in CDR sequence: a hard sequence-diversity floor.
  2. swap heuristic how the local search ranks candidate swaps.
                    exact: the module's own search (search_vendi / search_coverage).
                    pair:  every (member out, non-member in) swap is ranked in one array operation on the order-2 version of the
                    diversity metric, whose change under a swap is one row of a pairwise kernel; the order-1 metric (the one
                    reported and constrained) is computed exactly on the move applied (repair) or on the TOP_CHECK best-ranked
                    candidates (improve). Order-2 Vendi = k^2 / sum_ij K_ij^2; order-2 coverage = (sum_r c_r)^2 / sum_r c_r^2,
                    with sum_r c_r^2 = sum_ij |F_i & F_j|. A frontier rung whose floor the previous rung already meets reuses
                    that set (the search from it could only check a subset of the swaps the previous rung's improve rejected).
  3. CDR-max        after the search, each distinct feasible set is replaced by the set with the highest CDR Vendi (kernel
                    1 - normalized Levenshtein) among sets that keep the diversity floor and a mean score of at least the set's
                    mean - cdr_max_delta, by swaps within the (pre-clustered) pool. exact: exact Vendi of both kernels per
                    candidate, entrants from the 2,500 best scorers ranked by similarity to the set, widening batches;
                    pair: order-2 CDR Vendi objective, candidates pre-ranked by the order-2 diversity metric, exact
                    order-1 checks on the best-ranked swaps.

BuilderStrategy() is the default: pre-cluster at distance 0.4, pair swaps, no CDR-max. BuilderStrategy.legacy() (no
pre-clustering, exact swaps, no CDR-max) is the module's own search on the whole pool. Pre-clustering and CDR-max need the
designed CDRs (a `cdrs` column of JSON arrays, or `design_json` paths to records with `sequence` and `binder_prompt`) and
rapidfuzz. CDR boundaries are mandatory: an undelimited `cdrs` string is rejected because edit alignment must never
cross from one loop into another.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd

TOP_CHECK = 32
TOL = 1e-9


@dataclass(frozen=True)
class BuilderStrategy:
    """How sets are built. Default: pre-cluster at CDR distance 0.4, pair swaps, no CDR-max."""
    precluster: bool = True
    precluster_max_distance: float = 0.4          # normalized CDR Levenshtein distance; <= this joins a better leader's cluster
    swap_heuristic: Literal["exact", "pair"] = "pair"
    cdr_max: bool = False
    cdr_max_delta: float = 0.005                  # CDR-max keeps mean score >= the set's mean - delta

    def __post_init__(self):
        if self.swap_heuristic not in ("exact", "pair"):
            raise ValueError(f"swap_heuristic must be 'exact' or 'pair', got {self.swap_heuristic!r}")
        if not 0.0 <= self.precluster_max_distance < 1.0:
            raise ValueError("precluster_max_distance must be in [0, 1)")
        if self.cdr_max_delta < 0:
            raise ValueError("cdr_max_delta must be >= 0")

    @classmethod
    def legacy(cls) -> "BuilderStrategy":
        """No pre-clustering, exact swaps, no CDR-max."""
        return cls(precluster=False, swap_heuristic="exact", cdr_max=False)

    @property
    def is_legacy(self) -> bool:
        return not self.precluster and self.swap_heuristic == "exact" and not self.cdr_max

    @property
    def needs_cdrs(self) -> bool:
        return self.precluster or self.cdr_max

    @property
    def label(self) -> str:
        s = (f"cluster{self.precluster_max_distance:g}+" if self.precluster else "") + self.swap_heuristic
        return s + (f"+cdrmax{self.cdr_max_delta:g}" if self.cdr_max else "")

    def to_dict(self) -> dict:
        return {**asdict(self), "label": self.label}


# --------------------------------------------------------------------------------------------------------------------- CLI
def add_strategy_args(p):
    d = BuilderStrategy()
    g = p.add_argument_group("builder strategy (default: CDR pre-cluster at distance 0.4, pair swaps, no CDR-max)")
    g.add_argument("--precluster", dest="precluster", action="store_true", default=d.precluster)
    g.add_argument("--no-precluster", dest="precluster", action="store_false")
    g.add_argument("--precluster-max-distance", type=float, default=d.precluster_max_distance)
    g.add_argument("--swap-heuristic", choices=("exact", "pair"), default=d.swap_heuristic)
    g.add_argument("--cdr-max", dest="cdr_max", action="store_true", default=d.cdr_max)
    g.add_argument("--no-cdr-max", dest="cdr_max", action="store_false")
    g.add_argument("--cdr-max-delta", type=float, default=d.cdr_max_delta)
    g.add_argument("--legacy", action="store_true", help="same as --no-precluster --swap-heuristic exact --no-cdr-max")
    g.add_argument("--cdr-col", default="cdrs", help="column with a JSON array of designed CDR spans (else read from --design-json-col)")
    g.add_argument("--design-json-col", default="design_json")
    g.add_argument("--design-root", help="directory relative design_json paths resolve against (default: the working directory)")


def strategy_from_args(a) -> BuilderStrategy:
    if a.legacy:
        return BuilderStrategy.legacy()
    return BuilderStrategy(a.precluster, a.precluster_max_distance, a.swap_heuristic, a.cdr_max, a.cdr_max_delta)


def cdr_kwargs(a) -> dict:
    return dict(cdr_col=a.cdr_col, design_json_col=a.design_json_col, design_root=a.design_root)


# --------------------------------------------------------------------------------------------------------------------- CDRs
def designed_cdrs(sequence: str, prompt: str) -> tuple[str, ...]:
    """The ordered, contiguous designed CDR spans (`#` runs in the binder prompt)."""
    if len(sequence) != len(prompt):
        raise ValueError("sequence and binder_prompt differ in length")
    spans: list[str] = []
    current: list[str] = []
    for amino_acid, marker in zip(sequence, prompt):
        if marker == "#":
            current.append(amino_acid)
        elif current:
            spans.append("".join(current)); current = []
    if current:
        spans.append("".join(current))
    if not spans:
        raise ValueError("binder_prompt has no designed CDR spans (`#` runs)")
    return tuple(spans)


def parse_cdrs(value) -> tuple[str, ...]:
    """Parse one boundary-preserving CDR record.

    In a CSV column the value must be a JSON array such as
    ``["CDR1", "CDR2", "CDR3"]``. Python callers may pass a list or tuple.
    A plain string is rejected: its CDR boundaries are unrecoverable.
    """
    raw = value
    if isinstance(value, str):
        try:
            raw = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(
                "boundary-aware CDR distance requires a JSON array of spans; "
                "an undelimited CDR string is ambiguous"
            ) from error
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("CDRs must be a nonempty JSON array/list/tuple of spans")
    if any(not isinstance(span, str) or not span for span in raw):
        raise ValueError("every CDR span must be a nonempty string")
    return tuple(raw)


def load_cdrs(table: pd.DataFrame, ids, *, id_col="design_id", cdr_col="cdrs", design_json_col="design_json",
              design_root=None, required=True) -> list[tuple[str, ...]] | None:
    """Ordered CDR spans per id: `cdr_col` when present, else from each row's design.json. Returns None
    when neither is available and `required` is False."""
    t = table.assign(**{id_col: table[id_col].astype(str)}).set_index(id_col)
    if cdr_col in t.columns:
        return [parse_cdrs(t.loc[str(i), cdr_col]) for i in ids]
    if design_json_col not in t.columns:
        if not required:
            return None
        raise ValueError(f"pre-clustering / CDR-max need the designed CDRs: a `{cdr_col}` column or a `{design_json_col}` "
                         "column of design.json paths (or use BuilderStrategy.legacy() / --legacy)")
    root = Path(design_root) if design_root else Path.cwd(); out = []
    for i in ids:
        p = Path(t.loc[str(i), design_json_col]); p = p if p.is_absolute() else root / p
        rec = json.load(open(p)); out.append(designed_cdrs(rec["sequence"], rec["binder_prompt"]))
    return out


def _levenshtein():
    try:
        from rapidfuzz.distance import Levenshtein
        from rapidfuzz.process import cdist
    except ImportError as e:  # pragma: no cover
        raise ImportError("pre-clustering and CDR-max need rapidfuzz (pip install rapidfuzz)") from e
    return Levenshtein, cdist


def cdr_distance(a: list[tuple[str, ...]], b: list[tuple[str, ...]]) -> np.ndarray:
    """Boundary-constrained, length-weighted normalized Levenshtein distance.

    Each CDR is aligned independently. The numerator is the sum of per-CDR edit
    distances and the denominator is the sum of the longer length for each CDR.
    """
    a = [parse_cdrs(spans) for spans in a]
    b = [parse_cdrs(spans) for spans in b]
    if not a or not b:
        return np.empty((len(a), len(b)), dtype=np.float64)
    span_counts = {len(spans) for spans in a + b}
    if len(span_counts) != 1:
        raise ValueError(f"all designs must have the same number of CDR spans, got {sorted(span_counts)}")
    Lev, cdist = _levenshtein()
    distance = np.zeros((len(a), len(b)), dtype=np.float64)
    denominator = np.zeros_like(distance)
    for index in range(next(iter(span_counts))):
        aa = [spans[index] for spans in a]; bb = [spans[index] for spans in b]
        distance += cdist(aa, bb, scorer=Lev.distance, workers=1).astype(np.float64)
        denominator += np.maximum.outer([len(span) for span in aa], [len(span) for span in bb])
    return np.divide(distance, denominator, out=np.zeros_like(distance), where=denominator > 0)


def cdr_kernel(cdrs: list[tuple[str, ...]]) -> np.ndarray:
    K = 1.0 - cdr_distance(cdrs, cdrs); np.fill_diagonal(K, 1.0); return K


def leader_clusters(cdrs: list[tuple[str, ...]], scores, max_distance: float):
    """Greedy leader clustering in decreasing score. Returns (sorted leader indices, leader index of every design)."""
    order = np.argsort(-np.asarray(scores), kind="stable"); leaders: list[int] = []; owner = np.empty(len(cdrs), int)
    for i in order:
        if leaders:
            d = cdr_distance([cdrs[i]], [cdrs[j] for j in leaders])[0]; m = int(np.argmin(d))
            if d[m] <= max_distance:
                owner[i] = leaders[m]; continue
        leaders.append(int(i)); owner[i] = int(i)
    return np.array(sorted(leaders)), owner


# --------------------------------------------------------------------------------------------------------------------- metrics
def vendi(K):
    w = np.linalg.eigvalsh((K + K.T) / 2.0 / len(K)); w = w[w > 1e-12]
    w = w / w.sum()
    return float(np.exp(-(w * np.log(w)).sum()))


def vendi_batch(B):
    w = np.linalg.eigvalsh((B + B.swapaxes(-1, -2)) / 2.0 / B.shape[-1])
    w = np.where(w > 1e-12, w, 0.0)
    w = w / w.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -(np.where(w > 0, w * np.log(np.where(w > 0, w, 1.0)), 0.0)).sum(-1)
    return np.exp(entropy)


def swapped(K, S, pos, ins):
    """Stack of K[S, S] with member S[pos[q]] replaced by ins[q]."""
    KS = K[np.ix_(S, S)]; B = np.repeat(KS[None], len(ins), 0)
    for q, (p, j) in enumerate(zip(pos, ins)):
        row = K[j, S]; B[q, p, :] = row; B[q, :, p] = row; B[q, p, p] = 1.0
    return B


def coverage_raw(F, S):
    c = F[list(S)].sum(0); T = c.sum()
    if T <= 0: return 0.0
    p = c[c > 0] / T; return float(np.exp(-(p * np.log(p)).sum()))


def coverage_after(F, c, outs, ins):
    """Raw coverage after each swap outs[q] -> ins[q] (pool indices), from the set's incidence c."""
    Cn = c[None, :] - F[outs] + F[ins]; Tn = Cn.sum(1)
    P = np.where(Cn > 0, Cn / np.maximum(Tn, 1e-12)[:, None], 1.0)
    return np.where(Tn > 0, np.exp(-(np.where(Cn > 0, P * np.log(P), 0.0)).sum(1)), 0.0)


class VendiModel:
    """Order-2 Vendi surrogate (the negated change of sum K^2, monotone in k^2 / sum K^2) and exact Vendi; K: (n, n) kernel."""
    def __init__(self, K):
        self.K, self.K2 = K, K * K

    def start(self, S): self.a = self.K2[:, list(S)].sum(1)
    def apply(self, o, j): self.a = self.a + self.K2[:, j] - self.K2[:, o]
    def exact(self, S): S = list(S); return vendi(self.K[np.ix_(S, S)])
    def exact_swaps(self, Sa, pos, ins): return vendi_batch(swapped(self.K, Sa, pos, ins))

    def gain(self, J, Sa):
        return -(2.0 * (self.a[J][:, None] - self.a[Sa][None, :] - self.K2[np.ix_(J, Sa)]) + 2.0)


class CoverageModel:
    """Order-2 coverage surrogate and exact raw coverage; F: (n, L) footprint masks."""
    def __init__(self, F):
        self.F = np.asarray(F, np.float64); self.s = self.F.sum(1)

    def start(self, S): self.c = self.F[list(S)].sum(0)
    def apply(self, o, j): self.c = self.c - self.F[o] + self.F[j]
    def exact(self, S): return coverage_raw(self.F, S)
    def exact_swaps(self, Sa, pos, ins): return coverage_after(self.F, self.c, Sa[pos], ins)

    def gain(self, J, Sa):
        F, c, s = self.F, self.c, self.s; T, Q = c.sum(), (c * c).sum()
        Qn = Q + s[Sa][None, :] + s[J][:, None] - 2.0 * (F[Sa] @ c)[None, :] + 2.0 * (F[J] @ c)[:, None] - 2.0 * (F[J] @ F[Sa].T)
        Tn = T - s[Sa][None, :] + s[J][:, None]
        return Tn * Tn / np.maximum(Qn, 1e-12) - T * T / max(Q, 1e-12)


# --------------------------------------------------------------------------------------------------------------------- searches
def search_pair(scores, model, k, tau, init=None, max_swaps=None):
    """One floor by pair-ranked swaps: repair (best order-2 gain per unit score lost, until the exact metric reaches tau), then
    improve (raise the score, exact floor kept). Returns (idx by descending score, value, feasible, swaps, n_eval) like the
    modules' exact searches."""
    q = np.asarray(scores, float); n = len(q); max_swaps = max_swaps or 4 * k
    S = list(np.argsort(-q, kind="stable")[:k]) if init is None else [int(x) for x in init]
    member = np.zeros(n, bool); member[S] = True; model.start(S); v = model.exact(S); n_eval, swaps = 1, []

    def apply(p, j):
        o = S[p]; model.apply(o, j); S[p] = j; member[o] = False; member[j] = True; return o

    while v < tau - TOL and len(swaps) < max_swaps:
        J = np.flatnonzero(~member); Sa = np.array(S); g = model.gain(J, Sa); loss = q[Sa][None, :] - q[J][:, None]
        pr = np.where(g > 1e-12, g / np.maximum(loss, 1e-4), -np.inf); f = int(np.argmax(pr))
        if not np.isfinite(pr.flat[f]): break
        r, p = divmod(f, k); o = apply(p, int(J[r])); v = model.exact(S); n_eval += 1; swaps.append((o, int(J[r]), v))
    feasible = v >= tau - TOL
    while feasible and len(swaps) < max_swaps:
        J = np.flatnonzero(~member); Sa = np.array(S); g = model.gain(J, Sa); up = q[J][:, None] - q[Sa][None, :]; done = False
        for tier in (1, 2):
            mask, rank = ((up > 1e-12) & (g >= 0), up) if tier == 1 else (up > 1e-12, up / np.maximum(-g, 1e-6))
            cand = np.flatnonzero(mask.ravel())
            if not len(cand): continue
            cand = cand[np.argsort(-rank.ravel()[cand], kind="stable")[:TOP_CHECK]]; r, p = np.divmod(cand, k)
            vv = model.exact_swaps(Sa, p, J[r]); n_eval += len(cand); ok = np.flatnonzero(vv >= tau - TOL)
            if len(ok):
                b = ok[np.argmax(up.ravel()[cand[ok]])]; o = apply(int(p[b]), int(J[r[b]])); v = float(vv[b])
                swaps.append((o, int(J[r[b]]), v)); done = True; break
        if not done: break
    Sa = np.array(S); Sa = Sa[np.argsort(-q[Sa], kind="stable")]
    return Sa, float(v), bool(feasible), swaps, n_eval


def cdr_max_pair(scores, C, model, S, tau, floor):
    """Highest-CDR-Vendi swaps under the exact diversity floor (tau, raw units) and the score floor; order-2 CDR objective."""
    n, k = len(scores), len(S); C2 = C * C; S = [int(x) for x in S]; member = np.zeros(n, bool); member[S] = True
    ac = C2[:, S].sum(1); model.start(S); cur = vendi(C[np.ix_(S, S)]); nchk = 2 * TOP_CHECK
    for _ in range(4 * k):
        J = np.flatnonzero(~member); Sa = np.array(S)
        dQc = 2.0 * (ac[J][:, None] - ac[Sa][None, :] - C2[np.ix_(J, Sa)]) + 2.0; g = model.gain(J, Sa)
        loss = scores[Sa][None, :] - scores[J][:, None]; okm = (scores[Sa].sum() - loss) / k >= floor - 1e-12; done = False
        for mode in ("repair", "polish"):
            m, pr = ((okm & (dQc < -1e-12)), -dQc / np.maximum(loss, 1e-4)) if mode == "repair" else \
                    ((okm & (loss < -1e-12) & (dQc <= 1e-12)), -loss)
            cand = np.flatnonzero(m.ravel())
            if not len(cand): continue
            c1 = cand[g.ravel()[cand] >= 0]; c1 = c1[np.argsort(-pr.ravel()[c1], kind="stable")[:nchk]]
            c2 = cand[np.argsort(-pr.ravel()[cand], kind="stable")[:512]]; c2 = c2[np.argsort(-g.ravel()[c2], kind="stable")[:nchk]]
            for cc in (c1, c2):
                if not len(cc): continue
                r, p = np.divmod(cc, k); dv = model.exact_swaps(Sa, p, J[r]); cv = vendi_batch(swapped(C, Sa, p, J[r]))
                ok = (dv >= tau - TOL) & ((cv > cur + 1e-9) if mode == "repair" else (cv >= cur - 1e-9))
                if ok.any():
                    b = int(np.flatnonzero(ok)[0]); o, j = S[int(p[b])], int(J[r[b]])
                    ac += C2[:, j] - C2[:, o]; model.apply(o, j); S[int(p[b])] = j; member[o] = False; member[j] = True
                    cur = float(cv[b]); done = True; break
            if done: break
        if not done: break
    return S


def cdr_max_exact(scores, C, E, model, S, tau, floor):
    """Exact CDR-max: exact CDR Vendi per candidate, exact diversity floor, entrants from the 2,500 best scorers ranked
    by mean CDR + footprint (overlap-kernel E) similarity to the set, removals by CDR redundancy, widening batches."""
    k = len(S); top = np.argsort(-scores, kind="stable")[:2500]; S = [int(x) for x in S]
    member = np.zeros(len(scores), bool); member[S] = True; cur = vendi(C[np.ix_(S, S)])
    for _ in range(4 * k):
        chosen = np.array(S); model.start(S); ssum = scores[chosen].sum(); red = C[np.ix_(chosen, chosen)].sum(1)
        pool = top[~member[top]]; nov = C[np.ix_(pool, chosen)].mean(1) + E[np.ix_(pool, chosen)].mean(1); best = None
        for n_out, n_in in ((16, 80), (32, 180), (k, 300)):
            outs_pos = np.argsort(-red, kind="stable")[:n_out]
            for j in pool[np.argsort(nov, kind="stable")[:n_in]]:
                okm = (ssum - scores[chosen[outs_pos]] + scores[j]) / k >= floor - 1e-12
                if not okm.any(): continue
                ins = np.full(len(outs_pos), j); cv = vendi_batch(swapped(C, chosen, outs_pos, ins)); good = okm & (cv > cur + 1e-9)
                if not good.any(): continue
                good &= model.exact_swaps(chosen, outs_pos, ins) >= tau - TOL
                for qq in np.flatnonzero(good):
                    pr = (cv[qq] - cur) / max(max(scores[chosen[outs_pos[qq]]] - scores[j], 0.0), 1e-4)
                    if best is None or pr > best[0]: best = (pr, int(outs_pos[qq]), int(j), float(cv[qq]))
            if best is not None: break
        if best is None:
            outs_pos = np.argsort(scores[chosen], kind="stable")[:16]
            for j in pool[np.argsort(-scores[pool], kind="stable")[:200]]:
                upm = scores[j] > scores[chosen[outs_pos]] + 1e-9
                if not upm.any(): continue
                ins = np.full(len(outs_pos), j); cv = vendi_batch(swapped(C, chosen, outs_pos, ins)); good = upm & (cv >= cur - 1e-9)
                if not good.any(): continue
                good &= model.exact_swaps(chosen, outs_pos, ins) >= tau - TOL
                if good.any():
                    qq = np.flatnonzero(good)[np.argmax(scores[j] - scores[chosen[outs_pos[good]]])]
                    best = (None, int(outs_pos[qq]), int(j), float(cv[qq])); break
            if best is None: break
        _, p, j, cv = best; o = S[p]; S[p] = j; member[o] = False; member[j] = True; cur = cv
    return S


# --------------------------------------------------------------------------------------------------------------------- engine
class Builder:
    """A pool prepared under a strategy: the (pre-clustered) sub-pool, its searches and CDR kernel.

    exact_search(keep) -> fn(tau_raw, init) running the module's own search on the sub-pool `keep`;
    make_model(keep)   -> VendiModel / CoverageModel on the sub-pool;
    novelty(keep)      -> overlap kernel on the sub-pool (for exact CDR-max only)."""

    def __init__(self, ids, scores, k, strategy: BuilderStrategy, *, exact_search: Callable, make_model: Callable,
                 novelty: Callable | None = None, cdrs: list[tuple[str, ...]] | None = None, norm: float = 1.0):
        self.t0 = time.process_time()
        self.ids, self.scores, self.k, self.strategy, self.norm = np.asarray(ids), np.asarray(scores, float), int(k), strategy, float(norm)
        if strategy.needs_cdrs and cdrs is None:
            raise ValueError("this strategy needs the designed CDRs (pass a cdrs column or design_json paths)")
        self.keep, self.owner = np.arange(len(ids)), np.arange(len(ids))
        if strategy.precluster:
            self.keep, self.owner = leader_clusters(cdrs, self.scores, strategy.precluster_max_distance)
        if len(self.keep) < k:
            raise ValueError(f"pre-clustering left {len(self.keep)} designs, fewer than k = {k}; lower precluster_max_distance")
        self.pos = {int(g): i for i, g in enumerate(self.keep)}; self.sub = self.scores[self.keep]
        self.cdrs = [cdrs[g] for g in self.keep] if cdrs is not None else None
        self._C = None; self.model = make_model(self.keep); self._exact = exact_search(self.keep)
        self._novelty = (lambda: novelty(self.keep)) if novelty else None

    @property
    def C(self):
        if self._C is None and self.cdrs is not None: self._C = cdr_kernel(self.cdrs)
        return self._C

    def search(self, tau, init_local):
        """Search one floor (tau in reported units) on the sub-pool; returns (local idx, raw value, feasible, swaps, n_eval)."""
        if self.strategy.swap_heuristic == "pair":
            return search_pair(self.sub, self.model, self.k, tau * self.norm, init=init_local)
        return self._exact(tau * self.norm, init_local)

    def map_warm(self, members):
        """Pool ids -> local indices in the sub-pool: non-leaders replaced by their leader, topped up with the best leaders.
        None when an id is unknown."""
        where = getattr(self, "_where", None) or {str(x): i for i, x in enumerate(self.ids)}; self._where = where
        out, seen = [], set()
        for x in members:
            if str(x) not in where: return None
            g = int(self.owner[where[str(x)]])
            if g not in seen: seen.add(g); out.append(self.pos[g])
        for g in np.argsort(-self.sub, kind="stable"):
            if len(out) >= self.k: break
            if int(g) not in out: out.append(int(g))
        return out[:self.k]

    def cdr_max(self, S_local, tau):
        st = self.strategy; floor = float(self.sub[list(S_local)].mean()) - st.cdr_max_delta
        if st.swap_heuristic == "pair":
            return cdr_max_pair(self.sub, self.C, self.model, list(S_local), tau * self.norm, floor)
        return cdr_max_exact(self.sub, self.C, self._novelty(), self.model, list(S_local), tau * self.norm, floor)

    def cdr_vendi(self, S_local):
        return vendi(self.C[np.ix_(list(S_local), list(S_local))]) if self.C is not None else None

    def ids_of(self, S_local):
        S = sorted(S_local, key=lambda i: -self.sub[i]); return self.ids[self.keep[S]].tolist(), self.keep[S].tolist()

    def info(self) -> dict:
        return {"strategy": self.strategy.to_dict(), "n_pool": int(len(self.ids)), "n_after_precluster": int(len(self.keep)),
                "cpu_seconds": time.process_time() - self.t0}


def add_cdr_vendi(fr, sets, table, *, id_col="design_id", cdr_col="cdrs", design_json_col="design_json", design_root=None):
    """Add a cdr_vendi column to a frontier frame (members only) when the table carries the designed CDRs; else unchanged."""
    members = sorted({str(x) for v in sets.values() for x in v})
    try:
        cd = load_cdrs(table, members, id_col=id_col, cdr_col=cdr_col, design_json_col=design_json_col, design_root=design_root,
                       required=False)
    except (FileNotFoundError, KeyError, ValueError):
        cd = None
    if cd is None or fr.empty:
        return fr
    cmap = dict(zip(members, cd))
    fr["cdr_vendi"] = [vendi(cdr_kernel([cmap[str(x)] for x in sets[t]])) if t in sets else np.nan for t in fr.tau]
    return fr


def run_frontier(b: Builder, taus, warm_start_sets=None, stop_after=2):
    """The ladder under the builder's strategy, in the modules' frontier format. Returns (rows, {tau: [ids]})."""
    base = {round(float(t), 6): v for t, v in (warm_start_sets or {}).items()}
    rows, sets, prev, prev_val, fails = [], {}, None, -np.inf, 0
    for tau in taus:
        if fails >= stop_after: break
        t0 = time.time(); init, source = prev, ("previous_rung" if prev is not None else "top_k")
        w = base.get(round(float(tau), 6))
        mw = b.map_warm(w) if w is not None else None
        if mw is not None:
            init, source = mw, "warm_start_sets"
        if (b.strategy.swap_heuristic == "pair" and mw is None and prev is not None and prev_val >= tau * b.norm - TOL):
            idx, val, feas, sw, n_eval, source = list(prev), prev_val, True, [], 0, "reused_previous_rung"
        else:
            idx, val, feas, sw, n_eval = b.search(tau, init)
            idx = [int(x) for x in idx]
        if feas: prev, prev_val, fails = idx, val, 0
        else: fails += 1
        rows.append({"tau": float(tau), "k": b.k, "mean_score": float(b.sub[idx].mean()), "diversity": float(val) / b.norm,
                     "feasible": bool(feas), "n_swaps": len(sw), "n_eval": int(n_eval), "seconds": time.time() - t0,
                     "warm_start": source, "_S": idx})
    if b.strategy.cdr_max:
        done = {}
        for r in rows:
            if not r["feasible"]: continue
            key = tuple(sorted(r["_S"]))
            if key not in done:
                t0 = time.time(); S2 = b.cdr_max(list(key), r["tau"]); done[key] = (S2, time.time() - t0)
            S2, secs = done[key]; r["_S"] = S2
            r.update(mean_score=float(b.sub[S2].mean()), diversity=b.model.exact(S2) / b.norm, seconds=r["seconds"] + secs)
    for r in rows:
        S = r.pop("_S"); cv = b.cdr_vendi(S)
        if cv is not None: r["cdr_vendi"] = cv
        sets[r["tau"]] = b.ids_of(S)[0]
    return rows, sets


def run_select(b: Builder, tau, warm_start=None):
    """One floor under the builder's strategy. Returns (ids, pool indices, mean, value (reported units), feasible, swaps,
    n_eval, cdr_vendi)."""
    init = b.map_warm(warm_start) if warm_start is not None else None
    if warm_start is not None and init is None:
        raise KeyError("warm-start ids not in the table")
    idx, val, feas, sw, n_eval = b.search(tau, init); idx = [int(x) for x in idx]
    if feas and b.strategy.cdr_max:
        idx = b.cdr_max(idx, tau); val = b.model.exact(idx)
    ids, gidx = b.ids_of(idx)
    return ids, gidx, float(b.sub[idx].mean()), float(val) / b.norm, bool(feas), sw, int(n_eval), b.cdr_vendi(idx)
