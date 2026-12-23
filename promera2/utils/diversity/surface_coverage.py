"""Surface-coverage constrained top-k: the k-subset of designs with the highest mean score subject to an effective-coverage floor.

Problem. Given n designs with a scalar score q_i (higher is better) and one footprint F_i per design (a set of target residues),
define for a set S the incidence c_r = #{i in S : r in F_i}, T = sum_r c_r and p_r = c_r / T. The effective coverage is

    C(S) = exp(H(p)) / N,     H(p) = -sum_r p_r log p_r,

the effective number of covered residues; reported raw by default, or (normalization) divided by N, the number of surface
residues of a reference structure, so it runs 0..1. Identical footprints stack on the same residues and do not raise C,
unlike a kernel Vendi, where distinct geometries on one patch still count. Find

    S* = argmax_{|S| = k} mean_{i in S} q_i    subject to    C(S) >= tau,

and sweep tau for the Pareto frontier.

The footprint is the caller's nomination, the same column epitope_vendi reads: one residue list per design, built upstream
(contact definition, threshold, reduction over critics). Surface options (utils.py):
  ref_struct                   reference structure; computes its Shrake-Rupley surface into the SASA cache on first use
                               (keyed by file name, reused after); footprint residues must use its residue numbering;
  normalization                divide coverage by the number of surface residues (requires the cache);
  intersect_epitope_with_sasa  drop footprint residues that are not surface residues (requires the cache).
Normalizing without intersecting can exceed 1 when footprints include buried residues.

Dual mode: given min_mean_score instead of min_coverage, return the most covering k-set with mean score >= min_mean_score
(walk the floor up in steps of 1 residue, or 0.025 normalized, then bisect to 0.1, or 0.001; see epitope_vendi).

Search (heuristic; exact when the unconstrained top-k already satisfies the floor). Same shape as epitope_vendi:
  1. start from the top-k by score, or a warm start;
  2. repair: exhaustive single swaps (every member x every non-member, O(n k L) per step with incremental incidence counts),
     taking the swap with the best coverage gain per unit of score lost;
  3. fallback if repair stalls: coverage-first greedy (add the design that raises C most, ties by score);
  4. improve: swap a member for a higher-scoring non-member whenever the set stays feasible. Each evaluation is O(L), so every
     partner is checked exactly (no Taylor screen).

A nominated set is scored with score_set: k, mean / min / max score and C(S), with no search.

Library:
    from surface_coverage import select_constrained_top_k, compute_top_k_pareto_frontier, score_set
    sel = select_constrained_top_k("designs.parquet", k=48, min_coverage=40)                          # raw residues
    sel = select_constrained_top_k("designs.parquet", k=48, min_mean_score=0.94)                      # dual mode
    surface = dict(ref_struct="target.cif", normalization=True, intersect_epitope_with_sasa=True)
    frontier, sets = compute_top_k_pareto_frontier("designs.parquet", k=48, **surface)                # fractions 0..1
    scored = score_set("designs.parquet", ["d17", "d42", "d108"], **surface)

CLI:
    python surface_coverage.py select   designs.csv --k 48 --min-coverage 40
    python surface_coverage.py frontier designs.csv --k 48 --ref-struct target.cif --normalization \
        --intersect-epitope-with-sasa [--step 0.025] [--out-prefix out/cov_k48]
    python surface_coverage.py score    designs.csv --ids ids.json [--ref-struct target.cif --normalization] [--out scored.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .epitope_vendi import (Selection, SetScore, TOL, _builder_select, _check_mode, _indices, _read_ids,  # noqa: E402
                           epitope_kernel, footprint_masks, ladder, load_designs, most_diverse_at_score, read_table, set_score)
from . import builder as _b  # noqa: E402
from .builder import BuilderStrategy  # noqa: E402,F401
from . import utils  # noqa: E402


def load_footprints(designs, id_col="design_id", score_col="score", footprint_col="footprint", *, ref_struct=None,
                    normalization=False, intersect_epitope_with_sasa=False):
    """(ids, scores, bool (n, L) masks, residue labels, normalizer); one footprint per design, as in epitope_vendi.
    ref_struct populates or reuses its SASA cache; normalization (normalizer = number of surface residues, else 1) and
    intersect_epitope_with_sasa need that cache and raise without it."""
    ids, scores, footprints = load_designs(designs, id_col, score_col, footprint_col)
    norm = 1.0
    if ref_struct is not None and Path(ref_struct).is_file():
        utils.surface_residues(ref_struct)
    if normalization or intersect_epitope_with_sasa:
        if ref_struct is None:
            raise ValueError("normalization and intersect_epitope_with_sasa need the SASA cache of a reference structure; "
                             "pass ref_struct (--ref-struct)")
        cache = utils.load_sasa_cache(ref_struct)
        known, surface = set(cache["residues"]), set(cache["surface"])
        if unknown := {r for f in footprints for r in f} - known:
            raise ValueError(f"footprint residues not in {cache['structure']}: {sorted(unknown, key=str)[:5]}; footprints "
                             "must use the reference structure's residue numbering")
        if intersect_epitope_with_sasa:
            footprints = [f & surface for f in footprints]
        if normalization:
            norm = float(len(surface))
    F, labels = footprint_masks(footprints)
    return ids, scores, F, labels, norm


def coverage_score(F: np.ndarray, idx=None) -> float:
    """exp(entropy) of the per-residue incidence of the footprints F[idx] (raw: effective number of covered residues)."""
    c = (F[idx] if idx is not None else F).sum(0).astype(np.float64)
    T = c.sum()
    if T <= 0:
        return 0.0
    p = c[c > 0] / T
    return float(np.exp(-(p * np.log(p)).sum()))


def _coverage_batch(c, T, Fd, outs, j):
    """Raw coverage of S - i + j for each i in outs, from the incidence vector c and total T of S."""
    C = c[None, :] - Fd[outs] + Fd[j][None, :]
    Tn = T - Fd[outs].sum(1) + Fd[j].sum()
    P = np.where(C > 0, C / np.maximum(Tn, 1e-12)[:, None], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -(np.where(P > 0, P * np.log(np.where(P > 0, P, 1.0)), 0.0)).sum(1)
    return np.where(Tn > 0, np.exp(H), 0.0)


def search_coverage(score, F, k, tau_raw, init=None, max_swaps=None, improve=True, eps=1e-3):
    """Repair -> fallback -> improve on raw coverage. Returns (indices, raw coverage, feasible, swaps, n_eval)."""
    q = np.asarray(score, float)
    n = len(q)
    if not 1 <= k <= n:
        raise ValueError(f"k={k} must be in [1, {n}]")
    Fd = F.astype(np.float64)
    order = np.argsort(-q, kind="stable")
    S = list(order[:k]) if init is None else [int(x) for x in init]
    if len(S) != k or len(set(S)) != k:
        raise ValueError(f"warm start must name {k} distinct designs, got {len(set(S))}")
    inS = np.zeros(n, bool)
    inS[S] = True
    c = Fd[S].sum(0)
    T = float(c.sum())
    v = coverage_score(F, S)
    n_eval, swaps = 1, []
    max_swaps = max_swaps or 4 * k

    def apply(i, j):
        nonlocal c, T
        c = c - Fd[i] + Fd[j]
        T = float(c.sum())
        inS[i], inS[j] = False, True
        S[S.index(int(i))] = int(j)

    # repair: exhaustive best-ratio single swap
    while v < tau_raw - TOL and len(swaps) < max_swaps:
        Sarr = np.array(S)
        best = None
        for j in order[~inS[order]]:
            v2s = _coverage_batch(c, T, Fd, Sarr, j)
            n_eval += len(Sarr)
            gain = v2s - v
            if not (gain > 0).any():
                continue
            ratio = np.where(gain > 0, gain / np.maximum(q[Sarr] - q[j], eps), -np.inf)
            r = int(np.argmax(ratio))
            if best is None or ratio[r] > best[0]:
                best = (float(ratio[r]), int(Sarr[r]), int(j), float(v2s[r]))
        if best is None:
            break
        _, i, j, v2 = best
        apply(i, j)
        v = v2
        swaps.append((i, j, v2))
    feasible = v >= tau_raw - TOL
    # fallback: coverage-first greedy
    if not feasible:
        Tl, cl = [], np.zeros(F.shape[1], np.float64)
        taken = np.zeros(n, bool)
        for _ in range(k):
            cand = np.flatnonzero(~taken)
            Cn = cl[None, :] + Fd[cand]
            Tn = Cn.sum(1)
            P = np.where(Cn > 0, Cn / np.maximum(Tn, 1e-12)[:, None], 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                sc = np.exp(-(np.where(P > 0, P * np.log(np.where(P > 0, P, 1.0)), 0.0)).sum(1))
            sc = np.where(Tn > 0, sc, -1.0)
            n_eval += len(cand)
            top = np.flatnonzero(sc >= sc.max() - TOL)
            j = int(cand[top[np.argmax(q[cand[top]])]])
            Tl.append(j)
            taken[j] = True
            cl = cl + Fd[j]
        vT = coverage_score(F, Tl)
        n_eval += 1
        if vT >= tau_raw - TOL:
            S = list(Tl)
            inS[:] = False
            inS[S] = True
            c, T, v, feasible = cl, float(cl.sum()), vT, True
            swaps.append((-1, -1, vT))
    # improve
    if feasible and improve:
        changed = True
        while changed and len(swaps) < max_swaps:
            changed = False
            Sarr = np.array(S)
            low = Sarr[np.argsort(q[Sarr])]
            for j in order[~inS[order]]:
                if q[j] <= q[low[0]]:
                    break
                cands = [i for i in low if q[i] < q[j]]
                if not cands:
                    continue
                v2s = _coverage_batch(c, T, Fd, cands, j)
                n_eval += len(cands)
                ok = np.flatnonzero(v2s >= tau_raw - TOL)
                if len(ok):
                    i = cands[int(ok[0])]
                    apply(i, j)
                    v = float(v2s[ok[0]])
                    swaps.append((int(i), int(j), v))
                    changed = True
                    break
    Sarr = np.array(S)
    Sarr = Sarr[np.argsort(-q[Sarr], kind="stable")]
    return Sarr, float(v), bool(feasible), swaps, n_eval


def _builder(designs, k, strategy, id_col, score_col, footprint_col, surface_kw, cdr_kw):
    """A Builder for a non-legacy strategy on (surface-restricted) footprint masks; norm = surface size when normalized."""
    table = read_table(designs)
    ids, scores, F, _, norm = load_footprints(table, id_col, score_col, footprint_col, **surface_kw)
    cdrs = _b.load_cdrs(table, ids, id_col=id_col, required=strategy.needs_cdrs, **cdr_kw)
    Fb = F.astype(bool)
    return _b.Builder(ids, scores, k, strategy, cdrs=cdrs, norm=norm,
                      novelty=lambda keep: epitope_kernel(Fb[keep]).astype(np.float64),
                      make_model=lambda keep: _b.CoverageModel(Fb[keep]),
                      exact_search=lambda keep: (lambda tau, init: search_coverage(scores[keep], Fb[keep], k, tau, init=init)))


def select_constrained_top_k(designs, k: int, min_coverage: float | None = None, warm_start=None, *,
                             min_mean_score: float | None = None, ref_struct=None, normalization: bool = False,
                             intersect_epitope_with_sasa: bool = False, id_col: str = "design_id",
                             score_col: str = "score", footprint_col: str = "footprint",
                             builder_strategy: BuilderStrategy | None = None, cdr_col: str = "cdrs",
                             design_json_col: str = "design_json", design_root=None, _prepared=None) -> Selection:
    """Either the highest-mean-score k designs whose effective coverage is >= min_coverage, or (dual mode, min_mean_score given
    instead) the most covering k designs whose mean score is >= min_mean_score.

    designs: DataFrame or .csv/.parquet path with `id_col`, `score_col` (higher is better) and `footprint_col` (one residue list
    per design; JSON strings accepted). Coverage and min_coverage are effective residues, or fractions of the surface with
    normalization; see the module docstring for ref_struct and the surface options. warm_start: k design ids to start from.
    builder_strategy: as epitope_vendi.select_constrained_top_k (default BuilderStrategy(); BuilderStrategy.legacy() =
    exact swaps, no pre-cluster)."""
    _check_mode(min_coverage, min_mean_score)
    strategy = BuilderStrategy() if builder_strategy is None else builder_strategy
    if not strategy.is_legacy:
        b = _builder(designs, k, strategy, id_col, score_col, footprint_col,
                     dict(ref_struct=ref_struct, normalization=normalization, intersect_epitope_with_sasa=intersect_epitope_with_sasa),
                     dict(cdr_col=cdr_col, design_json_col=design_json_col, design_root=design_root))
        select = _builder_select(b, k)
        if min_mean_score is None:
            return select(min_coverage, warm_start)
        normalized = b.norm != 1.0
        step, resolution = (0.025, 0.001) if normalized else (1.0, 0.1)
        max_value = 1.0 if normalized else float(b.model.F.shape[1])
        return most_diverse_at_score(select, float(np.sort(b.sub)[-k:].mean()), float(min_mean_score), start=0.0, step=step,
                                     resolution=resolution, max_value=max_value)
    ids, scores, F, _, norm = _prepared or load_footprints(
        designs, id_col, score_col, footprint_col, ref_struct=ref_struct, normalization=normalization,
        intersect_epitope_with_sasa=intersect_epitope_with_sasa)

    def select(tau, warm):
        t0 = time.time()
        init = _indices(ids, warm) if warm is not None else None
        idx, v, feasible, swaps, n_eval = search_coverage(scores, F, k, float(tau) * norm, init=init)
        return Selection(ids=ids[idx].tolist(), indices=idx.tolist(), mean_score=float(scores[idx].mean()), diversity=v / norm,
                         feasible=feasible, min_diversity=float(tau), k=int(k), n_swaps=len(swaps), n_eval=n_eval,
                         seconds=time.time() - t0, swaps=swaps)

    if min_mean_score is None:
        return select(min_coverage, warm_start)
    top = float(np.sort(scores)[-k:].mean())
    normalized = norm != 1.0
    step, resolution = (0.025, 0.001) if normalized else (1.0, 0.1)
    max_value = 1.0 if normalized else float(F.shape[1])
    return most_diverse_at_score(select, top, float(min_mean_score), start=0.0, step=step, resolution=resolution,
                                 max_value=max_value)


def compute_top_k_pareto_frontier(designs, k: int, *, ref_struct=None, normalization: bool = False,
                                  intersect_epitope_with_sasa: bool = False, step: float | None = None,
                                  max_coverage: float | None = None, warm_start_sets: dict | None = None, stop_after: int = 2,
                                  id_col: str = "design_id", score_col: str = "score", footprint_col: str = "footprint",
                                  builder_strategy: BuilderStrategy | None = None, cdr_col: str = "cdrs",
                                  design_json_col: str = "design_json", design_root=None):
    """The whole ladder: tau = 0 (unconstrained), step, 2 step, ... <= max_coverage. Defaults: step 1 and max = number of
    residues in the union of footprints (raw), or step 0.025 and max 1.0 with normalization. Warm starts and stopping as in
    epitope_vendi.compute_top_k_pareto_frontier, including builder_strategy (default BuilderStrategy() = CDR pre-cluster 0.4 +
    pair swaps; BuilderStrategy.legacy() = exact swaps, no pre-cluster). Returns (frontier DataFrame, {tau: [ids]})."""
    strategy = BuilderStrategy() if builder_strategy is None else builder_strategy
    if not strategy.is_legacy:
        b = _builder(designs, k, strategy, id_col, score_col, footprint_col,
                     dict(ref_struct=ref_struct, normalization=normalization, intersect_epitope_with_sasa=intersect_epitope_with_sasa),
                     dict(cdr_col=cdr_col, design_json_col=design_json_col, design_root=design_root))
        step = step or (0.025 if normalization else 1.0)
        max_coverage = max_coverage or (1.0 if normalization else float(b.model.F.shape[1]))
        rows, sets = _b.run_frontier(b, ladder(step, max_coverage, 0.0), warm_start_sets, stop_after)
        fr = pd.DataFrame(rows).rename(columns={"diversity": "coverage"}); fr.attrs["builder"] = b.info()
        return fr, sets
    prepared = load_footprints(designs, id_col, score_col, footprint_col, ref_struct=ref_struct,
                               normalization=normalization, intersect_epitope_with_sasa=intersect_epitope_with_sasa)
    ids = prepared[0]
    present = set(ids.tolist())
    if step is None:
        step = 0.025 if normalization else 1.0
    if max_coverage is None:
        max_coverage = 1.0 if normalization else float(prepared[2].shape[1])
    base = {float(t): v for t, v in (warm_start_sets or {}).items()}
    rows, sets, prev, fails = [], {}, None, 0
    for tau in ladder(step, max_coverage, 0.0):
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
        rows.append(dict(tau=tau, k=k, mean_score=sel.mean_score, coverage=sel.diversity, feasible=sel.feasible,
                         n_swaps=sel.n_swaps, n_eval=sel.n_eval, seconds=sel.seconds, warm_start=source))
        sets[tau] = sel.ids
    fr = pd.DataFrame(rows); fr.attrs["builder"] = {"strategy": strategy.to_dict(), "n_pool": int(len(ids))}
    if isinstance(designs, (pd.DataFrame, str, Path)):
        fr = _b.add_cdr_vendi(fr, sets, read_table(designs), id_col=id_col, cdr_col=cdr_col, design_json_col=design_json_col,
                              design_root=design_root)
    return fr, sets


def score_set(designs, ids, *, ref_struct=None, normalization: bool = False, intersect_epitope_with_sasa: bool = False,
              id_col: str = "design_id", score_col: str = "score", footprint_col: str = "footprint") -> SetScore:
    """Score a nominated set of design ids (no search): k, mean / min / max score and the set's effective coverage (raw
    effective residues, or a fraction of the surface with normalization), as a Selection reports it. Unknown, repeated or no
    ids raise."""
    all_ids, scores, F, _, norm = load_footprints(designs, id_col, score_col, footprint_col, ref_struct=ref_struct,
                                                  normalization=normalization,
                                                  intersect_epitope_with_sasa=intersect_epitope_with_sasa)
    return set_score(all_ids, scores, ids, lambda idx: coverage_score(F, idx) / norm)


def _cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "frontier", "score"):
        p = sub.add_parser(name)
        p.add_argument("designs")
        if name != "score":
            p.add_argument("--k", type=int, required=True)
        p.add_argument("--ref-struct", "--ref_struct", help="reference structure; populates the SASA cache if needed")
        p.add_argument("--normalization", action="store_true", help="coverage as a fraction of surface residues (needs the cache)")
        p.add_argument("--intersect-epitope-with-sasa", "--intersect_epitope_with_sasa", action="store_true",
                       help="drop non-surface footprint residues (needs the cache)")
        p.add_argument("--id-col", default="design_id")
        p.add_argument("--score-col", default="score")
        p.add_argument("--footprint-col", default="footprint")
    s = sub.choices["select"]
    mode = s.add_mutually_exclusive_group(required=True)
    mode.add_argument("--min-coverage", type=float, help="maximize mean score subject to coverage >= this")
    mode.add_argument("--min-mean-score", type=float, help="maximize coverage subject to mean score >= this")
    s.add_argument("--warm-start", help="JSON file with a list of k design ids")
    s.add_argument("--out", help="write the selection as JSON")
    _b.add_strategy_args(s)
    f = sub.choices["frontier"]
    f.add_argument("--step", type=float)
    f.add_argument("--max-coverage", type=float)
    f.add_argument("--warm-start-sets", help="JSON {tau: [ids]} from a sub-pool ladder")
    f.add_argument("--out-prefix", help="write <prefix>_frontier.csv, <prefix>_sets.json and <prefix>_builder.json")
    _b.add_strategy_args(f)
    c = sub.choices["score"]
    c.add_argument("--ids", required=True, help="JSON file: a list of design ids, or a `select --out` file")
    c.add_argument("--out", help="write the scores as JSON")
    a = ap.parse_args(argv)
    cols = dict(id_col=a.id_col, score_col=a.score_col, footprint_col=a.footprint_col, ref_struct=a.ref_struct,
                normalization=a.normalization, intersect_epitope_with_sasa=a.intersect_epitope_with_sasa)
    if a.cmd in ("select", "score"):
        if a.cmd == "select":
            warm = json.load(open(a.warm_start)) if a.warm_start else None
            res = select_constrained_top_k(a.designs, a.k, a.min_coverage, warm, min_mean_score=a.min_mean_score, **cols,
                                           builder_strategy=_b.strategy_from_args(a), **_b.cdr_kwargs(a))
        else:
            res = score_set(a.designs, _read_ids(a.ids), **cols)
        print(json.dumps({x: y for x, y in res.to_dict().items() if x not in ("ids", "indices")}))
        if a.out:
            json.dump(res.to_dict(), open(a.out, "w"), indent=1)
    else:
        base = json.load(open(a.warm_start_sets)) if a.warm_start_sets else None
        fr, sets = compute_top_k_pareto_frontier(a.designs, a.k, step=a.step, max_coverage=a.max_coverage,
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
