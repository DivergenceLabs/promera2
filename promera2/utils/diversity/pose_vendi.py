"""Pose-Vendi constrained top-k from IMGT-numbered whole-binder contact pairs.

Each design supplies one ``pose_contacts`` set of ``(target residue, IMGT binder
position)`` pairs. Similarity is contact-pair Jaccard and diversity is its Vendi
score. Use ``pose_features.py`` to tabulate the features once from promera2 records.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import builder as _b
from . import epitope_vendi as _e
from .builder import BuilderStrategy

Selection, SetScore = _e.Selection, _e.SetScore


def parse_pose_contacts(column) -> list[frozenset[tuple[str, str]]]:
    out = []
    for value in column:
        items = json.loads(value) if isinstance(value, str) else value
        pose = set()
        for pair in items:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("each pose contact must be [target_residue, imgt_binder_position]")
            pose.add((str(pair[0]), str(pair[1])))
        out.append(frozenset(pose))
    return out


def load_pose_designs(designs, id_col="design_id", score_col="score", pose_col="pose_contacts"):
    table = _e.read_table(designs)
    missing = [column for column in (id_col, score_col, pose_col) if column not in table.columns]
    if missing:
        raise KeyError(f"missing columns {missing}; run pose_features.py before pose selection")
    ids = table[id_col].astype(str).to_numpy()
    if len(set(ids)) != len(ids):
        raise ValueError("design ids are not unique")
    scores = table[score_col].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    return table, ids, scores, parse_pose_contacts(table[pose_col])


def pose_masks(poses):
    labels = sorted({pair for pose in poses for pair in pose})
    where = {pair: index for index, pair in enumerate(labels)}
    masks = np.zeros((len(poses), len(labels)), dtype=bool)
    for index, pose in enumerate(poses):
        masks[index, [where[pair] for pair in pose]] = True
    return masks, labels


def pose_kernel(masks: np.ndarray) -> np.ndarray:
    """Contact-pair Jaccard/Tanimoto kernel with unit diagonal."""
    matrix = masks.astype(np.float32)
    sizes = matrix.sum(1).astype(np.float64)
    intersection = (matrix @ matrix.T).astype(np.float64)
    union = sizes[:, None] + sizes[None, :] - intersection
    both_empty = (sizes[:, None] == 0) & (sizes[None, :] == 0)
    kernel = np.where(both_empty, 1.0, np.where(union > 0, intersection / np.maximum(union, 1e-12), 0.0))
    np.fill_diagonal(kernel, 1.0)
    return np.clip(kernel, 0.0, 1.0)


def _prepare(designs, id_col, score_col, pose_col):
    table, ids, scores, poses = load_pose_designs(designs, id_col, score_col, pose_col)
    return table, ids, scores, pose_kernel(pose_masks(poses)[0])


def _builder(designs, k, strategy, id_col, score_col, pose_col, cdr_kw):
    table, ids, scores, kernel = _prepare(designs, id_col, score_col, pose_col)
    cdrs = _b.load_cdrs(table, ids, id_col=id_col, required=strategy.needs_cdrs, **cdr_kw)
    subset = lambda keep: kernel[np.ix_(keep, keep)]
    return _b.Builder(ids, scores, k, strategy, cdrs=cdrs, novelty=subset,
                      make_model=lambda keep: _b.VendiModel(subset(keep)),
                      exact_search=lambda keep: (lambda tau, init: _e.search_vendi(
                          scores[keep], subset(keep), k, tau, init=init)))


def select_constrained_top_k(designs, k, min_diversity=None, warm_start=None, *, min_mean_score=None,
                             id_col="design_id", score_col="score", pose_col="pose_contacts",
                             builder_strategy=None, cdr_col="cdrs", design_json_col="design_json", design_root=None):
    _e._check_mode(min_diversity, min_mean_score)
    strategy = BuilderStrategy() if builder_strategy is None else builder_strategy
    if not strategy.is_legacy:
        builder = _builder(designs, k, strategy, id_col, score_col, pose_col,
                           dict(cdr_col=cdr_col, design_json_col=design_json_col, design_root=design_root))
        select = _e._builder_select(builder, k)
        if min_mean_score is None:
            return select(min_diversity, warm_start)
        top = float(np.sort(builder.sub)[-k:].mean())
        return _e.most_diverse_at_score(select, top, float(min_mean_score), 1.0, 1.0, 0.01, float(k))
    table, ids, scores, kernel = _prepare(designs, id_col, score_col, pose_col)

    def select(tau, warm):
        start = time.time(); init = _e._indices(ids, warm) if warm is not None else None
        idx, value, feasible, swaps, n_eval = _e.search_vendi(scores, kernel, k, float(tau), init=init)
        return Selection(ids=ids[idx].tolist(), indices=idx.tolist(), mean_score=float(scores[idx].mean()),
                         diversity=value, feasible=feasible, min_diversity=float(tau), k=int(k),
                         n_swaps=len(swaps), n_eval=n_eval, seconds=time.time() - start, swaps=swaps)
    if min_mean_score is None:
        return select(min_diversity, warm_start)
    top = float(np.sort(scores)[-k:].mean())
    return _e.most_diverse_at_score(select, top, float(min_mean_score), 1.0, 1.0, 0.01, float(k))


def compute_top_k_pareto_frontier(designs, k, *, step=1.0, max_diversity=None, warm_start_sets=None,
                                  stop_after=2, id_col="design_id", score_col="score", pose_col="pose_contacts",
                                  builder_strategy=None, cdr_col="cdrs", design_json_col="design_json", design_root=None):
    strategy = BuilderStrategy() if builder_strategy is None else builder_strategy
    taus = _e.ladder(step, float(max_diversity or k), 1.0)
    if not strategy.is_legacy:
        builder = _builder(designs, k, strategy, id_col, score_col, pose_col,
                           dict(cdr_col=cdr_col, design_json_col=design_json_col, design_root=design_root))
        rows, sets = _b.run_frontier(builder, taus, warm_start_sets, stop_after)
        frontier = pd.DataFrame(rows)
        frontier["pose_vendi"] = frontier["diversity"]
        frontier.attrs["builder"] = {**builder.info(), "target_diversity_metric": "pose_vendi",
                                     "pose_kernel": "Jaccard of (target residue, IMGT binder position) pairs"}
        return frontier, sets
    table, ids, scores, kernel = _prepare(designs, id_col, score_col, pose_col)
    present = set(ids.tolist()); base = {float(t): values for t, values in (warm_start_sets or {}).items()}
    rows, sets, previous, failures = [], {}, None, 0
    for tau in taus:
        if failures >= stop_after:
            break
        initial, source = previous, ("previous_rung" if previous is not None else "top_k")
        if tau in base and all(str(value) in present for value in base[tau]):
            initial, source = base[tau], "warm_start_sets"
        selection = select_constrained_top_k(table, k, tau, initial, id_col=id_col, score_col=score_col,
                                             pose_col=pose_col, builder_strategy=BuilderStrategy.legacy())
        if selection.feasible:
            previous, failures = selection.ids, 0
        else:
            failures += 1
        rows.append({"tau": tau, "k": k, "mean_score": selection.mean_score, "diversity": selection.diversity,
                     "pose_vendi": selection.diversity, "feasible": selection.feasible,
                     "n_swaps": selection.n_swaps, "n_eval": selection.n_eval,
                     "seconds": selection.seconds, "warm_start": source})
        sets[tau] = selection.ids
    frontier = pd.DataFrame(rows)
    frontier.attrs["builder"] = {"strategy": strategy.to_dict(), "n_pool": len(ids),
                                 "target_diversity_metric": "pose_vendi",
                                 "pose_kernel": "Jaccard of (target residue, IMGT binder position) pairs"}
    return frontier, sets


def score_set(designs, ids, *, id_col="design_id", score_col="score", pose_col="pose_contacts") -> SetScore:
    _, all_ids, scores, kernel = _prepare(designs, id_col, score_col, pose_col)
    return _e.set_score(all_ids, scores, ids, lambda idx: _e.vendi(kernel[np.ix_(idx, idx)]))


def _cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "frontier", "score"):
        command = commands.add_parser(name); command.add_argument("designs")
        if name != "score": command.add_argument("--k", type=int, required=True)
        command.add_argument("--id-col", default="design_id"); command.add_argument("--score-col", default="score")
        command.add_argument("--pose-col", default="pose_contacts")
    select = commands.choices["select"]; mode = select.add_mutually_exclusive_group(required=True)
    mode.add_argument("--min-diversity", type=float); mode.add_argument("--min-mean-score", type=float)
    select.add_argument("--warm-start"); select.add_argument("--out"); _b.add_strategy_args(select)
    frontier = commands.choices["frontier"]; frontier.add_argument("--step", type=float, default=1.0)
    frontier.add_argument("--max-diversity", type=float); frontier.add_argument("--warm-start-sets")
    frontier.add_argument("--out-prefix"); _b.add_strategy_args(frontier)
    score = commands.choices["score"]; score.add_argument("--ids", required=True); score.add_argument("--out")
    args = parser.parse_args(argv); columns = dict(id_col=args.id_col, score_col=args.score_col, pose_col=args.pose_col)
    if args.command == "select":
        warm = json.loads(Path(args.warm_start).read_text()) if args.warm_start else None
        result = select_constrained_top_k(args.designs, args.k, args.min_diversity, warm,
                                          min_mean_score=args.min_mean_score, **columns,
                                          builder_strategy=_b.strategy_from_args(args), **_b.cdr_kwargs(args))
        if args.out: Path(args.out).write_text(json.dumps(result.to_dict(), indent=1) + "\n")
        print(json.dumps({key: value for key, value in result.to_dict().items() if key not in ("ids", "indices")}))
    elif args.command == "score":
        result = score_set(args.designs, _e._read_ids(args.ids), **columns)
        if args.out: Path(args.out).write_text(json.dumps(result.to_dict(), indent=1) + "\n")
        print(json.dumps({key: value for key, value in result.to_dict().items() if key not in ("ids", "indices")}))
    else:
        warm = json.loads(Path(args.warm_start_sets).read_text()) if args.warm_start_sets else None
        frame, sets = compute_top_k_pareto_frontier(args.designs, args.k, step=args.step,
                                                    max_diversity=args.max_diversity, warm_start_sets=warm,
                                                    **columns, builder_strategy=_b.strategy_from_args(args),
                                                    **_b.cdr_kwargs(args))
        print(frame.to_string(index=False))
        if args.out_prefix:
            prefix = Path(args.out_prefix); prefix.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(f"{prefix}_frontier.csv", index=False)
            Path(f"{prefix}_sets.json").write_text(json.dumps({f"{t:g}": v for t, v in sets.items()}) + "\n")
            Path(f"{prefix}_builder.json").write_text(json.dumps(frame.attrs["builder"], indent=1) + "\n")


if __name__ == "__main__":
    _cli()
