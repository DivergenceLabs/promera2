"""Pick a refinement round's set automatically from the pool's k-ladder, in one of two modes.

    python scripts/select_diverse.py pick --frontier campaign/final_frontier.csv --sets campaign/final_sets.json \
        --out campaign/selection [--mode diverse|top] [--drop 0.05] [--min-score 0.85]

--frontier, --sets  the round's ladder (scripts/select_diverse.py frontier, default builder) on the current pool: k = 128,
score = mean four-critic CDR-ipTM, diversity = normalized surface coverage (`coverage`), epitope Vendi
                    (`diversity`), or pose Vendi (`pose_vendi`); whichever the table has.
Rule: take the feasible rungs, drop rungs that return a set already seen (same achieved diversity), and order them by achieved
diversity. The first point is the unconstrained top-k.
--mode diverse (default): the most diverse point whose mean score is at least max(top-k mean - --drop, --min-score) (defaults
  0.05 and 0.85 CDR-ipTM, both on the set's mean); the top-k when even its mean is below --min-score.
--mode top: the top-k itself, the highest-scoring rung (no drop, no floor; --drop and --min-score are ignored).
Writes <out>/selected.json (the set's ids) and <out>/rung.json (the pick and the top-k reference), and prints rung.json.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


MODES = ("diverse", "top")


def diversity_metric(frontier: pd.DataFrame) -> tuple[str, str]:
    """Return (source column, stable metric name), preferring an explicit pose axis."""
    if "pose_vendi" in frontier.columns:
        return "pose_vendi", "pose_vendi"
    if "coverage" in frontier.columns:
        return "coverage", "surface_coverage"
    if "diversity" in frontier.columns:
        return "diversity", "epitope_vendi"
    raise KeyError("frontier needs coverage, diversity, or pose_vendi")


def frontier_points(frontier: pd.DataFrame) -> pd.DataFrame:
    """Feasible rungs, one per achieved target diversity, in increasing diversity."""
    source, metric = diversity_metric(frontier)
    frontier = frontier.copy()
    frontier["target_diversity"] = frontier[source]
    frontier.attrs["target_diversity_metric"] = metric
    f = frontier[frontier.feasible].sort_values("tau")
    out = f.loc[f.target_diversity.round(6).drop_duplicates().index].sort_values("target_diversity").reset_index(drop=True)
    out.attrs["target_diversity_metric"] = metric
    return out


def pick(frontier: pd.DataFrame, drop: float = 0.05, min_score: float = 0.85, mode: str = "diverse") -> pd.Series:
    """mode diverse: the most diverse point whose mean score is at least max(top-k mean - drop, min_score), the top-k if none
    is. mode top: the top-k."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    f = frontier_points(frontier)
    if f.empty:
        raise ValueError("the ladder has no feasible rung")
    if mode == "top":
        return f.iloc[0]
    ok = f.index[f.mean_score >= max(f.mean_score.iloc[0] - drop, min_score) - 1e-12]
    return f.loc[ok.max() if len(ok) else f.index[0]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=MODES, default="diverse")
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--min-score", type=float, default=0.85)
    a = ap.parse_args(argv)
    frontier = pd.read_csv(a.frontier)
    _, metric = diversity_metric(frontier)
    sets = {round(float(tau), 6): ids for tau, ids in json.load(open(a.sets)).items()}
    top, chosen = frontier_points(frontier).iloc[0], pick(frontier, a.drop, a.min_score, a.mode)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(sets[round(float(chosen.tau), 6)], open(out / "selected.json", "w"))
    diverse = a.mode == "diverse"
    rung = {"mode": a.mode, "rule": f"most diverse rung with mean >= max(top-k mean - {a.drop}, {a.min_score})" if diverse
            else "highest-scoring rung (the top-k)", "drop": a.drop if diverse else None,
            "min_score": a.min_score if diverse else None,
            "threshold": max(float(top.mean_score) - a.drop, a.min_score) if diverse else None, "k": int(chosen.k),
            "tau": float(chosen.tau), "metric": metric,
            "target_diversity": float(chosen.target_diversity), "mean_score": float(chosen.mean_score),
            "top_k_target_diversity": float(top.target_diversity), "top_k_mean_score": float(top.mean_score),
            "ceiling": float(frontier[frontier.feasible].tau.max())}
    json.dump(rung, open(out / "rung.json", "w"), indent=1)
    print(json.dumps(rung))


if __name__ == "__main__":
    main()
