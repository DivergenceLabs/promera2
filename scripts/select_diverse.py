#!/usr/bin/env python3
"""CPU diversity-aware selection for promera2.

  python scripts/select_diverse.py prepare RESULTS --surface-residues surface.json --out pool.csv
  python scripts/select_diverse.py select pool.csv --k 128 --min-mean-score 0.85 --out selected.json
  python scripts/select_diverse.py frontier pool.csv --k 128 --out-prefix analysis/pool
  python scripts/select_diverse.py pick --frontier analysis/pool_frontier.csv --sets analysis/pool_sets.json --out analysis/pick
  python scripts/select_diverse.py --metric pose pose-features pool.csv --cache imgt.json --out pose.csv
  python scripts/select_diverse.py --metric pose select pose.csv --k 128 --min-diversity 12 --out selected.json

Use --metric epitope (default), pose, or coverage. Additional select/frontier/score arguments support including builder strategies and warm starts.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import sys

# Support both direct file execution and module execution from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def prepare_pool(root, surface_residues):
    """One target per pool; fixed four-critic agreement and 3/4 surface consensus.

    Surface labels are caller-supplied, sequence-numbered chain:position strings
    with target-only rSASA >= .25. Never infer exposed residues from predictions.
    """
    import pandas as pd
    from promera2.utils.diversity.builder import designed_cdrs

    root = Path(root).resolve()
    surface = set(surface_residues)
    if not surface or any(not isinstance(label, str) or ":" not in label for label in surface):
        raise ValueError("surface residues must be a nonempty list of chain:position labels")
    rows, excluded, target_identity = [], [], None
    for path in sorted([*root.rglob("design.json"), *root.rglob("score.json")]):
        design_id = path.relative_to(root).as_posix()
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            excluded.append({"design_id": design_id, "reason": f"unreadable: {error}"})
            continue
        try:
            if record.get("mirror_filter", {}).get("rejected") or path.with_name("discarded.json").exists():
                raise ValueError("mirror rejected")
            scores = record.get("scores", {})
            expected = record.get("settings", {}).get("scoring", {}).get("checkpoints", [])
            if len(expected) != 4 or set(scores) != set(expected) or "mean" not in record:
                raise ValueError("incomplete four-critic scoring")
            values = [float(scores[name]["cdr_iptm"]) for name in expected]
            iptm = [float(scores[name]["iptm"]) for name in expected]
            if not all(math.isfinite(value) for value in values + iptm):
                raise ValueError("nonfinite critic scores")
            cdrs = designed_cdrs(record["sequence"], record["binder_prompt"])
            footprints = [{label for label, datum in scores[name]["contacts"].items()
                           if label in surface and float(datum["probability"]) >= .7} for name in expected]
            jaccards = [len(a & b) / len(a | b) if a | b else 1. for a, b in combinations(footprints, 2)]
            agreement = sum(jaccards) / len(jaccards)
            if agreement < .7:
                raise ValueError("four-critic footprint agreement below 0.7")
            counts = Counter(residue for footprint in footprints for residue in footprint)
            footprint = sorted(residue for residue, count in counts.items() if count >= 3)
            if not footprint:
                raise ValueError("empty 3-of-4 surface consensus")
            target = json.dumps(record["input"]["target"], sort_keys=True)
        except (KeyError, TypeError, ValueError) as error:
            excluded.append({"design_id": design_id, "reason": str(error)})
            continue
        if target_identity is not None and target != target_identity:
            raise ValueError("pool contains multiple targets; prepare each target separately")
        target_identity = target
        rows.append({"design_id": design_id, "score": sum(values) / 4, "iptm": sum(iptm) / 4,
                     "footprint": json.dumps(footprint), "cdrs": json.dumps(cdrs),
                     "design_json": str(path), "critic_agreement": agreement})
    return pd.DataFrame(rows, columns=["design_id", "score", "iptm", "footprint", "cdrs", "design_json", "critic_agreement"]), excluded


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--metric", choices=("epitope", "pose", "coverage"), default="epitope")
    args, rest = parser.parse_known_args(argv)
    if not rest or rest == ["--help"] or rest == ["-h"]:
        print(__doc__)
        print("Commands: prepare, select, frontier, pick, score, pose-features. Append COMMAND --help for options.")
        return
    if rest[0] == "prepare":
        prepare = argparse.ArgumentParser(description="Build one eligible target pool from candidate records")
        prepare.add_argument("root")
        surface_source = prepare.add_mutually_exclusive_group(required=True)
        surface_source.add_argument("--surface-residues", help="JSON list of target-only rSASA >= .25 chain:position labels")
        surface_source.add_argument("--target", help="target JSON path; derive the reference surface in input numbering")
        prepare.add_argument("--target-structure-dir", help="directory containing <target JSON stem>.cif")
        prepare.add_argument("--out", required=True)
        options = prepare.parse_args(rest[1:])
        if options.target:
            from promera2.utils.assets import target_surface
            if not options.target_structure_dir:
                prepare.error("--target requires --target-structure-dir")
            surface = target_surface(options.target, options.target_structure_dir)
        else:
            surface = json.loads(Path(options.surface_residues).read_text())
        if not isinstance(surface, list):
            raise ValueError("surface-residues must be a JSON list")
        table, excluded = prepare_pool(options.root, surface)
        out = Path(options.out); out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        out.with_suffix(".excluded.json").write_text(json.dumps(excluded, indent=2) + "\n")
        out.with_suffix(".provenance.json").write_text(json.dumps({
            "source": "promera2.utils.diversity",
            "records_root": str(Path(options.root).resolve()), "surface_residues": surface,
            "surface_target": options.target, "target_structure_dir": options.target_structure_dir,
            "score": "arithmetic mean of four critic cdr_iptm values",
            "contact_probability_min": .7, "mean_pairwise_jaccard_min": .7,
            "consensus_min_critics": 3, "eligible": len(table), "excluded": len(excluded)}, indent=2) + "\n")
        print(json.dumps({"eligible": len(table), "excluded": len(excluded), "out": str(out)}))
        return
    if rest[0] == "pick":
        from promera2.utils.diversity.rung import main as pick_main
        pick_main(rest[1:])
        return
    if rest[0] == "pose-features":
        from promera2.utils.diversity.pose_features import main as pose_main
        pose_main(rest[1:])
        return
    from promera2.utils.diversity import epitope_vendi, pose_vendi, surface_coverage
    {"epitope": epitope_vendi, "pose": pose_vendi, "coverage": surface_coverage}[args.metric]._cli(rest)


if __name__ == "__main__":
    main()
