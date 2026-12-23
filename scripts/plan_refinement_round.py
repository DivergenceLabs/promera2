"""Equal-share promera2 refinement allocation and refinement input files."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


def plan(pool, ids, target_input, budget_hours, cost_seconds, round_index, out, *, smoke=False):
    if not smoke and (budget_hours is None or cost_seconds is None or not math.isfinite(budget_hours) or budget_hours < 0 or not math.isfinite(cost_seconds) or cost_seconds <= 0):
        raise ValueError("budget must be finite and nonnegative; application cost must be positive")
    if not ids or len(set(ids)) != len(ids) or pool.design_id.duplicated().any():
        raise ValueError("selected IDs and pool IDs must be nonempty and unique")
    selected = pool.set_index("design_id").loc[ids].reset_index().sort_values(
        ["score", "design_id"], ascending=[False, True], kind="stable")
    if not selected.score.map(math.isfinite).all():
        raise ValueError("selected scores must be finite")
    total = len(selected) if smoke else math.floor(budget_hours * 3600 / cost_seconds + 1e-9)
    base, remainder = divmod(total, len(selected))
    out = Path(out)
    input_dir = out / "rehab"
    if out.exists() and any(out.iterdir()):
        raise ValueError("round output must be empty; preserve an existing plan and resume its inputs")
    inputs, lineage, slots = [], [], []
    for rank, row in enumerate(selected.itertuples(index=False)):
        source = Path(row.design_json).resolve()
        record = json.loads(source.read_text())
        if record.get("mirror_filter", {}).get("rejected") or source.with_name("discarded.json").exists():
            raise ValueError(f"selected parent is rejected: {source}")
        if record["input"]["target"] != target_input["target"]:
            raise ValueError("selected parent belongs to another target")
        count = base + (rank < remainder)
        slots.append({"design_id": row.design_id, "rank": rank + 1, "score": row.score, "applications": count})
        for application in range(count):
            digest = hashlib.sha256(f"{row.design_id}:{round_index}:{application}".encode()).hexdigest()
            name = f"r{round_index}_{digest[:24]}"
            # Each file is an independent refinement, with one seed and four branches.
            seed = int(digest[:16], 16) % (2**31 - 1)
            binder = {"sequence": record["sequence"], "prompt": record["binder_prompt"]}
            if record.get("framework") not in (None, "input"):
                binder["framework"] = record["framework"]
            # Keep the parent framework identity across refinement rounds.
            spec = {key: value for key, value in target_input.items() if key != "seeds"}
            spec.update({"binder": binder, "seeds": [seed]})
            inputs.append((name, spec))
            lineage.append({"input": f"rehab/{name}.json", "parent_id": row.design_id,
                            "parent_record": str(source), "application": application, "seed": seed})
    input_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in inputs:
        (input_dir / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n")
    pd.DataFrame(slots).to_csv(out / "slots.csv", index=False)
    result = {"round": round_index, "allocation": "equal shares; leftovers by score then ID",
              "budget_hours": budget_hours, "cost_seconds": cost_seconds, "applications": total,
              "expected_hours": None if smoke else total * cost_seconds / 3600, "smoke": smoke, "selected": len(selected), "lineage": lineage}
    (out / "plan.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--selected", required=True)
    parser.add_argument("--target-json", required=True)
    parser.add_argument("--target-structure-dir", help="directory of <target JSON stem>.cif; preserve this reference in refinement inputs")
    parser.add_argument("--cost-rehab", type=float)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--budget-hours", type=float)
    mode.add_argument("--smoke", action="store_true", help="one application per selected seed, without a cost estimate")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    from promera2.utils.assets import input_paths
    target_file, = input_paths(args.target_json)
    target = json.loads(target_file.read_text())
    if "target" not in target:
        target = {"target": target}
    if target.get("structure"):
        reference = Path(target["structure"]).expanduser()
        target["structure"] = str(reference if reference.is_absolute() else target_file.parent / reference)
    elif args.target_structure_dir:
        from promera2.utils.assets import target_structure_file
        target["structure"] = str(target_structure_file(target_file.stem, args.target_structure_dir))
    selected = json.loads(Path(args.selected).read_text())
    selected = selected["ids"] if isinstance(selected, dict) else selected
    result = plan(pd.read_csv(args.pool), selected, target,
                  args.budget_hours, args.cost_rehab, args.round, args.out, smoke=args.smoke)
    print(json.dumps({key: value for key, value in result.items() if key != "lineage"}))


if __name__ == "__main__":
    main()
