"""Record preparation, standalone CLI, and budget planning."""
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.select_diverse import main, prepare_pool
from scripts.plan_refinement_round import plan
from promera2.utils.diversity.rung import pick


def save_candidate(root, name, sequence="AAACCCDDD", *, rejected=False):
    path = root / name / "design.json"
    path.parent.mkdir(parents=True)
    contacts = {"A:1": {"probability": .9, "partner": "B:1"}}
    record = {"sequence": sequence, "binder_prompt": "###CCC###", "framework": "test",
        "input": {"target": {"A": {"type": "protein", "sequence": "ACD"}}},
        "settings": {"scoring": {"checkpoints": list("abcd")}}, "mirror_filter": {"rejected": rejected},
        "scores": {name: {"iptm": .95, "cdr_iptm": .9, "contacts": contacts} for name in "abcd"},
        "mean": {"cdr_iptm": .9, "iptm": .95}}
    path.write_text(json.dumps(record))
    return path, record


def test_prepare_excludes_rejected_incomplete_and_nonagreeing(tmp_path):
    save_candidate(tmp_path, "kept")
    save_candidate(tmp_path, "rejected", rejected=True)
    path, record = save_candidate(tmp_path, "incomplete")
    record.pop("mean"); path.write_text(json.dumps(record))
    path, record = save_candidate(tmp_path, "disagreeing")
    record["scores"]["a"]["contacts"] = {}  # all source contacts share a dict only in memory
    path.write_text(json.dumps(record))
    table, excluded = prepare_pool(tmp_path, ["A:1"])
    assert table.design_id.tolist() == ["kept/design.json"]
    assert len(excluded) == 3
    assert json.loads(table.iloc[0].cdrs) == ["AAA", "DDD"]
    assert json.loads(table.iloc[0].footprint) == ["A:1"]


def test_prepare_forbids_mixing_targets(tmp_path):
    save_candidate(tmp_path, "one")
    path, record = save_candidate(tmp_path, "two")
    record["input"]["target"]["A"]["sequence"] = "VVV"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="multiple targets"):
        prepare_pool(tmp_path, ["A:1"])


def test_frontier_select_and_fixed_set_cli(tmp_path):
    pool = tmp_path / "pool.csv"
    pd.DataFrame({"design_id": list("abcd"), "score": [.99, .98, .97, .96],
        "footprint": ['["A:1"]', '["A:1"]', '["A:2"]', '["A:3"]'],
        "cdrs": ['["AAA"]', '["CCC"]', '["DDD"]', '["EEE"]']}).to_csv(pool, index=False)
    selection = tmp_path / "selected.json"
    main(["select", str(pool), "--k", "2", "--min-diversity", "2", "--out", str(selection)])
    chosen = json.loads(selection.read_text())
    assert chosen["feasible"] and chosen["diversity"] >= 2 - 1e-9
    scored = tmp_path / "scored.json"
    main(["score", str(pool), "--ids", str(selection), "--out", str(scored)])
    assert json.loads(scored.read_text())["mean_score"] == pytest.approx(chosen["mean_score"])
    prefix = tmp_path / "frontier"
    main(["frontier", str(pool), "--k", "2", "--out-prefix", str(prefix)])
    for suffix in ("_frontier.csv", "_sets.json", "_builder.json"):
        assert Path(f"{prefix}{suffix}").is_file()


def test_round_budget_equal_shares_and_release_inputs(tmp_path):
    for name in list("abc"):
        save_candidate(tmp_path / "records", name)
    pool, _ = prepare_pool(tmp_path / "records", ["A:1"])
    target = json.loads(Path(pool.iloc[0].design_json).read_text())["input"]
    result = plan(pool, pool.design_id.tolist(), target, 5 / 3600, 1., 1, tmp_path / "round")
    assert result["applications"] == 5 and result["expected_hours"] <= 5 / 3600
    slots = pd.read_csv(tmp_path / "round" / "slots.csv")
    assert slots.applications.tolist() == [2, 2, 1]
    files = sorted((tmp_path / "round" / "rehab").glob("*.json"))
    assert len(files) == 5 and len(result["lineage"]) == 5
    seeds = []
    from promera2.inference.nanobody_refine import NanobodyRefine
    from test_nanobody_design import settings
    for path in files:
        spec = json.loads(path.read_text())
        assert spec["binder"] == {"sequence": "AAACCCDDD", "prompt": "###CCC###", "framework": "test"}
        seeds.extend(spec["seeds"])
    assert len(set(seeds)) == 5
    task = NanobodyRefine(settings(input=str(files[0].parent), output=str(tmp_path / "out"),
                                  sampling={"num_designs": 1, "seed": None}))
    assert len(task) == 5
    with pytest.raises(ValueError, match="empty"):
        plan(pool, pool.design_id.tolist(), target, 1, 1, 1, tmp_path / "round")


def test_pick_rung_obeys_quality_floor():
    frame = pd.DataFrame({"tau": [1, 2, 3], "diversity": [1, 2, 3], "mean_score": [.94, .90, .88],
                          "feasible": [True] * 3, "k": [128] * 3})
    assert pick(frame).tau == 2
    assert pick(frame, mode="top").tau == 1


def test_pick_cli_writes_selected_ids_and_rung(tmp_path):
    frame = pd.DataFrame({"tau": [1, 2, 3], "diversity": [1, 2, 3], "mean_score": [.94, .90, .88],
                          "feasible": [True] * 3, "k": [2] * 3})
    frontier, sets = tmp_path / "frontier.csv", tmp_path / "sets.json"
    frame.to_csv(frontier, index=False)
    sets.write_text(json.dumps({"1": ["a", "b"], "2": ["a", "c"], "3": ["c", "d"]}))
    out = tmp_path / "pick"
    main(["pick", "--frontier", str(frontier), "--sets", str(sets), "--out", str(out)])
    assert json.loads((out / "selected.json").read_text()) == ["a", "c"]
    assert json.loads((out / "rung.json").read_text())["metric"] == "epitope_vendi"
    main(["pick", "--frontier", str(frontier), "--sets", str(sets), "--out", str(out), "--mode", "top"])
    assert json.loads((out / "selected.json").read_text()) == ["a", "b"]


def test_smoke_plan_needs_no_cost_estimate(tmp_path):
    save_candidate(tmp_path / "records", "one")
    pool, _ = prepare_pool(tmp_path / "records", ["A:1"])
    target = json.loads(Path(pool.iloc[0].design_json).read_text())["input"]
    result = plan(pool, pool.design_id.tolist(), target, None, None, 0, tmp_path / "smoke", smoke=True)
    assert result["applications"] == 1 and result["smoke"] and result["expected_hours"] is None


def test_refinement_plan_keeps_named_target_reference_after_inputs_are_renamed(tmp_path):
    from scripts.plan_refinement_round import main as plan_main
    save_candidate(tmp_path / "records", "one")
    pool, _ = prepare_pool(tmp_path / "records", ["A:1"])
    pool_path = tmp_path / "pool.csv"
    pool.to_csv(pool_path, index=False)
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps(pool.design_id.tolist()))
    target = json.loads(Path(pool.iloc[0].design_json).read_text())["input"]
    target_json = tmp_path / "named-target.json"
    target_json.write_text(json.dumps(target))
    references = tmp_path / "references"
    references.mkdir()
    cif = references / "named-target.cif"
    cif.write_text("reference staged by the runner")
    plan_main(["--pool", str(pool_path), "--selected", str(selected), "--target-json", str(target_json),
               "--target-structure-dir", str(references), "--smoke", "--round", "0", "--out", str(tmp_path / "round")])
    files = list((tmp_path / "round" / "rehab").glob("*.json"))
    assert len(files) == 1 and files[0].stem != target_json.stem
    assert json.loads(files[0].read_text())["structure"] == str(cif)
