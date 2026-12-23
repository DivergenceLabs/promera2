"""IMGT pose features and pose-Vendi selection on small synthetic pools."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


from promera2.utils.diversity.builder import BuilderStrategy  # noqa: E402
from promera2.utils.diversity.pose_features import imgt_pose_contacts, labels_from_anarcii, whole_binder_contact_pairs  # noqa: E402
from promera2.utils.diversity.pose_vendi import compute_top_k_pareto_frontier, pose_kernel, pose_masks, score_set, select_constrained_top_k  # noqa: E402


def test_anarcii_labels_preserve_imgt_insertions_and_query_offset():
    record = {
        "chain_type": "H", "scheme": "imgt", "query_start": 1, "error": None,
        "numbering": [((1, " "), "A"), ((2, " "), "-"), ((111, "A"), "C"), ((112, " "), "D")],
    }
    assert labels_from_anarcii("XACD", record) == [None, "1", "111A", "112"]


def test_consensus_uses_all_whole_binder_contacts_and_never_cdr_contacts():
    heroes = {}
    for i in range(4):
        heroes[str(i)] = {
            "contacts": {
                "A:10": {"partner": "B:1", "probability": .8},       # framework position
                "A:20": {"partner": 3, "probability": .8 if i < 2 else .6},
                "A:30": {"partner": None, "probability": None},
            },
            "cdr_contacts": {"A:999": {"partner": 2, "probability": 1.0}},
        }
    raw = whole_binder_contact_pairs({"heroes": heroes})
    assert raw == [("A:10", 1)]
    assert whole_binder_contact_pairs({"scores": heroes}) == raw
    assert imgt_pose_contacts(raw, ["10", "27", "111A"]) == [("A:10", "10")]


def test_pose_jaccard_distinguishes_same_epitope_different_binder_geometry():
    poses = [
        frozenset({("A:1", "27"), ("A:2", "28")}),
        frozenset({("A:1", "55"), ("A:2", "56")}),
        frozenset({("A:1", "27"), ("A:2", "28")}),
    ]
    kernel = pose_kernel(pose_masks(poses)[0])
    assert kernel[0, 1] == 0.0
    assert kernel[0, 2] == 1.0
    assert np.all(np.diag(kernel) == 1.0)


def _pool():
    return pd.DataFrame([
        {"design_id": "a", "score": .99, "cdrs": json.dumps(["AA", "BB", "CC"]),
         "pose_contacts": json.dumps([["T:1", "27"]])},
        {"design_id": "b", "score": .98, "cdrs": json.dumps(["DD", "EE", "FF"]),
         "pose_contacts": json.dumps([["T:1", "27"]])},
        {"design_id": "c", "score": .95, "cdrs": json.dumps(["GG", "HH", "II"]),
         "pose_contacts": json.dumps([["T:2", "55"]])},
        {"design_id": "d", "score": .90, "cdrs": json.dumps(["JJ", "KK", "LL"]),
         "pose_contacts": json.dumps([["T:3", "105"]])},
    ])


def test_pose_vendi_select_frontier_and_fixed_set():
    pool = _pool()
    chosen = select_constrained_top_k(pool, 2, min_diversity=1.9, builder_strategy=BuilderStrategy.legacy())
    assert chosen.feasible and chosen.ids == ["a", "c"]
    fixed = score_set(pool, ["a", "b"])
    assert fixed.diversity == 1.0
    frontier, sets = compute_top_k_pareto_frontier(pool, 2, step=.5, max_diversity=2,
                                                   builder_strategy=BuilderStrategy())
    assert "pose_vendi" in frontier and frontier.attrs["builder"]["target_diversity_metric"] == "pose_vendi"
    assert sets and frontier.feasible.any()
