"""BuilderStrategy on synthetic pools, through both modules' public interfaces (numpy, pandas, pytest, rapidfuzz; no download).

    pytest tests/test_diversity_builder.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from promera2.utils.diversity import builder
from promera2.utils.diversity import epitope_vendi as ev
from promera2.utils.diversity import surface_coverage as sc
from promera2.utils.diversity.builder import BuilderStrategy  # noqa: E402

pytest.importorskip("rapidfuzz")
AA = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
N_SURF = 60


def pool(n=240, seed=0, families=30):
    """Designs in sequence families (near-duplicate CDRs), footprints on three surface patches, family score offsets."""
    rng = np.random.default_rng(seed); fam = rng.integers(0, families, n); roots = ["".join(rng.choice(AA, 30)) for _ in range(families)]
    cdrs, fps = [], []
    for i in range(n):
        s = list(roots[fam[i]])
        for p in rng.choice(30, rng.integers(0, 4), replace=False): s[p] = rng.choice(AA)
        cdrs.append(json.dumps(["".join(s[:10]), "".join(s[10:20]), "".join(s[20:])]))
        c = rng.choice([10, 30, 50]) + rng.integers(-6, 7)
        fps.append(sorted({int(np.clip(c + d, 1, N_SURF)) for d in rng.integers(-5, 6, 12)}))
    score = 0.85 + 0.1 * rng.random(families)[fam] + 0.02 * rng.random(n)
    return pd.DataFrame({"design_id": [f"d{i}" for i in range(n)], "score": score, "footprint": [json.dumps(f) for f in fps], "cdrs": cdrs})


@pytest.fixture
def surface(tmp_path, monkeypatch):
    monkeypatch.setenv("DIVERSITY_CONSTRAINED_TOP_K_SASA_CACHE", str(tmp_path))
    (tmp_path / "toy.cif.json").write_text(json.dumps({"structure": "toy.cif", "residues": list(range(1, N_SURF + 1)),
                                                        "surface": list(range(1, N_SURF + 1))}))
    return dict(ref_struct="toy.cif", normalization=True, intersect_epitope_with_sasa=True)


def frontier(metric, t, k, surface, strategy, **kw):
    if metric == "coverage":
        return sc.compute_top_k_pareto_frontier(t, k, **surface, builder_strategy=strategy, **kw)
    return ev.compute_top_k_pareto_frontier(t, k, builder_strategy=strategy, **kw)


def test_strategy_defaults_and_legacy():
    s = BuilderStrategy()
    assert (s.precluster, s.precluster_max_distance, s.swap_heuristic, s.cdr_max) == (True, 0.4, "pair", False)
    assert s.label == "cluster0.4+pair" and not s.is_legacy and BuilderStrategy.legacy().is_legacy
    with pytest.raises(ValueError):
        BuilderStrategy(swap_heuristic="greedy")


def test_builder_vendi_renormalizes_the_positive_spectrum_for_non_psd_kernels():
    """Overlap-coefficient kernels can be non-PSD; builder and reported Vendi must agree."""
    kernel = np.array([[1., 1., 0.], [1., 1., 1.], [0., 1., 1.]])
    expected = ev.vendi(kernel)
    assert np.linalg.eigvalsh(kernel).min() < 0
    assert builder.vendi(kernel) == pytest.approx(expected)
    assert builder.vendi_batch(kernel[None])[0] == pytest.approx(expected)


def test_cdr_distance_preserves_loop_boundaries():
    a, b = ("AB", "C", "D"), ("A", "BC", "D")
    assert "".join(a) == "".join(b)                                             # the concatenated sequences are identical
    assert builder.cdr_distance([a], [b])[0, 0] == pytest.approx(2 / 5)
    assert builder.designed_cdrs("ABXCDYE", "##X##X#") == ("AB", "CD", "E")
    with pytest.raises(ValueError, match="JSON array"):
        builder.parse_cdrs("ABCDE")                                              # boundaries cannot be reconstructed


def test_cdr_distance_requires_a_consistent_span_count():
    with pytest.raises(ValueError, match="same number"):
        builder.cdr_distance([("A", "B", "C")], [("A", "BC")])


@pytest.mark.parametrize("metric", ["coverage", "epitope_vendi"])
def test_default_precluster_is_a_hard_cdr_floor(surface, metric):
    t = pool(); fr, sets = frontier(metric, t, 12, surface, None)       # None -> the default BuilderStrategy()
    assert fr.attrs["builder"]["n_after_precluster"] < len(t) and "cdr_vendi" in fr
    cd = t.set_index("design_id").cdrs
    for ids in sets.values():
        spans = [builder.parse_cdrs(cd[i]) for i in ids]
        D = builder.cdr_distance(spans, spans); np.fill_diagonal(D, 1.0)
        assert D.min() > 0.4


@pytest.mark.parametrize("metric", ["coverage", "epitope_vendi"])
def test_pair_matches_exact_closely(surface, metric):
    t = pool(seed=1); col = "coverage" if metric == "coverage" else "diversity"
    e, _ = frontier(metric, t, 12, surface, BuilderStrategy(precluster=False, swap_heuristic="exact"))
    p, _ = frontier(metric, t, 12, surface, BuilderStrategy(precluster=False, swap_heuristic="pair"))
    e, p = e[e.feasible], p[p.feasible]
    assert (p[col] >= p.tau - 1e-9).all()                                        # every feasible rung meets its floor exactly
    both = e.merge(p, on="tau", suffixes=("_e", "_p"))
    assert len(both) >= 3 and (both.mean_score_p >= both.mean_score_e - 0.01).all()


@pytest.mark.parametrize("metric", ["coverage", "epitope_vendi"])
def test_legacy_strategy_is_the_original_search(surface, metric):
    t = pool(seed=2).drop(columns="cdrs")                                        # legacy needs no CDRs
    fr, sets = frontier(metric, t, 12, surface, BuilderStrategy.legacy())
    assert fr.attrs["builder"]["strategy"]["label"] == "exact" and "cdr_vendi" not in fr
    with pytest.raises(ValueError):
        frontier(metric, t, 12, surface, BuilderStrategy())                       # the default needs CDRs


def test_cdr_max_keeps_floors_and_raises_cdr_vendi(surface):
    t = pool(seed=3, families=60)
    for h in ("pair", "exact"):
        b, _ = frontier("coverage", t, 12, surface, BuilderStrategy(precluster=False, swap_heuristic=h))
        m_, _ = frontier("coverage", t, 12, surface, BuilderStrategy(precluster=False, swap_heuristic=h, cdr_max=True, cdr_max_delta=0.01))
        m = m_[m_.feasible].merge(b[b.feasible], on="tau", suffixes=("", "_b"))
        assert (m.coverage >= m.tau - 1e-9).all() and (m.mean_score >= m.mean_score_b - 0.01 - 1e-9).all()
        assert (m.cdr_vendi >= m.cdr_vendi_b - 1e-9).all() and (m.cdr_vendi > m.cdr_vendi_b + 1e-6).any()


@pytest.mark.parametrize("metric", ["coverage", "epitope_vendi"])
def test_select_and_dual_mode_under_the_default(surface, metric):
    t = pool(seed=4); kw = surface if metric == "coverage" else {}; mod = sc if metric == "coverage" else ev
    floor = 0.5 if metric == "coverage" else 3.0
    s = mod.select_constrained_top_k(t, 12, floor, **kw)
    assert s.feasible and s.diversity >= floor - 1e-9 and s.builder == "cluster0.4+pair" and s.cdr_vendi is not None
    d = mod.select_constrained_top_k(t, 12, min_mean_score=s.mean_score - 0.01, **kw)
    assert d.feasible and d.mean_score >= s.mean_score - 0.01 - 1e-9 and d.diversity >= s.diversity - 1e-9


def test_cli_writes_the_frontier_files_from_design_json(surface, tmp_path):
    t = pool(seed=5); rec = tmp_path / "records"; rec.mkdir(); paths = []
    for i, c in zip(t.design_id, t.cdrs):                                         # CDRs from design.json: sequence + binder_prompt
        c1, c2, c3 = json.loads(c)
        seq, prompt = "QVQL" + c1 + "WGQG" + c2 + "TVSS" + c3, "XXXX" + "#" * 10 + "XXXX" + "#" * 10 + "XXXX" + "#" * 10
        json.dump({"sequence": seq, "binder_prompt": prompt}, open(rec / f"{i}.json", "w")); paths.append(f"records/{i}.json")
    p = tmp_path / "pool.csv"; t.drop(columns="cdrs").assign(design_json=paths).to_csv(p, index=False)
    sc._cli(["frontier", str(p), "--k", "12", "--ref-struct", "toy.cif", "--normalization", "--intersect-epitope-with-sasa",
             "--design-root", str(tmp_path), "--out-prefix", str(tmp_path / "out/frontier")])
    fr = pd.read_csv(tmp_path / "out/frontier_frontier.csv"); sets = json.load(open(tmp_path / "out/frontier_sets.json"))
    info = json.load(open(tmp_path / "out/frontier_builder.json"))
    assert {"tau", "k", "mean_score", "coverage", "feasible", "warm_start", "cdr_vendi"} <= set(fr.columns)
    assert info["strategy"]["label"] == "cluster0.4+pair" and all(len(v) == 12 for v in sets.values())


def test_warm_start_sets_are_mapped_into_the_clustered_pool(surface):
    t = pool(seed=6); fr, sets = frontier("coverage", t, 12, surface, BuilderStrategy(precluster=False))
    grown = pd.concat([t, pool(n=60, seed=7).assign(design_id=lambda d: "n" + d.design_id)], ignore_index=True)
    fr2, sets2 = frontier("coverage", grown, 12, surface, BuilderStrategy(), warm_start_sets=sets)
    assert (fr2.warm_start == "warm_start_sets").any() and all(len(set(v)) == 12 for v in sets2.values())
