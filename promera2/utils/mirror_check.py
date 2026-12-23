"""Mirror checks for reference-anchored contact maps and sampled protein coordinates.

The trunk heuristic uses full P(distance < 12 A) > 0.5 contact pairs.
The diffusion check uses backbone phi signs in the VHH and target
chains, without coordinate references or trunk agreement.
"""
from collections import Counter
from functools import lru_cache
from typing import Any

import numpy as np
from tinyprot.structure import Structure

POSITIVE_PHI_FRACTION = 0.2           # of the counted residues of a protein chain: not glycine, not the first residue
POSITIVE_PHI_STRETCH = 40             # consecutive counted residues
POSITIVE_PHI_STRETCH_FRACTION = 0.25  # of the counted residues in one stretch
POSITIVE_PHI_MIN_RESIDUES = 20        # counted residues that a chain needs to be called


def orthogonal_rmsd(moving: np.ndarray, fixed: np.ndarray, determinant: int) -> float:
    moving = moving - moving.mean(axis=0)
    fixed = fixed - fixed.mean(axis=0)
    u, _, vt = np.linalg.svd(moving.T @ fixed, full_matrices=False)
    rotation = u @ vt
    if np.linalg.det(rotation) * determinant < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    residual = moving @ rotation - fixed
    return float(np.sqrt(np.mean(np.einsum("ij,ij->i", residual, residual))))


def grouped_centroids(group_ids: np.ndarray, coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique, inverse = np.unique(group_ids, return_inverse=True)
    sums = np.zeros((len(unique), 3), dtype=np.float64)
    np.add.at(sums, inverse, coordinates)
    counts = np.bincount(inverse).astype(np.float64)
    return unique, sums / counts[:, None]


def score_pairs(pairs: list[list[int]], parent_xyz: np.ndarray, target_xyz: np.ndarray) -> dict[str, Any]:
    array = np.asarray(pairs, dtype=np.int64)
    if array.size == 0:
        array = np.empty((0, 2), dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("each contact map must be a list of [binder_index, target_index] pairs")
    binder, target = array[:, 0], array[:, 1]
    keep = ((binder >= 0) & (binder < len(parent_xyz)) &
            (target >= 0) & (target < len(target_xyz)))
    binder, target = binder[keep], target[keep]
    binder_ids, target_patch = grouped_centroids(binder, target_xyz[target])
    target_ids, binder_patch = grouped_centroids(target, parent_xyz[binder])
    if len(binder_ids) < 4 or len(target_ids) < 4:
        return {
            "mapped_pairs": int(len(binder)),
            "mapped_binder_residues": int(len(binder_ids)),
            "mapped_target_residues": int(len(target_ids)),
            "binder_collapsed_score": None,
            "target_collapsed_score": None,
            "score": None,
            "call": "invalid",
        }
    binder_moving = parent_xyz[binder_ids]
    target_fixed = target_xyz[target_ids]
    binder_score = (orthogonal_rmsd(binder_moving, target_patch, +1) -
                    orthogonal_rmsd(binder_moving, target_patch, -1))
    target_score = (orthogonal_rmsd(binder_patch, target_fixed, +1) -
                    orthogonal_rmsd(binder_patch, target_fixed, -1))
    score = (binder_score + target_score) / 2.0
    return {
        "mapped_pairs": int(len(binder)),
        "mapped_binder_residues": int(len(binder_ids)),
        "mapped_target_residues": int(len(target_ids)),
        "binder_collapsed_score": binder_score,
        "target_collapsed_score": target_score,
        "score": score,
        "call": "flipped" if score > 0 else "normal",
    }



def policy(cfg):
    value = str(cfg.scoring.get("mirror_filter", {}).get("policy", "none"))
    if value not in ("diffusion", "trunk", "none"):
        raise ValueError("scoring.mirror_filter.policy must be diffusion, trunk or none")
    return value


@lru_cache(maxsize=64)
def reference_trace(path, chain_name, sequence):
    structure = Structure.from_mmcif(path, model_num=1)
    chains = list(structure.chains.values()) if not chain_name else [structure.chains[chain_name]]
    chains = [chain for chain in chains if "polypeptide(L)" in chain.type]
    if len(chains) != 1:
        raise ValueError(f"{path}: specify an exact protein chain for the mirror reference")
    chain = chains[0]
    if chain.seq != sequence or len(chain.coords) != len(sequence):
        raise ValueError(f"{path}: mirror reference must contain the full exact sequence in input order")
    if not (chain.aname[:, 1] == "CA").all() or not chain.mask[:, 1].all():
        raise ValueError(f"{path}: mirror reference needs every C-alpha")
    return np.asarray(chain.coords[:, 1], dtype=np.float64)


def parent_reference(record, cfg):
    """Resolve and validate the exact parent framework for the trunk heuristic."""
    settings = cfg.scoring.mirror_filter
    framework = record.get("framework")
    parent = settings.get("framework_structures", {}).get(framework) if framework else None
    parent = parent or settings.get("binder_structure")
    from .assets import asset_file, structure_file
    if not parent:
        if not framework:
            raise ValueError("binder needs its parent framework name or an explicit binder_structure")
        directory = cfg.get("framework_structure_dir")
        if directory:
            from pathlib import Path
            if Path(framework).name != framework or framework in (".", ".."):
                raise ValueError("framework must be a single file stem")
            parent = Path(directory).expanduser().resolve() / f"{framework}.cif"
            if not parent.is_file():
                raise FileNotFoundError(f"parent framework reference not found: {parent}")
        else:
            parent = asset_file("frameworks", framework)
    parent = structure_file("frameworks", parent)
    # Framework CDR identities may differ; the immutable parent must have the same
    # length and fixed framework residues, rather than the designed CDR sequence.
    chain_name = settings.get("binder_chain")
    sequence, parent_xyz = framework_reference(str(parent), chain_name)
    prompt = record.get("binder_prompt", record["sequence"])
    if len(sequence) != len(prompt) or any(p != "#" and p != s for p, s in zip(prompt, sequence)):
        raise ValueError(f"{parent}: binder reference differs from exact parent framework {framework!r} or CDR lengths")
    return sequence, parent_xyz


def target_reference(target, cfg, name=None):
    settings = cfg.scoring.mirror_filter
    target_path = settings.get("target_structure")
    if not target_path and name:
        from .assets import target_structure_file
        target_path = (name if str(name).endswith((".cif", ".cif.gz"))
                       else target_structure_file(name, cfg.get("target_structure_dir")))
    if not target_path:
        raise ValueError("trunk mirror filtering needs an explicit mirror_filter.target_structure or target_structure_dir and target name")
    from .assets import structure_file
    target_path = structure_file("targets", target_path)
    chain_map = settings.get("target_chain_map", {})
    target_xyz = np.concatenate([reference_trace(str(target_path), str(chain_map.get(name, name)), spec["sequence"])
                                 for name, spec in target.items()])
    return target_xyz


def heuristic_call(pairs, record, target, cfg):
    _, parent_xyz = parent_reference(record, cfg)
    return score_pairs(pairs, parent_xyz, target_reference(target, cfg, record.get("input", {}).get("structure") or record.get("target")))


def consensus(scores):
    calls = [value["mirror_trunk"]["call"] for value in scores.values()]
    flipped, normal = calls.count("flipped"), calls.count("normal")
    all_normal = bool(calls) and normal == len(calls)
    call = "normal" if all_normal else "mixed" if flipped and normal else "flipped" if flipped else "unresolved"
    return {"policy": "trunk", "consensus_call": call, "all_critics_normal": all_normal,
            "flipped_critics": flipped, "normal_critics": normal, "invalid_critics": calls.count("invalid")}


# Sequence alignment used by target surface mapping.
def _global_alignment_pairs(reference: str, query: str) -> tuple[np.ndarray, np.ndarray]:
    """Needleman-Wunsch index pairs; deterministic and dependency-free."""
    n, m = len(reference), len(query)
    match, mismatch, gap = 2.0, -1.0, -4.0
    score = np.empty((n + 1, m + 1), dtype=float)
    trace = np.zeros((n + 1, m + 1), dtype=np.uint8)
    score[:, 0] = np.arange(n + 1) * gap
    score[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            candidates = (
                score[i - 1, j - 1] + (match if reference[i - 1] == query[j - 1] else mismatch),
                score[i - 1, j] + gap,
                score[i, j - 1] + gap,
            )
            # np.argmax returns the first maximum: diagonal, then deletion, then insertion.
            direction = int(np.argmax(candidates))
            score[i, j] = candidates[direction]
            trace[i, j] = direction
    ref_indices, query_indices = [], []
    i, j = n, m
    while i or j:
        direction = int(trace[i, j]) if i and j else (1 if i else 2)
        if direction == 0:
            ref_indices.append(i - 1)
            query_indices.append(j - 1)
            i -= 1
            j -= 1
        elif direction == 1:
            i -= 1
        else:
            j -= 1
    return np.asarray(ref_indices[::-1]), np.asarray(query_indices[::-1])


def positive_phi(backbone: np.ndarray) -> np.ndarray:
    """Whether phi is positive, for every residue but the first; backbone holds N, CA and C: (residues, 3, 3)."""
    n, ca, c = backbone[:, 0], backbone[:, 1], backbone[:, 2]
    # phi is the dihedral C(i-1), N(i), CA(i), C(i); it has the sign of this triple product
    return np.einsum("ij,ij->i", n[1:] - c[:-1], np.cross(ca[1:] - n[1:], c[1:] - ca[1:])) > 0


def chain_phi_handedness(chain, *, check_segments=True) -> dict[str, Any] | None:
    """Call a protein chain from non-glycine phi signs; return None when it cannot be checked.

    The first residue has no phi. Require at least 20 counted residues; flip above
    20% positive phi overall, or (when check_segments is enabled) 25% within
    any 40 consecutive counted residues.
    """
    counted = chain.rname[1:] != "GLY"
    if ("polypeptide(L)" not in chain.type or counted.sum() < POSITIVE_PHI_MIN_RESIDUES
            or not (chain.aname[:, :3] == ("N", "CA", "C")).all()):
        return None
    positive = positive_phi(np.asarray(chain.coords[:, :3], dtype=np.float64))[counted]
    length = min(POSITIVE_PHI_STRETCH, len(positive))
    stretch = float(np.convolve(positive, np.ones(length), "valid").max()) / length
    fraction = float(positive.mean())
    flipped = fraction > POSITIVE_PHI_FRACTION or (check_segments and stretch > POSITIVE_PHI_STRETCH_FRACTION)
    return {"positive_phi_fraction": round(fraction, 3), "stretch_positive_phi_fraction": round(stretch, 3),
            "handedness": "flipped" if flipped else "normal"}


def target_chain_handedness(struct, binder_chain: str) -> dict[str, Any]:
    """Apply the phi check to target chains, excluding the binder and uncheckable chains."""
    chains = {name: result for name, chain in struct.chains.items()
              if name != binder_chain and (result := chain_phi_handedness(chain)) is not None}
    flipped = any(chain["handedness"] == "flipped" for chain in chains.values())
    return {"target_handedness": "flipped" if flipped else "normal", "target_chains": chains}


def classify_hero_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Any reflected sample rejects the critic, irrespective of trunk predictions."""
    flipped_targets = sum(row.get("target_handedness") == "flipped" for row in rows)
    flipped_binder_phi = sum((row.get("binder_phi") or {}).get("handedness") == "flipped" for row in rows)
    counts = Counter("flipped" if row.get("target_handedness") == "flipped"
                     or (row.get("binder_phi") or {}).get("handedness") == "flipped"
                     else row["sample_handedness"] for row in rows)
    call = ("flipped" if counts["flipped"] else
            "normal" if rows and counts["normal"] == len(rows) else "unresolved")
    return {"design_name": rows[0]["design_name"] if rows else "candidate",
            "hero": rows[0]["hero"] if rows else None,
            "sample_call": call, "normal_samples": counts["normal"],
            "flipped_samples": counts["flipped"], "flipped_target_samples": flipped_targets,
            "flipped_binder_phi_samples": flipped_binder_phi,
            "unresolved_samples": len(rows) - counts["normal"] - counts["flipped"],
            "evidence_category": "any_reflected_sample" if counts["flipped"] else
                                 "all_samples_normal" if call == "normal" else "unresolved_samples"}


def classify_design_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["sample_call"] for row in rows)
    all_normal = bool(rows) and counts["normal"] == len(rows)
    call = "flipped" if counts["flipped"] else "normal" if all_normal else "unresolved"
    return {"design_name": rows[0]["design_name"] if rows else "candidate",
            "design_call": call, "critics_observed": len(rows),
            "normal_critics": counts["normal"], "flipped_critics": counts["flipped"],
            "unresolved_critics": len(rows) - counts["normal"] - counts["flipped"],
            "all_critics_normal": all_normal}


@lru_cache(maxsize=16)
def framework_reference(path, chain_name):
    structure = Structure.from_mmcif(str(path), model_num=1)
    chains = [structure.chains[chain_name]] if chain_name else list(structure.chains.values())
    chains = [chain for chain in chains if "polypeptide(L)" in chain.type]
    if len(chains) != 1:
        raise ValueError("mirror reference needs one protein chain or mirror_filter.binder_chain")
    chain = chains[0]
    usable = (chain.aname == "CA") & chain.mask
    if usable.sum() < 4 or usable.sum() != len(chain.seq):
        raise ValueError("mirror reference needs a complete VHH C-alpha trace")
    return str(chain.seq), np.asarray(chain.coords[usable], dtype=float)


def authoritative_samples(structs, cfg, binder_chain):
    """Check VHH and target phi signs without coordinate references or trunk agreement."""
    diagnostics = []
    for index, struct in enumerate(structs):
        binder_phi = chain_phi_handedness(struct.chains[binder_chain], check_segments=False)
        diagnostics.append({"sample_index": index, "seed": int(cfg.scoring.seed),
                            "sample_handedness": binder_phi["handedness"] if binder_phi else "unresolved",
                            "binder_phi": binder_phi, **target_chain_handedness(struct, binder_chain)})
    return diagnostics


def authoritative_summary(samples, name):
    rows = [{**sample, "design_name": "candidate", "hero": name} for sample in samples]
    summary = classify_hero_group(rows)
    summary.pop("design_name")
    summary.pop("hero")
    return {**summary, "samples": samples}


def validate_references(cfg, input_specs=None):
    """CPU preflight for every possible parent and target, before model loading."""
    if policy(cfg) != "trunk":
        return
    from pathlib import Path
    import json
    if input_specs is None:
        from .assets import input_paths
        input_specs = {path.stem: json.loads(path.read_text()) for path in input_paths(cfg.input)}
    design = "design" in cfg and "refine" not in cfg
    if design:
        from promera2.inference.nanobody_design import load_frameworks
        for framework in load_frameworks(cfg.sampling.framework_pool):
            parent_reference({"framework": framework["name"], "binder_prompt": framework["prompt"],
                              "sequence": framework["prompt"].replace("#", "A")}, cfg)
    named_specs = input_specs.items() if isinstance(input_specs, dict) else ((None, spec) for spec in input_specs)
    for target_name, spec in named_specs:
        target = spec.get("target", spec)
        if not design:
            binders = spec.get("binders", {"input": spec.get("binder", {})})
            for binder in binders.values():
                parent_reference({"framework": binder.get("framework"), "sequence": binder["sequence"],
                                  "binder_prompt": binder.get("prompt", binder["sequence"])}, cfg)
        if policy(cfg) == "trunk":
            target_reference(target, cfg, spec.get("structure") or target_name)
