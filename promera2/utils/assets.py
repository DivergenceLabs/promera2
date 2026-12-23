"""Bundled framework templates and explicit input/reference paths."""
from pathlib import Path

BUNDLED = Path(__file__).resolve().parents[1] / "data" / "benchbench"
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def asset_root():
    return EXAMPLES if (EXAMPLES / "frameworks" / "vhh_frameworks.csv").is_file() else BUNDLED


def framework_pool_file():
    source = EXAMPLES / "frameworks" / "vhh_frameworks.csv"
    return source if source.is_file() else BUNDLED / "frameworks" / "vhh_frameworks.csv"


def asset_file(kind, name, suffix=".cif"):
    if kind not in ("frameworks", "targets") or not name or Path(str(name)).name != str(name) or str(name) in (".", ".."):
        raise ValueError("asset names must be a single framework or target name")
    path = asset_root() / kind / f"{name}{suffix}"
    if not path.is_file():
        raise FileNotFoundError(f"{kind} asset {name!r} not found: {path}; provide the named asset or an explicit path")
    return path


def structure_file(kind, value):
    path = Path(str(value)).expanduser()
    if path.is_file():
        return path.resolve()
    if kind == "frameworks" and path.name == str(value) and path.suffix in ("", ".cif"):
        return asset_file(kind, path.stem)
    raise FileNotFoundError(f"reference structure not found: {path}")


def input_paths(value):
    path = Path(str(value)).expanduser()
    if path.is_file() and path.suffix == ".json":
        return [path.resolve()]
    if path.is_dir():
        files = sorted(path.resolve().glob("*.json"))
        if files:
            return files
    raise FileNotFoundError(f"input={value}: expected an explicit JSON file or folder containing JSON files")


def target_structure_file(name, directory):
    """Resolve a target only inside a user-supplied reference directory."""
    if not directory:
        raise ValueError("target_structure_dir is required to look up a target reference")
    if not name or Path(str(name)).name != str(name) or str(name) in (".", ".."):
        raise ValueError("target reference name must be a single file stem")
    path = Path(directory).expanduser().resolve() / f"{name}.cif"
    if not path.is_file():
        raise FileNotFoundError(f"target reference not found: {path}; predict it and place it in target_structure_dir")
    return path


def target_surface(target_json, target_structure_dir):
    """Target-only rSASA >= .25, mapped to the named input's sequence positions.

    Align source reference sequences to the published construct. Unmodeled
    residues have no surface annotation; point substitutions retain source geometry.
    """
    import json
    import numpy as np
    import biotite.structure as struc
    from biotite.structure.io.pdbx import CIFFile, get_structure
    from biotite.sequence import ProteinSequence
    from tinyprot.structure import Structure
    from .mirror_check import _global_alignment_pairs
    from .diversity.utils import MAX_ASA

    target_file, = input_paths(target_json)
    spec = json.loads(target_file.read_text())
    schema = spec.get("target", spec)
    path = target_structure_file(target_file.stem, target_structure_dir)
    reference = Structure.from_mmcif(str(path), model_num=1)
    mappings = {}
    for chain_name, spec in schema.items():
        chain = reference.chains[chain_name]
        input_idx, ref_idx = _global_alignment_pairs(spec["sequence"], str(chain.seq))
        mappings[chain_name] = {int(chain.ridx[j]): int(i) + 1 for i, j in zip(input_idx, ref_idx)}
    atoms = get_structure(CIFFile.read(path), model=1, use_author_fields=False)
    atoms = atoms[struc.filter_amino_acids(atoms) & (atoms.element != "H")]
    areas = struc.apply_residue_wise(atoms, struc.sasa(atoms, probe_radius=1.4, point_number=500), np.nansum)
    starts = struc.get_residue_starts(atoms)
    surface = []
    for chain, number, residue, area in zip(atoms.chain_id[starts], atoms.res_id[starts], atoms.res_name[starts], areas):
        position = mappings.get(str(chain), {}).get(int(number))
        if position is not None and area / MAX_ASA[ProteinSequence.convert_letter_3to1(residue)] >= .25:
            surface.append(f"{chain}:{position}")
    return surface
