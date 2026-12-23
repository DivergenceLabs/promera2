"""Surface residues of a reference structure (Shrake-Rupley SASA), cached per structure name.

surface_residues(ref_struct) returns the residues with relative SASA >= 0.25: per-residue SASA (biotite Shrake-Rupley, 1.4 A
probe, 500 points, heavy atoms of standard amino acids) divided by the Tien et al. 2013 theoretical maximum. Labels are the
structure's residue numbers (int) when it has one protein chain, else "<chain>:<number>"; footprints must use the same
numbering. The result is cached as <cache>/<structure file name>.json (cache: $DIVERSITY_CONSTRAINED_TOP_K_SASA_CACHE, default
~/.cache/diversity-constrained-top-k/sasa) together with the structure's SHA-256: the first call for a structure computes and
stores it, later calls reuse it, and a cache entry whose structure has since changed is an error. load_sasa_cache reads an
existing entry and raises if there is none.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

RSASA_MIN, PROBE_RADIUS, POINTS = 0.25, 1.4, 500
MAX_ASA = dict(A=129, R=274, N=195, D=193, C=167, Q=225, E=223, G=104, H=224, I=197, L=201, K=236, M=224, F=240, P=159,
               S=155, T=172, W=285, Y=263, V=174)   # Tien et al. 2013, theoretical


def cache_path(ref_struct) -> Path:
    root = Path(os.environ.get("DIVERSITY_CONSTRAINED_TOP_K_SASA_CACHE",
                               Path.home() / ".cache/diversity-constrained-top-k/sasa"))
    return root / f"{Path(ref_struct).name}.json"


def load_sasa_cache(ref_struct) -> dict:
    """The cached surface of this structure; raises if it was never computed (populate it with surface_residues)."""
    path = cache_path(ref_struct)
    if not path.is_file():
        raise FileNotFoundError(f"no SASA cache for {Path(ref_struct).name} at {path}; provide the reference structure "
                                "(--ref-struct / ref_struct=) to compute it")
    return json.loads(path.read_text())


def _compute(ref_struct) -> dict:
    import numpy as np
    import biotite.structure as struc
    import biotite.structure.io as strucio
    from biotite.sequence import ProteinSequence

    atoms = strucio.load_structure(str(ref_struct), model=1)
    atoms = atoms[struc.filter_amino_acids(atoms) & (atoms.element != "H")]
    per_residue = struc.apply_residue_wise(atoms, struc.sasa(atoms, probe_radius=PROBE_RADIUS, point_number=POINTS),
                                           np.nansum)
    starts = struc.get_residue_starts(atoms)
    chains, numbers, names = atoms.chain_id[starts], atoms.res_id[starts], atoms.res_name[starts]
    single = len(set(chains)) == 1
    residues, rsasa = [], {}
    for chain, number, name, area in zip(chains, numbers, names, per_residue):
        label = int(number) if single else f"{chain}:{int(number)}"
        residues.append(label)
        rsasa[str(label)] = round(float(area) / MAX_ASA[ProteinSequence.convert_letter_3to1(name)], 4)
    return {"structure": Path(ref_struct).name, "structure_sha256": hashlib.sha256(Path(ref_struct).read_bytes()).hexdigest(),
            "method": f"Shrake-Rupley, probe {PROBE_RADIUS} A, {POINTS} points, relative to Tien 2013, rSASA >= {RSASA_MIN}",
            "residues": residues, "rsasa": rsasa,
            "surface": [label for label in residues if rsasa[str(label)] >= RSASA_MIN]}


def surface_residues(ref_struct) -> dict:
    """Populate (first call) or reuse the SASA cache of a reference structure; returns the cache entry."""
    path, digest = cache_path(ref_struct), hashlib.sha256(Path(ref_struct).read_bytes()).hexdigest()
    if path.is_file():
        entry = json.loads(path.read_text())
        if entry["structure_sha256"] != digest:
            raise ValueError(f"SASA cache {path} was computed for a different {Path(ref_struct).name}; "
                             "remove it or rename the structure")
        return entry
    entry = _compute(ref_struct)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry))
    tmp.replace(path)
    return entry
