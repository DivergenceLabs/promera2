"""Build IMGT-numbered whole-binder contact-pair features for pose Vendi.

The expensive antibody numbering is performed once per unique sequence and cached.
Each pose is the consensus set of (target residue, IMGT binder position) pairs from
the whole-binder critic ``contacts`` maps; CDR-only contact maps are never used.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


def _imgt_label(position) -> str:
    number, insertion = position
    return f"{int(number)}{str(insertion).strip()}"


def labels_from_anarcii(sequence: str, record: dict) -> list[str | None]:
    """Map one-based raw sequence positions to IMGT labels from one ANARCII record."""
    if record.get("error"):
        raise ValueError(f"ANARCII failed: {record['error']}")
    if record.get("chain_type") != "H":
        raise ValueError(f"expected a VHH/heavy variable domain, got chain type {record.get('chain_type')!r}")
    if record.get("scheme") not in (None, "imgt"):
        raise ValueError(f"expected IMGT numbering, got {record.get('scheme')!r}")
    labels: list[str | None] = [None] * len(sequence)
    raw_index = int(record.get("query_start") or 0)
    for position, amino_acid in record.get("numbering") or []:
        if amino_acid == "-":
            continue
        if raw_index >= len(sequence):
            raise ValueError("ANARCII numbering extends beyond the binder sequence")
        if sequence[raw_index] != amino_acid:
            raise ValueError(
                f"ANARCII residue mismatch at raw position {raw_index + 1}: "
                f"sequence={sequence[raw_index]!r}, numbering={amino_acid!r}"
            )
        labels[raw_index] = _imgt_label(position)
        raw_index += 1
    return labels


def number_imgt_sequences(sequences: list[str]) -> tuple[dict[str, list[str | None]], str]:
    """Number unique sequences in one ANARCII batch; return sequence -> raw-position labels and package version."""
    from anarcii import Anarcii

    unique = list(dict.fromkeys(sequences))
    model = Anarcii(seq_type="antibody", mode="accuracy", cpu=True, verbose=False)
    results = model.number(unique)
    records = list(results.values())
    if len(records) != len(unique):
        raise ValueError(f"ANARCII returned {len(records)} records for {len(unique)} sequences")
    numbered = {sequence: labels_from_anarcii(sequence, record) for sequence, record in zip(unique, records)}
    return numbered, importlib.metadata.version("anarcii")


def _partner_position(partner) -> int:
    if isinstance(partner, bool):
        raise ValueError("binder contact position cannot be boolean")
    if isinstance(partner, int):
        return partner
    text = str(partner)
    try:
        return int(text.rsplit(":", 1)[-1])
    except ValueError as error:
        raise ValueError(f"invalid binder contact partner {partner!r}") from error


def whole_binder_contact_pairs(record: dict, probability_threshold: float = 0.7,
                               min_critics: int = 3) -> list[tuple[str, int]]:
    """Consensus raw contact pairs from whole-binder critic maps.

    A pair is retained when its contact probability is at least the threshold in
    at least ``min_critics`` distinct critics. ``cdr_contacts`` are ignored.
    """
    heroes = record.get("scores") or record.get("heroes") or {}
    if len(heroes) < min_critics:
        raise ValueError(f"need at least {min_critics} critic records, found {len(heroes)}")
    counts: Counter[tuple[str, int]] = Counter()
    for hero in heroes.values():
        present = set()
        for target_residue, datum in (hero.get("contacts") or {}).items():
            probability, partner = datum.get("probability"), datum.get("partner")
            if probability is not None and partner is not None and float(probability) >= probability_threshold:
                present.add((str(target_residue), _partner_position(partner)))
        counts.update(present)
    return sorted((pair for pair, count in counts.items() if count >= min_critics), key=lambda x: (x[0], x[1]))


def imgt_pose_contacts(raw_pairs: list[tuple[str, int]], labels: list[str | None]) -> list[tuple[str, str]]:
    """Replace raw one-based binder positions with IMGT positions."""
    pose = set()
    for target_residue, binder_position in raw_pairs:
        if not 1 <= binder_position <= len(labels):
            raise ValueError(f"binder contact position {binder_position} outside sequence length {len(labels)}")
        label = labels[binder_position - 1]
        if label is None:
            raise ValueError(f"contacting binder position {binder_position} was not assigned an IMGT number")
        pose.add((str(target_residue), label))
    return sorted(pose)


def _load_cache(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {"schema": 1, "scheme": "imgt", "records": {}}
    cache = json.loads(path.read_text())
    if cache.get("schema") != 1 or cache.get("scheme") != "imgt":
        raise ValueError("unsupported IMGT numbering cache schema")
    return cache


def build_pose_features(designs, *, design_json_col="design_json", design_root=None,
                        probability_threshold=0.7, min_critics=3, cache_path=None) -> pd.DataFrame:
    """Return the input table with binder_sequence, imgt_numbering and pose_contacts columns."""
    table = designs.copy() if isinstance(designs, pd.DataFrame) else pd.read_csv(designs)
    if design_json_col not in table.columns:
        raise KeyError(f"missing {design_json_col!r} column")
    root = Path(design_root) if design_root else Path.cwd()
    records, sequences = [], []
    for value in table[design_json_col]:
        path = Path(value); path = path if path.is_absolute() else root / path
        record = json.loads(path.read_text())
        sequence = str(record.get("sequence", "")).strip().upper()
        if not sequence:
            raise ValueError(f"design record {path} has no binder sequence")
        records.append(record); sequences.append(sequence)

    cache_file = Path(cache_path) if cache_path else None
    cache = _load_cache(cache_file)
    missing = list(dict.fromkeys(sequence for sequence in sequences if sequence_sha256(sequence) not in cache["records"]))
    if missing:
        numbered, version = number_imgt_sequences(missing)
        cache["anarcii_version"] = version
        for sequence, labels in numbered.items():
            cache["records"][sequence_sha256(sequence)] = {"sequence": sequence, "labels": labels}
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(cache, indent=1) + "\n")

    labels, poses = [], []
    for sequence, record in zip(sequences, records):
        item = cache["records"][sequence_sha256(sequence)]
        if item["sequence"] != sequence:
            raise ValueError("sequence hash collision in IMGT numbering cache")
        numbering = item["labels"]
        raw_pairs = whole_binder_contact_pairs(record, probability_threshold, min_critics)
        labels.append(json.dumps(numbering, separators=(",", ":")))
        poses.append(json.dumps(imgt_pose_contacts(raw_pairs, numbering), separators=(",", ":")))
    return table.assign(binder_sequence=sequences, imgt_numbering=labels, pose_contacts=poses)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("designs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--design-json-col", default="design_json")
    parser.add_argument("--design-root")
    parser.add_argument("--probability-threshold", type=float, default=0.7)
    parser.add_argument("--min-critics", type=int, default=3)
    parser.add_argument("--cache", required=True, help="persistent sequence-hash -> IMGT numbering JSON")
    parser.add_argument("--provenance", help="default: <out>.provenance.json")
    args = parser.parse_args(argv)
    out = build_pose_features(args.designs, design_json_col=args.design_json_col, design_root=args.design_root,
                              probability_threshold=args.probability_threshold, min_critics=args.min_critics,
                              cache_path=args.cache)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    provenance = Path(args.provenance or f"{args.out}.provenance.json")
    provenance.write_text(json.dumps({
        "schema": 1, "input": args.designs, "output": args.out, "cache": args.cache,
        "numbering_scheme": "imgt", "anarcii_version": _load_cache(Path(args.cache)).get("anarcii_version"),
        "contact_source": "scores[*].contacts (historical heroes[*].contacts also accepted)", "probability_threshold": args.probability_threshold,
        "min_critics": args.min_critics, "rows": len(out), "unique_sequences": out.binder_sequence.nunique(),
    }, indent=1) + "\n")
    print(json.dumps({"rows": len(out), "unique_sequences": out.binder_sequence.nunique(), "out": args.out}))


if __name__ == "__main__":
    main()
