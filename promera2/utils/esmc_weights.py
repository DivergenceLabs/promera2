"""Prepare ESM-C on CPU; GPU inference only consumes complete local weights."""
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open, SafetensorError

REPOSITORY = "biohub/ESMC-6B"
REVISION = "af1602ba7406f521b11bf8f81d52af378cde09e4"
SETUP = "python scripts/download_esmc.py"


def validate_directory(directory):
    path = Path(directory).expanduser().resolve()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        file = path / name
        if not file.is_file():
            raise FileNotFoundError(f"Incomplete ESM-C weights: {file}. Run `{SETUP}` before starting GPU work.")
        json.loads(file.read_text())
    index = path / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = ["model.safetensors"]
    if not names:
        raise ValueError(f"ESM-C weight index is empty: {index}")
    for name in names:
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("ESM-C weight index contains an invalid shard path")
        shard = path / name
        if not shard.is_file() or not shard.stat().st_size:
            raise FileNotFoundError(f"Missing ESM-C shard: {shard}. Run `{SETUP}` before starting GPU work.")
        try:
            with safe_open(shard, framework="pt", device="cpu") as handle:
                if not list(handle.keys()):
                    raise ValueError(f"Empty ESM-C shard: {shard}")
        except SafetensorError as error:
            raise ValueError(f"Invalid ESM-C shard: {shard}. Repair with `{SETUP} --force`.") from error
    return path


def local_weights(repository=REPOSITORY):
    """Never access the network from inference, including for cache resolution."""
    override = os.environ.get("PROMERA2_ESMC_MODEL")
    if override:
        return validate_directory(override)
    if Path(repository).expanduser().is_dir():
        return validate_directory(repository)
    try:
        folder = snapshot_download(repository, revision=REVISION if repository == REPOSITORY else None,
                                   local_files_only=True)
    except OSError as error:
        raise FileNotFoundError(f"ESM-C is not downloaded. Run `{SETUP}` on CPU before starting GPU work, "
                                "or set PROMERA2_ESMC_MODEL to a complete local snapshot.") from error
    return validate_directory(folder)
