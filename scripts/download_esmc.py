"""Download and validate ESM-C on CPU; optionally stage it in the Modal volume.

    python scripts/download_esmc.py
    python scripts/download_esmc.py --modal
"""
import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import snapshot_download

from promera2.utils.esmc_weights import REPOSITORY, REVISION, local_weights, validate_directory


def download(output=None, force=False):
    """Fetch the pinned snapshot, reusing complete local weights when possible."""
    if not force:
        try:
            return validate_directory(output) if output else local_weights()
        except (OSError, ValueError):
            pass
    folder = snapshot_download(
        REPOSITORY, revision=REVISION, local_dir=output, force_download=force,
        allow_patterns=["config.json", "tokenizer*.json", "special_tokens_map.json",
                        "*.safetensors", "*.safetensors.index.json", "LICENSE*", "*.md"],
    )
    return validate_directory(folder)


def upload_to_modal(path, volume_name):
    """Upload resolved files so HF cache symlinks never escape into the volume."""
    import modal
    volume = modal.Volume.from_name(volume_name, create_if_missing=True, version=2)
    destination = "/esmc/esmc_6b"
    with volume.batch_upload(force=True) as batch:
        for file in sorted(path.iterdir()):
            if file.is_file():
                batch.put_file(str(file.resolve()), f"{destination}/{file.name}")
    return {"volume": volume_name, "path": destination}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="local directory; default uses the shared Hugging Face cache")
    parser.add_argument("--force", action="store_true", help="redownload even if complete weights already exist")
    parser.add_argument("--modal", action="store_true", help="also upload weights to the inference Modal volume")
    parser.add_argument("--volume-name", default=os.environ.get("PROMERA2_MODAL_VOLUME", "promera2"),
                        help="Modal volume name (default: promera2 or PROMERA2_MODAL_VOLUME)")
    args = parser.parse_args(argv)
    if args.modal:
        try:
            import modal  # fail before downloading if the requested backend is unavailable
        except ImportError:
            parser.error("Modal setup requires `uv sync --extra modal` and `modal setup`")
    path = download(args.output, args.force)
    shards = sorted(path.glob("*.safetensors"))
    report = {"repository": REPOSITORY, "revision": REVISION, "path": str(path),
              "weight_shards": len(shards), "weight_bytes": sum(p.stat().st_size for p in shards), "ready": True}
    if args.modal:
        report["modal"] = upload_to_modal(path, args.volume_name)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
