"""ESM-C setup and inference cache resolution never require a GPU."""
import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from promera2.utils import esmc_weights as weights
from scripts import download_esmc as setup


@pytest.fixture
def snapshot(tmp_path):
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        (tmp_path / name).write_text("{}")
    names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    for index, name in enumerate(names):
        save_file({f"w{index}": np.ones(1, dtype=np.float32)}, str(tmp_path / name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(zip(("w0", "w1"), names))}))
    return tmp_path


def test_inference_uses_cache_only(monkeypatch, snapshot):
    monkeypatch.delenv("PROMERA2_ESMC_MODEL", raising=False)
    calls = []
    def cached(repo, **kwargs):
        calls.append((repo, kwargs))
        assert kwargs["local_files_only"] is True
        return str(snapshot)
    monkeypatch.setattr(weights, "snapshot_download", cached)
    assert weights.local_weights() == snapshot
    assert calls[0][1]["revision"] == weights.REVISION


def test_complete_explicit_snapshot_never_contacts_hub(monkeypatch, snapshot):
    monkeypatch.setenv("PROMERA2_ESMC_MODEL", str(snapshot))
    monkeypatch.setattr(weights, "snapshot_download", lambda *args, **kwargs: pytest.fail("unexpected network/cache request"))
    assert weights.local_weights() == snapshot
    assert setup.download() == snapshot


def test_partial_snapshot_fails_with_setup_instructions(monkeypatch, snapshot):
    monkeypatch.setenv("PROMERA2_ESMC_MODEL", str(snapshot))
    (snapshot / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="python scripts/download_esmc.py"):
        weights.local_weights()


def test_missing_cache_fails_without_network(monkeypatch):
    monkeypatch.delenv("PROMERA2_ESMC_MODEL", raising=False)
    def missing(*args, **kwargs):
        assert kwargs["local_files_only"] is True
        raise FileNotFoundError("not cached")
    monkeypatch.setattr(weights, "snapshot_download", missing)
    with pytest.raises(FileNotFoundError, match="before starting GPU"):
        weights.local_weights()


def test_explicit_setup_fetches_pinned_snapshot(monkeypatch, snapshot, tmp_path):
    calls = []
    def fetch(repo, **kwargs):
        calls.append(kwargs)
        return str(snapshot)
    monkeypatch.setattr(setup, "snapshot_download", fetch)
    assert setup.download(output=str(tmp_path / "new-folder")) == snapshot
    assert calls[0]["revision"] == weights.REVISION
    assert not calls[0].get("local_files_only", False)


def test_corrupt_shard_has_repair_instructions(snapshot):
    (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"not weights")
    with pytest.raises(ValueError, match="--force"):
        weights.validate_directory(snapshot)


def test_cli_downloads_and_stages_without_shell_commands(monkeypatch, snapshot, capsys):
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace())
    calls = []
    monkeypatch.setattr(setup, "download", lambda output, force: calls.append((output, force)) or snapshot)
    monkeypatch.setattr(setup, "upload_to_modal", lambda path, volume: calls.append((path, volume)) or
                        {"volume": volume, "path": "/esmc/esmc_6b"})
    setup.main(["--modal", "--volume-name", "test-models", "--force"])
    report = json.loads(capsys.readouterr().out)
    assert calls == [(None, True), (snapshot, "test-models")]
    assert report["ready"] and report["weight_shards"] == 2
    assert report["modal"] == {"volume": "test-models", "path": "/esmc/esmc_6b"}


def test_modal_upload_resolves_cache_symlinks(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    blob = tmp_path / "blob"
    blob.write_bytes(b"cached weights")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").symlink_to(blob)
    calls = []
    class Upload:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def put_file(self, source, destination): calls.append((source, destination))
    class Volume:
        @staticmethod
        def from_name(name, **kwargs):
            assert name == "test-models" and kwargs == {"create_if_missing": True, "version": 2}
            return Volume()
        def batch_upload(self, force):
            assert force
            return Upload()
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Volume=Volume))
    assert setup.upload_to_modal(snapshot, "test-models")["path"] == "/esmc/esmc_6b"
    assert calls == [(str(blob), "/esmc/esmc_6b/model.safetensors")]
