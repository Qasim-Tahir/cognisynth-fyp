"""Local GLiNER configs must survive moving their model tree."""

import json
import sys
import types

import pytest

import kg_v2 as kg


def model_tree(tmp_path):
    head, backbone = tmp_path / "gliner_small", tmp_path / "gliner_backbone"
    head.mkdir()
    backbone.mkdir()
    (head / "gliner_config.json").write_text(json.dumps({"model_name": "/missing/old/mount/gliner_backbone"}))
    (head / "pytorch_model.bin").write_bytes(b"weights")
    (backbone / "config.json").write_text("{}")
    (backbone / "tokenizer_config.json").write_text("{}")
    (backbone / "tokenizer.json").write_text("{}")
    return head, backbone


def test_relocated_tree_passes_resolved_config_to_offline_loader(tmp_path, monkeypatch):
    head, backbone = model_tree(tmp_path)
    original = (head / "gliner_config.json").read_bytes()

    class Model:
        @classmethod
        def from_pretrained(cls, path, *, local_files_only):
            from pathlib import Path

            config = json.loads((Path(path) / "gliner_config.json").read_text())
            assert config["model_name"] == str(backbone)
            assert (Path(path) / "pytorch_model.bin").read_bytes() == b"weights"
            assert local_files_only is True
            return cls()

    monkeypatch.setitem(sys.modules, "gliner", types.SimpleNamespace(GLiNER=Model))
    assert isinstance(kg.load_gliner_local(head), Model)
    assert (head / "gliner_config.json").read_bytes() == original


def test_missing_head_weights_fail_before_loader_import(tmp_path):
    head, _ = model_tree(tmp_path)
    (head / "pytorch_model.bin").unlink()
    with pytest.raises(FileNotFoundError, match=r"weights.*GLINER_MODEL_DIR"):
        kg.load_gliner_local(head)


def test_explicit_backbone_path_is_validated(tmp_path):
    head, _ = model_tree(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"backbone.*GLINER_BACKBONE_DIR"):
        kg.load_gliner_local(head, tmp_path / "absent")
