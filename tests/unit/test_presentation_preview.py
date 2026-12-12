"""Preview cache identity, reuse and corruption checks without Office."""

import hashlib
import json

import pytest

from presentation_preview import create_preview


def fake_renderer(deck, output, *, timeout):
    assert timeout == 30
    (output / "slide-1.png").write_bytes(b"rendered page")
    (output / "deck.pdf").write_bytes(b"rendered pdf")
    return {"status": "passed", "previews": ["slide-1.png"]}


def test_preview_reused_and_original_untouched(tmp_path):
    deck = tmp_path / "deck.pptx"
    deck.write_bytes(b"original deck")
    preview = tmp_path / "preview"
    record = create_preview(deck, preview, "run", "version", renderer=fake_renderer)
    assert record["status"] == "ready"
    assert record["deck_sha256"] == hashlib.sha256(b"original deck").hexdigest()
    assert deck.read_bytes() == b"original deck"

    def forbidden(*args, **kwargs):
        raise AssertionError("Cached preview must not render again")

    assert create_preview(deck, preview, "run", "version", renderer=forbidden) == record


def test_preview_corruption_and_stale_deck_rejected(tmp_path):
    deck = tmp_path / "deck.pptx"
    deck.write_bytes(b"original")
    preview = tmp_path / "preview"
    create_preview(deck, preview, "run", "version", renderer=fake_renderer)
    (preview / "slide-1.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact validation"):
        create_preview(deck, preview, "run", "version", renderer=fake_renderer)
    deck.write_bytes(b"different")
    with pytest.raises(ValueError, match="no longer matches"):
        create_preview(deck, preview, "run", "version", renderer=fake_renderer)


def test_unavailable_preview_keeps_download_and_can_retry(tmp_path):
    deck = tmp_path / "deck.pptx"
    deck.write_bytes(b"original")
    preview = tmp_path / "preview"
    unavailable = create_preview(deck, preview, "run", "version", renderer=lambda *a, **k: {"status": "unavailable"})
    assert unavailable["status"] == "unavailable" and not unavailable["pages"]
    assert deck.read_bytes() == b"original"
    assert create_preview(deck, preview, "run", "version", renderer=fake_renderer)["status"] == "ready"


def test_preview_rejects_traversal_and_symlinks(tmp_path):
    deck = tmp_path / "deck.pptx"
    deck.write_bytes(b"original")
    output = tmp_path / "preview"
    create_preview(deck, output, "run", "version", renderer=fake_renderer)
    record = json.loads((output / "preview.json").read_text())
    record["artifacts"]["../deck.pptx"] = record["deck_sha256"]
    (output / "preview.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid preview asset"):
        create_preview(deck, output, "run", "version")
    (output / "preview.json").unlink()
    (output / "preview.json").symlink_to(deck)
    with pytest.raises(ValueError, match="Symlink"):
        create_preview(deck, output, "run", "version")


@pytest.mark.parametrize("pages,artifacts", [([], {}), (["slide-2.png"], {}), (["slide-1.png"], {})])
def test_malformed_ready_cache_rejected(tmp_path, pages, artifacts):
    deck = tmp_path / "deck.pptx"
    deck.write_bytes(b"original")
    output = tmp_path / "preview"
    create_preview(deck, output, "run", "version", renderer=fake_renderer)
    record = json.loads((output / "preview.json").read_text())
    record.update(pages=pages, artifacts=artifacts)
    (output / "preview.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match=r"Preview (pages|artifacts)"):
        create_preview(deck, output, "run", "version")
