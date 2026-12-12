import subprocess
from pathlib import Path

from pptx import Presentation

from scripts.presentation_qa import render_qa


def test_timeout_is_reported_and_profiles_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.presentation_qa.shutil.which", lambda name: "/bin/" + name)
    deck = tmp_path / "source.pptx"
    p = Presentation()
    p.slides.add_slide(p.slide_layouts[6])
    p.save(deck)
    original = deck.read_bytes()
    profiles = []

    def runner(args, **kwargs):
        assert kwargs["timeout"] == 2
        if "--headless" in args:
            profile = next(a for a in args if a.startswith("-env:"))
            profiles.append(profile)
            assert Path(profile.split("file://")[1]).parent.is_dir()
            raise subprocess.TimeoutExpired(args, 2)
        return subprocess.CompletedProcess(args, 0, "Arial|/fonts/Arial.ttf", "")

    for i in range(2):
        report = render_qa(deck, tmp_path / str(i), timeout=2, runner=runner)
        assert report["status"] == "unavailable"
        assert any("TimeoutExpired" in w for w in report["warnings"])
        assert (tmp_path / str(i) / "qa.json").exists()
    assert profiles[0] != profiles[1]
    assert all(not Path(p.split("file://")[1]).parent.exists() for p in profiles)
    assert deck.read_bytes() == original


def test_missing_office_does_not_destroy_deck(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.presentation_qa.shutil.which", lambda name: None)
    deck = tmp_path / "deck.pptx"
    p = Presentation()
    p.slides.add_slide(p.slide_layouts[6])
    p.save(deck)
    report = render_qa(deck, tmp_path / "qa")
    assert report["status"] == "unavailable" and deck.exists()
