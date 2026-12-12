"""
parse_cache (FYP-46): the Docling conversion cache and the vision-LLM answer cache. Keys must change
with every input that changes the output; bad or partial entries must miss; failures are not cached.
No PDF is converted and no LLM is called (StubLLM).
"""

from __future__ import annotations

import gzip
import json

import pytest
from docling_core.types.doc import DocItemLabel, ImageRef
from PIL import Image
from pydantic import BaseModel

import parse_cache as pc
import richy_v2 as rv
from llm_client import LLMUnavailable
from tests.fixtures.docs import H, new_doc, prov
from tests.fixtures.fakes import StubLLM

VERSIONS = {"docling": "2.132.0", "docling-core": "2.99.0"}


class Answer(BaseModel):
    value: str


def page_doc(pages: int = 2):
    d = new_doc("cached", pages=pages)
    for p in d.pages.values():
        p.image = ImageRef.from_pil(Image.new("RGB", (60, int(H)), "white"), dpi=72)
    d.add_text(label=DocItemLabel.TEXT, text="Body text 12.5", prov=prov(1, 10, 40))
    return d


# ─────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("raw", "mode"), [(None, "on"), ("", "on"), ("ON", "on"), (" refresh ", "refresh"), ("off", "off")]
)
def test_cache_mode_reads_richy_cache(raw, mode):
    assert pc.cache_mode({} if raw is None else {"RICHY_CACHE": raw}) == mode


def test_cache_mode_rejects_unknown_values():
    with pytest.raises(SystemExit, match="RICHY_CACHE"):
        pc.cache_mode({"RICHY_CACHE": "sometimes"})


def test_cache_dir_defaults_under_scratch(tmp_path):
    assert pc.cache_dir({}) == pc.CACHE_DIR_DEFAULT
    assert pc.cache_dir({"RICHY_CACHE_DIR": " "}) == pc.CACHE_DIR_DEFAULT
    assert pc.cache_dir({"RICHY_CACHE_DIR": str(tmp_path)}) == tmp_path


def test_package_versions_marks_missing_packages():
    v = pc.package_versions(("pydantic", "surely-not-installed-xyz"))
    assert v["pydantic"] != "absent" and v["surely-not-installed-xyz"] == "absent"


def test_sha256_file_hashes_content(tmp_path):
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(b"%PDF one")
    b.write_bytes(b"%PDF one")
    assert pc.sha256_file(a) == pc.sha256_file(b)
    b.write_bytes(b"%PDF two")
    assert pc.sha256_file(a) != pc.sha256_file(b)


def test_conversion_key_changes_with_pdf_options_and_versions():
    base = pc.conversion_key("aa", rv.conversion_options(True), VERSIONS)
    assert base == pc.conversion_key("aa", dict(reversed(list(rv.conversion_options(True).items()))), VERSIONS)
    assert base != pc.conversion_key("bb", rv.conversion_options(True), VERSIONS)
    assert base != pc.conversion_key("aa", rv.conversion_options(False), VERSIONS)
    assert base != pc.conversion_key("aa", {**rv.conversion_options(True), "images_scale": 2.0}, VERSIONS)
    assert base != pc.conversion_key("aa", rv.conversion_options(True), {**VERSIONS, "docling": "2.133.0"})


# ─────────────────────────────────────────────
# Conversion cache
# ─────────────────────────────────────────────
def test_conversion_round_trip_keeps_page_images(tmp_path):
    cache, doc = pc.ConversionCache(tmp_path), page_doc()
    assert cache.load("k") is None
    path = cache.store("k", doc, {"pdf": "x.pdf"})
    assert path == tmp_path / "docling" / "k.json.gz" and not list(path.parent.glob(".*.tmp"))
    back = cache.load("k")
    assert back.export_to_dict() == doc.export_to_dict()
    assert all(p.image.pil_image.size == (60, int(H)) for p in back.pages.values())


def test_conversion_refresh_ignores_entries_and_off_never_writes(tmp_path):
    pc.ConversionCache(tmp_path).store("k", page_doc())
    assert pc.ConversionCache(tmp_path, "refresh").load("k") is None
    assert pc.ConversionCache(tmp_path, "off").load("k") is None
    assert pc.ConversionCache(tmp_path, "off").store("other", page_doc()) is None
    assert not (tmp_path / "docling" / "other.json.gz").exists()
    assert pc.ConversionCache(tmp_path, "refresh").store("k", page_doc(3)) is not None
    assert len(pc.ConversionCache(tmp_path).load("k").pages) == 3


def _rewrite(path, edit):
    entry = json.loads(gzip.decompress(path.read_bytes()))
    edit(entry)
    path.write_bytes(gzip.compress(json.dumps(entry).encode()))


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda p: p.write_bytes(p.read_bytes()[:200]),  # truncated
        lambda p: _rewrite(p, lambda e: e.update(format=pc.FORMAT + 1)),
        lambda p: _rewrite(p, lambda e: e.update(key="another")),
        lambda p: _rewrite(p, lambda e: e["meta"].update(pages=5)),
        lambda p: _rewrite(p, lambda e: e["doc"]["pages"]["1"].update(image=None)),
        lambda p: _rewrite(p, lambda e: e.update(doc={"not": "a document"})),
    ],
)
def test_bad_conversion_entries_miss_and_are_deleted(tmp_path, corrupt):
    cache = pc.ConversionCache(tmp_path)
    path = cache.store("k", page_doc())
    corrupt(path)
    assert cache.load("k") is None and not path.exists()


def test_atomic_write_uses_the_umask_mode_not_mkstemps_0600(tmp_path):
    path = tmp_path / "out.md"
    pc.write_atomic(path, b"x")
    assert path.read_bytes() == b"x" and path.stat().st_mode & 0o777 == 0o666 & ~pc._UMASK


def test_atomic_write_leaves_nothing_behind_on_failure(tmp_path, monkeypatch):
    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(pc.os, "replace", boom)
    with pytest.raises(OSError):
        pc.write_atomic(tmp_path / "x" / "entry.json", b"{}")
    assert list((tmp_path / "x").iterdir()) == []


def test_convert_cached_converts_once_per_key(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    calls = []

    def fake_convert(path, ocr=True):
        calls.append(ocr)
        return page_doc()

    monkeypatch.setattr(rv, "convert_pdf", fake_convert)
    cache = pc.ConversionCache(tmp_path / "cache")
    doc1, first = rv.convert_cached(pdf, True, cache)
    doc2, second = rv.convert_cached(pdf, True, cache)
    assert calls == [True] and not first["hit"] and second["hit"] and first["key"] == second["key"]
    assert doc2.export_to_dict() == doc1.export_to_dict()
    _, other = rv.convert_cached(pdf, False, cache)  # OCR off is a different conversion
    assert calls == [True, False] and not other["hit"]
    pdf.write_bytes(b"%PDF-1.4 edited")
    _, edited = rv.convert_cached(pdf, True, cache)
    assert calls == [True, False, True] and not edited["hit"]


# ─────────────────────────────────────────────
# Vision-LLM cache
# ─────────────────────────────────────────────
def cached(tmp_path, replies, mode="on", identity=("stub:model",)):
    stub = StubLLM(replies)
    return stub, pc.CachedLLM(stub, tmp_path, mode, identity=list(identity))


def ask(llm, prompt="Describe.", images=(b"img",), schema=Answer, system="sys", max_tokens=100):
    return llm.generate(prompt, system=system, images=list(images), schema=schema, max_tokens=max_tokens)


def test_vlm_answer_is_reused_with_its_model_and_parsed_value(tmp_path):
    stub, llm = cached(tmp_path, {"Answer": Answer(value="9.1")})
    first, second = ask(llm), ask(llm)
    assert len(stub.calls) == 1 and llm.stats == {"hits": 1, "misses": 1, "rejected": 0}
    assert second.parsed == Answer(value="9.1") and second.model == first.model == "stub:model"
    assert second.parsed is not first.parsed  # callers may mutate their copy
    assert "VLM cache: 1 hits, 1 misses" in llm.usage_report()


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": "Describe. Caption: Figure 2."},  # same image, different context
        {"images": (b"other",)},
        {"images": (b"img", b"img2")},
        {"system": "other system"},
        {"max_tokens": 200},
        {"schema": None},
    ],
)
def test_vlm_key_changes_with_every_input(tmp_path, change):
    stub, llm = cached(tmp_path, {"Answer": Answer(value="1"), "text": "plain"})
    ask(llm)
    ask(llm, **change)
    assert len(stub.calls) == 2


def test_vlm_key_changes_with_the_schema_and_the_model_chain(tmp_path):
    class Other(BaseModel):
        value: str
        unit: str = ""

    stub, llm = cached(tmp_path, {"Answer": Answer(value="1"), "Other": Other(value="1")})
    ask(llm)
    ask(llm, schema=Other)
    assert len(stub.calls) == 2
    stub2, llm2 = cached(tmp_path, {"Answer": Answer(value="2")}, identity=("gemini:other",))
    ask(llm2)
    assert len(stub2.calls) == 1


def test_identity_defaults_to_the_llm_chain(tmp_path):
    stub = StubLLM({})
    stub.chain = ["groq:a", "gemini:b"]
    assert pc.CachedLLM(stub, tmp_path).identity == ["groq:a", "gemini:b"]
    assert pc.CachedLLM(StubLLM({}), tmp_path).identity == ["StubLLM"]


def test_failures_are_not_cached(tmp_path):
    stub, llm = cached(tmp_path, {"Answer": [LLMUnavailable("down"), Answer(value="ok")]})
    with pytest.raises(LLMUnavailable):
        ask(llm)
    assert ask(llm).parsed.value == "ok" and len(stub.calls) == 2
    assert ask(llm).parsed.value == "ok" and len(stub.calls) == 2


def test_off_never_touches_disk_and_refresh_overwrites(tmp_path):
    stub, off = cached(tmp_path, {"Answer": Answer(value="1")}, mode="off")
    ask(off)
    ask(off)
    assert len(stub.calls) == 2 and not (tmp_path / "vlm").exists()
    _, on = cached(tmp_path, {"Answer": Answer(value="old")})
    ask(on)
    stub3, refresh = cached(tmp_path, {"Answer": Answer(value="new")}, mode="refresh")
    assert ask(refresh).parsed.value == "new" and len(stub3.calls) == 1
    stub4, again = cached(tmp_path, {})
    assert ask(again).parsed.value == "new" and stub4.calls == []


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda e: "{not json",
        lambda e: json.dumps({**e, "key": "x"}),
        lambda e: json.dumps({**e, "parsed": {"wrong": 1}}),
    ],
)
def test_bad_vlm_entries_are_rejected_and_rewritten(tmp_path, corrupt):
    stub, llm = cached(tmp_path, {"Answer": Answer(value="1")})
    ask(llm)
    (entry_path,) = (tmp_path / "vlm").glob("*.json")
    entry_path.write_text(corrupt(json.loads(entry_path.read_text())))
    assert ask(llm).parsed.value == "1" and len(stub.calls) == 2 and llm.stats["rejected"] == 1
    assert json.loads(entry_path.read_text())["parsed"] == {"value": "1"}


def test_figures_are_described_from_the_cache_on_a_second_run(tmp_path):
    from tests.unit.test_richy_v2 import fa, picture_doc

    stub, llm = cached(
        tmp_path, {"FigureAnalysis": fa(points=[rv.DataPoint(entity="A", metric="m", dataset="", value="3")])}
    )
    d1, pic1 = picture_doc(caption="Figure 1: Results.")
    rec1, _ = rv.process_figures(d1, llm, "Paper", None)
    d2, pic2 = picture_doc(caption="Figure 1: Results.")
    rec2, stats2 = rv.process_figures(d2, llm, "Paper", None)
    assert len(stub.calls) == 1 and stats2["described"] == 1
    assert pic2.meta.description.text == pic1.meta.description.text and rec2 == rec1
    d3, _ = picture_doc(caption="Figure 1: Other results.")  # same image, new caption → new call
    rv.process_figures(d3, llm, "Paper", None)
    assert len(stub.calls) == 2


def test_max_images_and_usage_pass_through(tmp_path):
    stub, llm = cached(tmp_path, {})
    stub.usage = {"stub:model": {"calls": 3}}
    assert llm.max_images() == 8 and llm.usage == {"stub:model": {"calls": 3}}
