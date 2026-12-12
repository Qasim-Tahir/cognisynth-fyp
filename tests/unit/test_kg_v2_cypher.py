"""
kg_v2 Neo4j writes against a mocked driver/session: schema statements, the Cypher each
ingest step emits and its parameters, batching, and the local-model hooks (embeddings,
GLiNER) with the models replaced by fakes.
"""

from __future__ import annotations

import sys
import types

import pytest

import kg_v2
from doc_utils import SectionInfo
from tests.fixtures.fakes import FakeEmbedder, cypher_calls, neo4j_mock


def _chunk(i: int, section_id: str = "sec_001", **kw) -> kg_v2.Chunk:
    base = dict(
        id=f"chunk_{i:05d}",
        order=i,
        text=f"text {i}",
        section_id=section_id,
        section="1 Intro",
        section_path=["1 Intro"],
        role="introduction",
        type="text",
        pages=[1],
        refs=[f"#/texts/{i}"],
    )
    base.update(kw)
    return kg_v2.Chunk(**base)


SECTIONS = [
    SectionInfo(
        id="sec_000",
        title="Front Matter",
        number=None,
        level=0,
        role="abstract",
        path=["Front Matter"],
        parent_id=None,
        order=0,
    ),
    SectionInfo(
        id="sec_001",
        title="1 Intro",
        number="1",
        level=1,
        role="introduction",
        path=["1 Intro"],
        parent_id=None,
        order=1,
    ),
    SectionInfo(
        id="sec_002",
        title="1.1 Scope",
        number="1.1",
        level=2,
        role="introduction",
        path=["1 Intro", "1.1 Scope"],
        parent_id="sec_001",
        order=2,
    ),
]
ENTITIES = {
    "foonet": {
        "name": "FooNet",
        "type": "MODEL",
        "aliases": ["Foo-Net"],
        "chunks": ["chunk_00000"],
        "sources": ["llm"],
        "mention_count": 3,
    },
    "acc": {"name": "accuracy", "type": "METRIC", "aliases": [], "chunks": [], "sources": ["llm"]},
}


def _rel(rtype: str, **kw) -> dict:
    base = {
        "src": "FooNet",
        "type": rtype,
        "tgt": "accuracy",
        "dataset": "",
        "setting": "",
        "value": "",
        "values": [],
        "source_chunks": ["chunk_00000"],
        "evidence": 1,
        "source_kind": ["text"],
        "higher_is_better": "unknown",
        "group": "",
        "table": "",
        "pages": [1],
    }
    base.update(kw)
    return base


# ─────────────────────────────────────────────
# ensure_schema
# ─────────────────────────────────────────────
def test_ensure_schema_creates_constraints_and_the_1024d_vector_index():
    _, session = neo4j_mock()
    kg_v2.ensure_schema(session)
    queries = [q for q, _ in cypher_calls(session)]
    assert queries[:3] == [
        "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT section_id IF NOT EXISTS FOR (s:Section) REQUIRE s.id IS UNIQUE",
    ]
    assert queries[3].startswith("SHOW INDEXES YIELD name, type, options WHERE name = 'chunk_embeddings'")
    create = queries[4]
    assert create.startswith("CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS FOR (c:Chunk) ON (c.embedding)")
    assert "`vector.dimensions`: 1024" in create and "`vector.similarity_function`: 'cosine'" in create
    assert not any("DROP" in q for q in queries)


def test_ensure_schema_keeps_an_index_with_the_right_dimension():
    def rows(q, p):
        return [{"options": {"indexConfig": {"vector.dimensions": 1024}}}] if "SHOW INDEXES" in q else []

    _, session = neo4j_mock(rows)
    kg_v2.ensure_schema(session)
    queries = [q for q, _ in cypher_calls(session)]
    assert not any(q.startswith(("DROP", "CREATE VECTOR")) for q in queries)


@pytest.mark.parametrize(
    "options",
    [
        {"indexConfig": {"vector.dimensions": 384}},  # kg.py v1 wrote bge-small vectors
        {"indexConfig": {}},
        None,
    ],
)
def test_ensure_schema_recreates_an_index_with_the_wrong_or_unknown_dimension(options):
    def rows(q, p):
        return [{"options": options}] if "SHOW INDEXES" in q else []

    _, session = neo4j_mock(rows)
    kg_v2.ensure_schema(session)
    queries = [q for q, _ in cypher_calls(session)]
    drop = queries.index("DROP INDEX chunk_embeddings IF EXISTS")
    assert queries[drop + 1].startswith("CREATE VECTOR INDEX chunk_embeddings")


# ─────────────────────────────────────────────
# ingest
# ─────────────────────────────────────────────
def _ingest(chunks=None, relations=None, mentions=None, embeddings=None, clear=True):
    driver, session = neo4j_mock()
    kg_v2.ingest(
        driver,
        "Foo Paper",
        "abc123",
        SECTIONS,
        chunks if chunks is not None else [_chunk(0), _chunk(1)],
        ENTITIES,
        relations or [],
        mentions or [],
        embeddings,
        clear=clear,
    )
    return driver, cypher_calls(session)


def test_ingest_clears_the_database_first_only_when_asked():
    _, calls = _ingest(clear=True)
    assert calls[0][0] == "MATCH (n) DETACH DELETE n"
    _, calls = _ingest(clear=False)
    assert all(q != "MATCH (n) DETACH DELETE n" for q, _ in calls)


def test_ingest_merges_the_paper_with_stem_and_title():
    _, calls = _ingest()
    q, p = next((q, p) for q, p in calls if q.startswith("MERGE (p:Paper"))
    assert q == ("MERGE (p:Paper {stem: $stem}) SET p.title = $title, p.pipeline = 'v2', p.built_at = datetime()")
    assert p == {"stem": "abc123", "title": "Foo Paper"}


def test_ingest_writes_sections_with_paths_hierarchy_and_chunk_flags():
    _, calls = _ingest()
    q, p = next((q, p) for q, p in calls if "MERGE (x:Section {id: r.id})" in q)
    assert "x.has_chunks = r.id IN $used" in q
    assert p["used"] == ["sec_001"]
    rows = {r["id"]: r for r in p["rows"]}
    assert rows["sec_002"]["path_str"] == "1 Intro > 1.1 Scope" and rows["sec_002"]["parent_id"] == "sec_001"
    assert any("MERGE (p)-[:HAS_SUBSECTION]->(c)" in q for q, _ in calls)
    q, p = next((q, p) for q, p in calls if "[:HAS_SECTION]" in q)
    assert "x.level <= 1 OR x.id = 'sec_000'" in q and p == {"stem": "abc123"}


def test_ingest_writes_chunk_properties_and_section_links():
    chunk = _chunk(0, type="picture", figure_type="RESULT_CHART", pages=[2, 3], refs=["#/pictures/1"])
    _, calls = _ingest(chunks=[chunk])
    q, p = next((q, p) for q, p in calls if "MERGE (c:Chunk {id: r.id})" in q)
    assert "MERGE (x)-[:CONTAINS]->(c)" in q and "c.section_role = r.role" in q
    (row,) = p["rows"]
    assert row == {
        "id": "chunk_00000",
        "order": 0,
        "text": "text 0",
        "section": "1 Intro",
        "section_path": "1 Intro",
        "section_id": "sec_001",
        "role": "introduction",
        "type": "picture",
        "page": 2,
        "pages": [2, 3],
        "ref": "#/pictures/1",
        "refs": ["#/pictures/1"],
        "figure_type": "RESULT_CHART",
        "table_ref": "",
    }
    assert any(
        q.startswith("MATCH (c:Chunk) WITH c ORDER BY c.order") and "MERGE (a)-[:NEXT]->(b)" in q for q, _ in calls
    )


def test_ingest_batches_chunk_rows_by_500():
    _, calls = _ingest(chunks=[_chunk(i) for i in range(1001)])
    batches = [p["rows"] for q, p in calls if "MERGE (c:Chunk {id: r.id})" in q]
    assert [len(b) for b in batches] == [500, 500, 1]


def test_ingest_writes_entities_and_mentions():
    _, calls = _ingest(mentions=[{"chunk": "chunk_00000", "name": "FooNet", "count": 2}])
    _, p = next((q, p) for q, p in calls if "MERGE (e:Entity {name: r.name})" in q)
    assert {"name": "FooNet", "type": "MODEL", "aliases": ["Foo-Net"], "mentions": 3, "sources": ["llm"]} in p["rows"]
    assert {"name": "accuracy", "type": "METRIC", "aliases": [], "mentions": 0, "sources": ["llm"]} in p["rows"]
    q, p = next((q, p) for q, p in calls if "[m:MENTIONS]" in q)
    assert "MERGE (c)-[m:MENTIONS]->(e) SET m.count = r.count" in q
    assert p["rows"] == [{"chunk": "chunk_00000", "name": "FooNet", "count": 2}]


def test_scored_on_is_merged_per_dataset_and_setting_other_relations_per_pair():
    rels = [_rel("SCORED_ON", value="97.3", dataset="Fox", setting="64 tokens"), _rel("EVALUATED_ON", tgt="Fox")]
    _, calls = _ingest(relations=rels)
    scored = next(q for q, _ in calls if "`SCORED_ON`" in q)
    assert "MERGE (a)-[x:`SCORED_ON` {dataset: r.dataset, setting: r.setting}]->(b)" in scored
    evaluated = next(q for q, _ in calls if "`EVALUATED_ON`" in q)
    assert "MERGE (a)-[x:`EVALUATED_ON` ]->(b)" in evaluated
    for q in (scored, evaluated):
        assert "MATCH (a:Entity {name: r.src}) MATCH (b:Entity {name: r.tgt})" in q
        assert "x.value = r.value" in q and "x.source_chunks = r.source_chunks" in q


def test_row_identity_of_a_scored_on_edge_is_a_parameter_not_part_of_the_merge_key():
    rel = _rel(
        "SCORED_ON",
        value="0.221",
        setting="English / overall; Tokens=100; Mode=Small",
        row_setting="Tokens=100; Mode=Small",
    )
    _, calls = _ingest(relations=[rel])
    query, params = next((q, p) for q, p in calls if "`SCORED_ON`" in q)
    assert "x.row_setting = r.row_setting" in query
    assert "{dataset: r.dataset, setting: r.setting}" in query  # the merge key is unchanged
    assert params["rows"][0]["row_setting"] == "Tokens=100; Mode=Small"
    assert "Mode=Small" not in query  # values never reach the query text


def test_relation_types_outside_the_ontology_never_reach_cypher():
    # The type is interpolated into the query (Cypher cannot parameterise it), so the
    # whitelist is what keeps a hostile or hallucinated type out of the statement.
    rels = [_rel("OUTPERFORMS"), _rel("USES`]->(b) DETACH DELETE a //")]
    _, calls = _ingest(relations=rels)
    assert not any("OUTPERFORMS" in q or "DETACH DELETE a" in q for q, _ in calls)


def test_embeddings_are_written_in_batches_of_200_and_skipped_when_absent():
    chunks = [_chunk(i) for i in range(450)]
    _, calls = _ingest(chunks=chunks, embeddings=[[0.0] * 4 for _ in chunks])
    batches = [p["rows"] for q, p in calls if "SET c.embedding = r.emb" in q]
    assert [len(b) for b in batches] == [200, 200, 50]
    assert batches[0][0] == {"id": "chunk_00000", "emb": [0.0] * 4}
    _, calls = _ingest(chunks=chunks, embeddings=None)
    assert not any("SET c.embedding" in q for q, _ in calls)


def test_every_session_is_closed():
    driver, _ = _ingest()
    assert driver.session.return_value.__exit__.called


# ─────────────────────────────────────────────
# Local models: embeddings and GLiNER (replaced by fakes)
# ─────────────────────────────────────────────
@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    created = []

    class FakeST(FakeEmbedder):
        def __init__(self, name, *a, **k):
            super().__init__(dim=k.pop("dim", 1024))
            created.append(name)

    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    return created


def test_embed_chunks_prefixes_title_and_section_and_returns_lists(fake_sentence_transformers, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no local models/BAAI_bge-m3 → hub name
    vecs = kg_v2.embed_chunks([_chunk(0), _chunk(1)], "Foo Paper")
    assert fake_sentence_transformers == ["BAAI/bge-m3"]
    assert len(vecs) == 2 and len(vecs[0]) == kg_v2.EMBED_DIM and isinstance(vecs[0], list)
    assert vecs[0] != vecs[1]


def test_embed_chunks_prefers_the_local_model_directory(fake_sentence_transformers, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "BAAI_bge-m3").mkdir(parents=True)
    kg_v2.embed_chunks([_chunk(0)], "t")
    assert fake_sentence_transformers == ["models/BAAI_bge-m3"]


def test_embed_chunks_refuses_a_model_with_the_wrong_dimension(monkeypatch, tmp_path):
    class SmallST(FakeEmbedder):
        def __init__(self, name):
            super().__init__(dim=384)

    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = SmallST
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="384-d vectors, expected 1024"):
        kg_v2.embed_chunks([_chunk(0)], "t")


def test_gliner_load_failure_disables_it_loudly_and_returns_nothing(monkeypatch):
    class Broken:
        @staticmethod
        def from_pretrained(*a, **k):
            raise OSError("tokenizer for microsoft/deberta-v3-small not in the cache")

    mod = types.ModuleType("gliner")
    mod.GLiNER = Broken
    monkeypatch.setitem(sys.modules, "gliner", mod)
    monkeypatch.setattr(kg_v2, "_gliner", None)
    monkeypatch.setattr(kg_v2, "GLINER_STATUS", "not loaded")
    assert kg_v2.gliner_extract("FooNet beats BarNet.") == []
    assert kg_v2.GLINER_STATUS.startswith("DISABLED")
    assert kg_v2._gliner is False


def test_gliner_hits_are_mapped_to_ontology_types(monkeypatch):
    class Model:
        def predict_entities(self, text, labels, threshold):
            assert len(text) <= 1500 and set(labels) == set(kg_v2.GLINER_LABELS)
            return [
                {"text": "FooNet", "label": "machine learning model"},
                {"text": "Fox", "label": "dataset or benchmark"},
            ]

    monkeypatch.setattr(kg_v2, "_gliner", Model())
    assert kg_v2.gliner_extract("x" * 5000) == [("FooNet", "MODEL"), ("Fox", "DATASET")]
