"""
results_table: SCORED_ON edges from kg_v2's graph.json → per-table result rows, best-value
marking, and the CSV / Markdown / LaTeX / JSON renderings server.js serves.
"""

from __future__ import annotations

import csv
import io
import json
import os

import pytest

import results_table as rt


def so(model, metric, value, table="Table 2", dataset="WMT14", setting="EN-DE", hib="yes", **kw):
    return {
        "src": model,
        "type": "SCORED_ON",
        "tgt": metric,
        "value": value,
        "dataset": dataset,
        "setting": setting,
        "higher_is_better": hib,
        "table": table,
        "pages": [8],
        "source_chunks": ["chunk_00035"],
        "source_kind": ["table"],
        **kw,
    }


GRAPH = {
    "title": "Attention Is All You Need",
    "stem": "attention",
    "relations": [
        so("ByteNet", "BLEU", "23.75"),
        so("Transformer (big)", "BLEU", "28.4"),
        so("Transformer (base)", "BLEU", "27.3"),
        so("Transformer (big)", "Training Cost", "2.3 · 10^19", hib="no", setting="FLOPs"),
        so("GNMT", "Training Cost", "1.4 · 10^20", hib="no", setting="FLOPs"),
        so("Transformer", "PPL", "4.92", table="Table 3", hib="no", setting="base"),
        so("Transformer", "PPL", "5.29", table="Table 3", hib="no", setting="N=2"),
        so("Transformer", "accuracy", "97%", table="", setting=""),
        {"src": "Transformer", "type": "USES", "tgt": "attention"},
        so("Empty", "BLEU", "  "),
    ],
}


def by_model(table):
    return {(r.model, r.metric): r for r in table.rows}


def test_one_table_per_source_table_text_scores_last():
    tables = rt.build_tables(GRAPH)
    assert [t.name for t in tables] == ["Table 2", "Table 3", rt.TEXT_GROUP]
    assert sum(len(t.rows) for t in tables) == 8  # USES and the empty value are dropped


def test_best_value_follows_the_metric_direction():
    t2 = rt.build_tables(GRAPH)[0]
    rows = by_model(t2)
    assert rows[("Transformer (big)", "BLEU")].best  # higher is better
    assert not rows[("ByteNet", "BLEU")].best
    assert rows[("Transformer (big)", "Training Cost")].best  # lower is better: 2.3e19 < 1.4e20
    assert not rows[("GNMT", "Training Cost")].best


def test_rows_ranked_best_first_within_a_comparison():
    t2 = rt.build_tables(GRAPH)[0]
    bleu = [r.model for r in t2.rows if r.metric == "BLEU"]
    assert bleu == ["Transformer (big)", "Transformer (base)", "ByteNet"]


def test_no_best_without_a_real_comparison():
    tables = rt.build_tables(GRAPH)
    # Table 3: two settings of one model are two comparisons of one row each.
    assert not any(r.best for r in tables[1].rows)
    # Unknown direction: nothing is marked.
    g = {"relations": [so("A", "m", "1", hib="unknown"), so("B", "m", "2", hib="unknown")]}
    assert not any(r.best for r in rt.build_tables(g)[0].rows)


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("2.3 · 10^19", 2.3e19),
        ("1.4×10^{20}", 1.4e20),
        ("3e-4", 3e-4),
        ("97.3% ± 0.1", 97.3),
        ("0.138", 0.138),
        ("2 x 1024", 2.0),
        ("640×640", 640.0),
        ("−1.5", -1.5),
        ("n/a", None),
        ("", None),
    ],
)
def test_number_parsing(text, number):
    assert rt._number(text) == pytest.approx(number) if number is not None else rt._number(text) is None


def test_ties_are_all_marked():
    g = {"relations": [so("A", "BLEU", "28.4"), so("B", "BLEU", "28.4"), so("C", "BLEU", "20")]}
    assert [r.model for r in rt.build_tables(g)[0].rows if r.best] == ["A", "B"]


def test_duplicate_edges_keep_the_last_like_neo4j_merge():
    g = {"relations": [so("A", "BLEU", "1.0"), so("A", "BLEU", "2.0")]}
    (t,) = rt.build_tables(g)
    assert [r.value for r in t.rows] == ["2.0"]


def test_captions_and_pages_come_from_the_tables_file():
    t = rt.build_tables(GRAPH, {"Table 2": {"caption": "Table 2: BLEU scores.", "pages": [8]}})[0]
    assert t.caption == "Table 2: BLEU scores." and t.pages == [8]


def test_csv_is_flat_and_parseable():
    rows = list(csv.DictReader(io.StringIO(rt.to_csv(rt.build_tables(GRAPH)))))
    assert len(rows) == 8
    big = next(r for r in rows if r["model"] == "Transformer (big)" and r["metric"] == "BLEU")
    assert big["best"] == "yes" and big["page"] == "8" and big["chunk"] == "chunk_00035"


def test_markdown_bolds_best_and_escapes_pipes():
    g = {"relations": [so("A|B", "BLEU", "30"), so("C", "BLEU", "20")]}
    md = rt.to_markdown(rt.build_tables(g), "Paper")
    assert "# Reported results: Paper" in md
    assert "| A\\|B | BLEU | WMT14 | EN-DE | **30** |" in md
    assert "| C | BLEU | WMT14 | EN-DE | 20 |" in md


def test_latex_escapes_special_characters():
    g = {
        "relations": [
            so("Ours_v2", "Acc", "97.3% ± 0.1", setting="d_k=64 & h=8"),
            so("Base", "Acc", "90%", setting="d_k=64 & h=8"),
        ]
    }
    tex = rt.to_latex(rt.build_tables(g), "P")
    assert r"Ours\_v2 & Acc & WMT14 & d\_k=64 \& h=8 & \textbf{97.3\% $\pm$ 0.1} \\" in tex
    assert tex.count(r"\begin{table}") == 1 and r"\bottomrule" in tex


def test_json_round_trip():
    data = json.loads(rt.render(rt.build_tables(GRAPH), "json", "T"))
    assert data["paper"] == "T" and data["count"] == 8
    assert data["tables"][0]["rows"][0]["model"] == "Transformer (big)"


def test_unknown_format():
    with pytest.raises(ValueError, match="unknown format"):
        rt.render([], "xlsx")


def test_find_graph_json_picks_the_stem_or_the_newest(tmp_path):
    old, new = tmp_path / "a.graph.json", tmp_path / "b.graph.json"
    old.write_text("{}")
    new.write_text("{}")
    os.utime(old, (1, 1))
    assert rt.find_graph_json(None, tmp_path) == new
    assert rt.find_graph_json("a", tmp_path) == old
    with pytest.raises(FileNotFoundError, match=r"missing\.graph\.json"):
        rt.find_graph_json("missing", tmp_path)
    with pytest.raises(FileNotFoundError, match=r"run kg_v2\.py first"):
        rt.find_graph_json(None, tmp_path / "empty")


def test_load_reads_captions_next_to_the_graph(tmp_path):
    (tmp_path / "attention.graph.json").write_text(json.dumps(GRAPH))
    (tmp_path / "attention.tables.json").write_text(
        json.dumps({"#/tables/0": {"label": "Table 2", "caption": "Table 2: BLEU.", "pages": [8]}})
    )
    tables, title = rt.load(tmp_path / "attention.graph.json")
    assert title == "Attention Is All You Need" and tables[0].caption == "Table 2: BLEU."


def test_cli_writes_the_format_to_stdout(tmp_path, monkeypatch, capsys):
    (tmp_path / "attention.graph.json").write_text(json.dumps(GRAPH))
    monkeypatch.setattr("sys.argv", ["results_table.py", "--out-dir", str(tmp_path), "--format", "csv"])
    rt.main()
    assert capsys.readouterr().out.startswith("table,model,metric")
