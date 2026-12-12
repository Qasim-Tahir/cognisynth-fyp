"""
Small synthetic DoclingDocuments for the unit and integration tests.

No PDF is parsed: every document is built item by item with docling-core, so the
tests run without Docling's layout models. `make_doc` reproduces the failure modes
seen in the DeepSeek-OCR run of v1 (see tests/unit/test_v2_offline.py).
"""

from __future__ import annotations

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DescriptionMetaField,
    DocItemLabel,
    DoclingDocument,
    PictureMeta,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

H = 800.0  # page height used by every fixture page
W = 600.0


def prov(page: int, top: float, bottom: float) -> ProvenanceItem:
    """Provenance on `page`; top/bottom are distances from the top of the page."""
    # docling stores PDF boxes bottom-left
    return ProvenanceItem(
        page_no=page,
        charspan=(0, 0),
        bbox=BoundingBox(l=50, r=550, t=H - top, b=H - bottom, coord_origin=CoordOrigin.BOTTOMLEFT),
    )


def cell(r: int, c: int, text: str, header: bool = False, cs: int = 1) -> TableCell:
    return TableCell(
        text=text,
        start_row_offset_idx=r,
        end_row_offset_idx=r + 1,
        start_col_offset_idx=c,
        end_col_offset_idx=c + cs,
        col_span=cs,
        column_header=header,
    )


def grid_table(rows: list[list], header_rows: int = 1) -> TableData:
    """Rows of cell texts; a (text, span) tuple makes a cell span several columns."""
    cells = []
    for r, row in enumerate(rows):
        c = 0
        for item in row:
            text, span = item if isinstance(item, tuple) else (item, 1)
            cells.append(cell(r, c, text, header=r < header_rows, cs=span))
            c += span
    width = max(sum(i[1] if isinstance(i, tuple) else 1 for i in r) for r in rows)
    return TableData(num_rows=len(rows), num_cols=width, table_cells=cells)


def new_doc(name: str = "fixture", pages: int = 1) -> DoclingDocument:
    d = DoclingDocument(name=name)
    for p in range(1, pages + 1):
        d.add_page(page_no=p, size=Size(width=W, height=H))
    return d


def describe(pic, text: str) -> None:
    """Attach a richy_v2-style description ("[TYPE]\\n...") to a picture."""
    pic.meta = PictureMeta(description=DescriptionMetaField(text=text, created_by="test"))


def make_doc() -> DoclingDocument:
    """Four-page paper: ToC table, nested-header table, a 2-page table, pseudo-headings."""
    d = new_doc("0f3a9c-multer-temp", pages=4)
    d.add_title(text="FooNet: Mixture-of-Experts Document Parsing", prov=prov(1, 40, 60))
    d.add_heading(text="Abstract", prov=prov(1, 70, 80))
    d.add_text(
        label=DocItemLabel.TEXT,
        prov=prov(1, 90, 140),
        text="We present FooNet, a Mixture-of-Experts (MoE) parser. FooNet reaches 97.3% "
        "precision on OmniDocBench and is trained on DocBank.",
    )
    # table of contents parsed as a table
    d.add_table(
        data=grid_table(
            [
                ["1 Introduction . . . . . . .", "3"],
                ["2 Method . . . . . . . .", "4"],
                ["3 Experiments . . . . . .", "6"],
            ],
            header_rows=0,
        ),
        prov=prov(1, 150, 200),
    )
    d.add_heading(text="1 Introduction", prov=prov(1, 210, 220))
    d.add_text(
        label=DocItemLabel.TEXT,
        prov=prov(1, 230, 300),
        text="Existing parsers such as Marker and Nougat are slow. FooNet uses the MoE decoder "
        "and a Vision Transformer (ViT) encoder, e.g. ViT-B. See Fig. 1 for an overview.",
    )
    d.add_heading(text="2 Method", prov=prov(2, 40, 50))
    d.add_heading(text="2.1 Encoder", prov=prov(2, 60, 70))
    pic = d.add_picture(prov=prov(2, 80, 400))
    describe(pic, "[ARCHITECTURE_DIAGRAM]\nFooNet feeds a ViT encoder into a MoE decoder.")
    d.add_heading(text="Result", prov=prov(2, 200, 210))  # OCR text inside the figure
    d.add_heading(text="<image>\\n<|grounding|>Convert the document", prov=prov(2, 420, 430))
    d.add_text(
        label=DocItemLabel.TEXT,
        prov=prov(2, 440, 500),
        text="The encoder compresses visual tokens 16x before the decoder.",
    )
    d.add_heading(text="3 Experiments", prov=prov(3, 40, 50))
    # OmniDocBench-style table: top spanner over the English block lost, "table order" merged
    d.add_table(
        data=grid_table(
            [
                ["", "", "", "", ("Chinese", 2)],
                ["Model", "Tokens", "text", "table order", "text", "table order"],
                [("Pipeline Models", 6)],
                ["Marker [1]", "-", "0.085", "0.609 0.116", "0.293", "0.678 0.329"],
                ["Mathpix [2]", "-", "0.105", "0.243 0.108", "0.381", "0.32 0.30"],
                [("End-to-end Models", 6)],
                ["FooNet", "100", "0.054", "0.120", "0.200", "0.180"],
            ],
            header_rows=1,
        ),
        prov=prov(3, 300, 700),
    )
    # A results table that continues on the next page (header repeated)
    d.add_table(
        data=grid_table([["Model", "Precision"], ["FooNet", "97.3%"], ["Nougat", "88.1%"]]), prov=prov(3, 720, 790)
    )
    d.add_table(
        data=grid_table([["Model", "Precision"], ["Marker", "85.0%"], ["Mathpix", "90.2%"]]), prov=prov(4, 30, 120)
    )
    d.add_heading(text="4 Limitations", prov=prov(4, 200, 210))
    d.add_text(
        label=DocItemLabel.TEXT,
        prov=prov(4, 220, 260),
        text="FooNet struggles with handwritten formulas; future work will address this.",
    )
    d.add_heading(text="5 References", prov=prov(4, 300, 310))
    d.add_text(label=DocItemLabel.TEXT, prov=prov(4, 320, 340), text="[1] Marker. GitHub, 2024.")
    return d


def prepared_doc() -> DoclingDocument:
    """make_doc() after richy_v2's table clean-up (ToC removed, multi-page table merged)."""
    import doc_utils as du

    doc = make_doc()
    du.remove_toc_tables(doc)
    du.merge_multipage_tables(doc)
    return doc


def text_doc(sections: dict[str, list[str]], name: str = "text-only") -> DoclingDocument:
    """One page per section: {"1 Introduction": ["para", ...], ...}."""
    d = new_doc(name, pages=max(1, len(sections)))
    d.add_title(text="A Text-Only Paper", prov=prov(1, 5, 15))
    for i, (heading, paras) in enumerate(sections.items(), start=1):
        d.add_heading(text=heading, prov=prov(i, 20, 30))
        for j, para in enumerate(paras):
            d.add_text(label=DocItemLabel.TEXT, text=para, prov=prov(i, 40 + 20 * j, 55 + 20 * j))
    return d


def image_only_doc(descriptions: list[str | None]) -> DoclingDocument:
    """One picture per page and no text at all (a scanned poster, a figure appendix)."""
    d = new_doc("image-only", pages=max(1, len(descriptions)))
    for i, desc in enumerate(descriptions, start=1):
        pic = d.add_picture(prov=prov(i, 50, 700))
        if desc is not None:
            describe(pic, desc)
    return d
