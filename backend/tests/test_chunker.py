from app.services.chunker import ChunkerService
from app.services.document_blocks import FIGURE, HEADER, TABLE, TEXT, Block, Box

META = {"source": "paper.pdf", "doc_id": "doc123"}


def _block(text, kind=TEXT, section="1 Introduction", page=1, group="Introduction"):
    return Block(text=text, kind=kind, section=section, group=group,
                 boxes=[Box(page=page, bbox=(10.0, 20.0, 300.0, 40.0))])


def test_spans_point_at_exact_block_text():
    blocks = [_block("1 Introduction", kind=HEADER), _block("Alpha paragraph."), _block("Beta paragraph.", page=2)]
    [chunk] = ChunkerService(chunk_size=500, chunk_overlap=0).chunk_blocks(blocks, META)

    spans = chunk.metadata["spans"]
    assert [chunk.page_content[s["start"]:s["end"]] for s in spans] == ["Alpha paragraph.", "Beta paragraph."]
    assert chunk.metadata["pages"] == [1, 2]
    assert chunk.metadata["page"] == 1
    assert chunk.page_content.startswith("1 Introduction\n\n")
    assert chunk.metadata["chunk_id"] == "doc123:0000"
    assert chunk.metadata["section_group"] == "Introduction"


def test_chunks_never_cross_sections():
    blocks = [
        _block("1 Introduction", kind=HEADER), _block("Intro text."),
        _block("2 Method", kind=HEADER, section="2 Method", group="Methodology"),
        _block("Method text.", section="2 Method", group="Methodology"),
    ]
    chunks = ChunkerService(chunk_size=500, chunk_overlap=0).chunk_blocks(blocks, META)
    assert [c.metadata["section"] for c in chunks] == ["1 Introduction", "2 Method"]
    assert "Intro text." not in chunks[1].page_content


def test_size_limit_and_whole_paragraph_overlap():
    paragraphs = [f"Paragraph {i} " + "x" * 80 for i in range(6)]
    chunks = ChunkerService(chunk_size=250, chunk_overlap=100).chunk_blocks([_block(p) for p in paragraphs], META)

    assert len(chunks) > 1
    for c in chunks:
        body = c.page_content.split("\n\n", 1)[1]
        assert len(body) <= 250 + 4  # separators between blocks
    # the last paragraph of chunk N is repeated at the start of chunk N+1
    first_body = chunks[0].page_content.split("\n\n")
    second_body = chunks[1].page_content.split("\n\n")
    assert first_body[-1] == second_body[1]


def test_tables_and_figures_are_standalone_chunks():
    blocks = [
        _block("Before."),
        _block("Table 1: Results\n\n| a | b |\n| --- | --- |\n| 1 | 2 |", kind=TABLE),
        _block("Figure 1: Overview.", kind=FIGURE),
        _block("After."),
    ]
    chunks = ChunkerService(chunk_size=500, chunk_overlap=200).chunk_blocks(blocks, META)
    assert [c.metadata["type"] for c in chunks] == ["text", "table", "figure", "text"]


def test_large_tables_split_by_rows_with_repeated_header():
    rows = "\n".join(f"| model{i} | {i}.0 |" for i in range(60))
    table = f"Table 2: Big.\n\n| model | score |\n| --- | --- |\n{rows}"
    chunks = ChunkerService(chunk_size=300, chunk_overlap=0).chunk_blocks([_block(table, kind=TABLE)], META)

    assert len(chunks) > 1
    for c in chunks:
        assert "Table 2: Big." in c.page_content
        assert "| model | score |\n| --- | --- |" in c.page_content
    all_text = "".join(c.page_content for c in chunks)
    assert all(f"| model{i} | {i}.0 |" in all_text for i in range(60))


def test_oversized_paragraph_is_split_and_keeps_boxes():
    long_text = ". ".join(f"Sentence number {i} about attention" for i in range(40))
    chunks = ChunkerService(chunk_size=300, chunk_overlap=50).chunk_blocks([_block(long_text, page=3)], META)
    assert len(chunks) > 1
    assert all(c.metadata["pages"] == [3] for c in chunks)
