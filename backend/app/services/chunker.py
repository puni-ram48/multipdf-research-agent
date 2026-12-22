"""
Layout-aware chunker.

Groups consecutive layout blocks into chunks of roughly `chunk_size` characters:
- a chunk never crosses a section boundary, so its section label is exact;
- tables (and figure captions) are kept whole as their own chunk;
- overlap is done with whole blocks (the last paragraph(s) of the previous chunk)
  rather than raw characters, so no chunk starts mid-sentence;
- every chunk records `spans`: which character range of its text came from which
  page/bounding box. Citations use the pages; in-PDF highlighting uses the boxes.
"""
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.services.document_blocks import (
    FIGURE,
    HEADER,
    TABLE,
    Block,
)

BLOCK_SEPARATOR = "\n\n"


class ChunkerService:
    def __init__(self, chunk_size: int = settings.CHUNK_SIZE, chunk_overlap: int = settings.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Only used for single paragraphs that are longer than a whole chunk
        self._long_block_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=min(chunk_overlap, chunk_size // 4),
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------ #
    def _split_table(self, block: Block) -> List[Block]:
        """
        Splits a large Markdown table by rows. Each piece repeats the caption and
        the header + separator rows, so every piece is a valid table on its own
        and fits the embedding model's 512-token window.
        """
        lines = block.text.split("\n")
        first_row = next((i for i, l in enumerate(lines) if l.strip().startswith("|")), None)
        if first_row is None or len(lines) < first_row + 3:
            return [block]
        preamble = "\n".join(lines[:first_row]).strip()
        header = lines[first_row:first_row + 2]
        rows = lines[first_row + 2:]
        prefix = ((preamble + "\n\n") if preamble else "") + "\n".join(header)

        budget = max(self.chunk_size - len(prefix), 200)
        pieces, current, size = [], [], 0
        for row in rows:
            if current and size + len(row) + 1 > budget:
                pieces.append(current)
                current, size = [], 0
            current.append(row)
            size += len(row) + 1
        if current:
            pieces.append(current)

        total = len(pieces)
        return [
            Block(text=f"{prefix}\n" + "\n".join(part) + (f"\n(table part {i}/{total})" if total > 1 else ""),
                  kind=TABLE, section=block.section, boxes=block.boxes, group=block.group)
            for i, part in enumerate(pieces, start=1)
        ]

    def _explode_long_blocks(self, blocks: List[Block]) -> List[Block]:
        """Split blocks larger than chunk_size; pieces keep the parent's boxes."""
        out: List[Block] = []
        for block in blocks:
            if len(block.text) <= self.chunk_size or block.kind == FIGURE:
                out.append(block)
            elif block.kind == TABLE:
                out.extend(self._split_table(block))
            else:
                for piece in self._long_block_splitter.split_text(block.text):
                    out.append(Block(text=piece, kind=block.kind, section=block.section,
                                     boxes=block.boxes, group=block.group))
        return out

    @staticmethod
    def _make_chunk(blocks: List[Block], section: str, meta: Dict, index: int) -> Document:
        """Assemble chunk text as '<section heading>\\n\\n<block>\\n\\n<block>...' and record spans."""
        parts = [section]
        cursor = len(section)
        spans = []
        for block in blocks:
            cursor += len(BLOCK_SEPARATOR)
            start = cursor
            parts.append(block.text)
            cursor += len(block.text)
            for box in block.boxes:
                spans.append({"page": box.page, "bbox": list(box.bbox), "start": start, "end": cursor})

        pages = sorted({s["page"] for s in spans})
        kinds = {b.kind for b in blocks}
        group = blocks[0].group
        if TABLE in kinds:
            chunk_type = "table"
        elif FIGURE in kinds:
            chunk_type = "figure"
        elif group == "Abstract":
            chunk_type = "abstract"
        else:
            chunk_type = "text"

        metadata = {
            **meta,
            "chunk_id": f"{meta['doc_id']}:{index:04d}",
            "page": pages[0] if pages else None,
            "pages": pages,
            "section": section,
            "section_group": group,
            "type": chunk_type,
            "spans": spans,
        }
        return Document(page_content=BLOCK_SEPARATOR.join(parts), metadata=metadata)

    # ------------------------------------------------------------------ #
    def chunk_blocks(self, blocks: List[Block], meta: Dict) -> List[Document]:
        """
        `meta` must contain at least `source` (filename) and `doc_id`; it is copied
        onto every chunk.
        """
        chunks: List[Document] = []
        current: List[Block] = []
        current_section: Optional[str] = None
        current_len = 0

        def flush(carry_overlap: bool) -> None:
            nonlocal current, current_len
            if current:
                chunks.append(self._make_chunk(current, current_section, meta, len(chunks)))
            carry: List[Block] = []
            if carry_overlap and current:
                size = 0
                for block in reversed(current):
                    if block.kind in (TABLE, FIGURE) or size + len(block.text) > self.chunk_overlap:
                        break
                    carry.insert(0, block)
                    size += len(block.text)
                # Carrying the whole chunk forward would loop forever on the same content
                if len(carry) == len(current):
                    carry = []
            current = carry
            current_len = sum(len(b.text) for b in carry)

        for block in self._explode_long_blocks(blocks):
            if block.kind == HEADER:
                flush(carry_overlap=False)
                current_section = block.text
                continue
            if current_section is None or block.section != current_section:
                flush(carry_overlap=False)
                current_section = block.section

            if block.kind in (TABLE, FIGURE):
                flush(carry_overlap=False)
                current = [block]
                flush(carry_overlap=False)
                continue

            if current and current_len + len(block.text) > self.chunk_size:
                flush(carry_overlap=True)
                if current_len + len(block.text) > self.chunk_size:
                    current, current_len = [], 0  # overlap would overflow the chunk; drop it
            current.append(block)
            current_len += len(block.text)

        flush(carry_overlap=False)
        return chunks


# Global singleton instance
chunker_service = ChunkerService()
