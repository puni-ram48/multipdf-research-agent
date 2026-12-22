"""
Layout blocks: the unit between PDF parsing and chunking.

A Block is one paragraph / heading / table / caption with the page(s) and
bounding box(es) it occupies in the original PDF. Keeping this geometry all the
way into chunk metadata is what makes page-accurate citations (and, later,
in-PDF highlighting) possible.

Coordinates are PDF points with a TOP-LEFT origin: [left, top, right, bottom].
That is the convention PyMuPDF and most PDF viewers use.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from docling_core.types.doc import (
    DoclingDocument,
    DocItemLabel,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
)

# Block kinds
TEXT, HEADER, TABLE, FIGURE = "text", "header", "table", "figure"

# Canonical section groups used for retrieval boosting and analytics
SECTION_GROUPS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Abstract", ("abstract", "keywords", "index terms")),
    ("Introduction", ("introduction", "background", "motivation")),
    ("Related Work", ("related work", "literature", "prior work")),
    ("Conclusion", ("conclusion", "concluding", "future work", "limitation", "summary")),
    ("Results", ("result", "experiment", "evaluation", "benchmark", "ablation")),
    ("Discussion", ("discussion", "analysis")),
    ("Methodology", ("method", "approach", "architecture", "model", "framework", "design",
                     "training", "implementation", "setup")),
    ("References", ("references", "bibliography")),
    ("Appendix", ("appendix", "supplementary")),
]

_NUMBERING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|[A-Z]\.)\s+")
_NUMBER_PREFIX = re.compile(r"^\s*(?:(\d+)((?:\.\d+)*)\.?|([IVXLC]+)\.|([A-Z])\.)\s+")
_INLINE_ABSTRACT = re.compile(r"^\s*abstract\s*[—–\-:.]", re.IGNORECASE)
_INLINE_KEYWORDS = re.compile(r"^\s*(?:keywords?|index terms)\s*[—–\-:.]", re.IGNORECASE)


@dataclass
class Box:
    page: int
    bbox: Tuple[float, float, float, float]  # l, t, r, b (top-left origin, PDF points)


@dataclass
class Block:
    text: str
    kind: str
    section: str
    boxes: List[Box] = field(default_factory=list)
    group: str = "Other"  # canonical section group (see SECTION_GROUPS)

    @property
    def page(self) -> Optional[int]:
        return self.boxes[0].page if self.boxes else None


@dataclass
class ParsedDocument:
    blocks: List[Block]
    page_sizes: Dict[int, Tuple[float, float]]  # page -> (width, height)


def section_group(section: str) -> str:
    """Map a raw heading ('3.2 Mask Decoder', 'IV. EXPERIMENTS') to a canonical group."""
    title = _NUMBERING.sub("", section or "").strip().lower()
    for group, keywords in SECTION_GROUPS:
        if any(kw in title for kw in keywords):
            return group
    return "Other"


class SectionTracker:
    """
    Tracks the current heading and its canonical group while walking a paper.

    Subsections take their parent's group when the parent is known:
    '3 Model Architecture' -> Methodology, so '3.1 Encoder and Decoder Stacks'
    is Methodology too, and '6.2 Model Variations' under '6 Results' is Results
    (not Methodology just because it contains the word "model").
    Unnumbered and IEEE letter subsections ('A. Datasets') inherit the current
    top-level group when their own title is not recognisable.
    """

    def __init__(self):
        self.section = "Front Matter"
        self.group = "Other"
        self._top_level_group = "Other"
        self._groups_by_number: Dict[str, str] = {}

    def on_heading(self, text: str) -> None:
        own = section_group(text)
        match = _NUMBER_PREFIX.match(text)
        if match and (match.group(1) or match.group(3)):
            top_number = match.group(1) or match.group(3)
            is_subsection = bool(match.group(2))
            parent = self._groups_by_number.get(top_number, "Other")
            if is_subsection and parent != "Other":
                group = parent
            else:
                group = own
                if not is_subsection:
                    self._groups_by_number[top_number] = own
                    self._top_level_group = own
        else:
            group = own if own != "Other" else self._top_level_group
            if own != "Other":
                self._top_level_group = own
        self.section, self.group = text, group

    def on_inline_section(self, name: str, group: str) -> None:
        """IEEE-style 'Abstract—...' paragraphs start a section without a heading item."""
        self.section, self.group = name, group
        self._top_level_group = group


def compact_markdown_table(markdown: str) -> str:
    """
    Docling pads every column to its widest cell, so a wide table becomes mostly
    spaces. Trim cell padding (and shorten separator rows) so the table costs
    far fewer embedding/LLM tokens. Non-table lines (the caption) are untouched.
    """
    out = []
    for line in markdown.split("\n"):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped[1:-1].split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                cells = ["---"] * len(cells)
            out.append("| " + " | ".join(cells) + " |")
        else:
            out.append(line)
    return "\n".join(out)


def _round_box(l: float, t: float, r: float, b: float) -> Tuple[float, float, float, float]:
    return (round(l, 1), round(t, 1), round(r, 1), round(b, 1))


# --------------------------------------------------------------------------- #
# Docling → blocks
# --------------------------------------------------------------------------- #
def _boxes_from_prov(item, page_sizes: Dict[int, Tuple[float, float]]) -> List[Box]:
    boxes = []
    for prov in item.prov or []:
        height = page_sizes.get(prov.page_no, (0.0, 0.0))[1]
        bb = prov.bbox.to_top_left_origin(page_height=height)
        boxes.append(Box(page=prov.page_no, bbox=_round_box(bb.l, bb.t, bb.r, bb.b)))
    return boxes


def blocks_from_docling(doc: DoclingDocument) -> ParsedDocument:
    """
    Walks the Docling body tree in reading order and emits one Block per
    content item, tracking the current section heading as it goes.
    Page headers/footers live in Docling's furniture layer and are skipped.
    """
    page_sizes = {no: (p.size.width, p.size.height) for no, p in doc.pages.items()}
    blocks: List[Block] = []
    sections = SectionTracker()
    consumed_captions = set()

    def add(text: str, kind: str, boxes: List[Box]) -> None:
        blocks.append(Block(text=text, kind=kind, section=sections.section, boxes=boxes, group=sections.group))

    for item, _level in doc.iterate_items():
        if isinstance(item, SectionHeaderItem) or getattr(item, "label", None) == DocItemLabel.TITLE:
            text = (item.text or "").strip()
            if text:
                sections.on_heading(text)
                add(text, HEADER, _boxes_from_prov(item, page_sizes))
            continue

        if isinstance(item, TableItem):
            caption = item.caption_text(doc).strip()
            for ref in item.captions:
                consumed_captions.add(ref.cref)
            text = compact_markdown_table(item.export_to_markdown(doc=doc).strip())  # includes the caption
            if caption and caption not in text:
                text = f"{caption}\n\n{text}"
            if text:
                add(text, TABLE, _boxes_from_prov(item, page_sizes))
            continue

        if isinstance(item, PictureItem):
            caption = item.caption_text(doc).strip()
            for ref in item.captions:
                consumed_captions.add(ref.cref)
            if caption:
                # Box the caption (that is where the text is), fall back to the picture.
                cap_items = [r.resolve(doc) for r in item.captions]
                boxes = [b for c in cap_items for b in _boxes_from_prov(c, page_sizes)]
                add(caption, FIGURE, boxes or _boxes_from_prov(item, page_sizes))
            continue

        if isinstance(item, TextItem):
            if item.self_ref in consumed_captions:
                continue
            text = (item.text or "").strip()
            if not text:
                continue  # e.g. formulas without formula enrichment
            # IEEE-style inline "Abstract—..." / "Index Terms—..." paragraphs
            if _INLINE_ABSTRACT.match(text):
                sections.on_inline_section("Abstract", "Abstract")
            elif _INLINE_KEYWORDS.match(text):
                sections.on_inline_section("Keywords", "Abstract")
            add(text, TEXT, _boxes_from_prov(item, page_sizes))

    return ParsedDocument(blocks=blocks, page_sizes=page_sizes)


# --------------------------------------------------------------------------- #
# PyMuPDF → blocks (fallback when Docling fails)
# --------------------------------------------------------------------------- #
_HEADING_LIKE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)\s+[A-Z].{0,70}|"
    r"(?:abstract|introduction|related work|conclusions?|references|acknowledg\w+))$",
    re.IGNORECASE,
)


def blocks_from_pymupdf(pdf) -> ParsedDocument:
    """
    Fallback extraction from an open PyMuPDF document. PyMuPDF text blocks are
    already in top-left coordinates. Headings are guessed with a regex, so
    sections are less reliable than with Docling, but pages and boxes are exact.
    """
    blocks: List[Block] = []
    page_sizes: Dict[int, Tuple[float, float]] = {}
    sections = SectionTracker()

    for page_no, page in enumerate(pdf, start=1):
        page_sizes[page_no] = (page.rect.width, page.rect.height)
        for x0, y0, x1, y1, text, _no, block_type in page.get_text("blocks", sort=True):
            if block_type != 0:  # 1 = image block
                continue
            text = re.sub(r"[ \t]+", " ", text).strip()
            if not text:
                continue
            box = Box(page=page_no, bbox=_round_box(x0, y0, x1, y1))
            single_line = "\n" not in text
            if single_line and _HEADING_LIKE.match(text):
                sections.on_heading(text)
                blocks.append(Block(text=text, kind=HEADER, section=sections.section,
                                    boxes=[box], group=sections.group))
                continue
            if _INLINE_ABSTRACT.match(text):
                sections.on_inline_section("Abstract", "Abstract")
            blocks.append(Block(text=text.replace("\n", " "), kind=TEXT, section=sections.section,
                                boxes=[box], group=sections.group))

    return ParsedDocument(blocks=blocks, page_sizes=page_sizes)
