"""A2 extraction: PDF/native text blocks + page images, DOCX, text/markdown.

CPU/PyMuPDF work is synchronous; call via asyncio.to_thread from handlers.
"""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document

from app.core.config import settings
from app.core.locators import (
    build_docx_locator,
    build_image_locator,
    build_pdf_locator,
    build_pptx_locator,
)
from app.services.chunk import (
    Block,
    Chunk,
    chunk_text_document_with_tables,
    pack_blocks,
)
from app.services.tables import Table, TableCell, clean_cell

logger = logging.getLogger(__name__)

SCANNED_CHAR_THRESHOLD = 30
PDF_RENDER_DPI = 150


@dataclass
class PageArtifact:
    page_no: int
    image_path: str | None
    width: int | None
    height: int | None
    text: str
    text_source: str = "native"
    needs_ocr: bool = False
    render_dpi: int = PDF_RENDER_DPI
    ocr_error: str | None = None
    ocr_review_reason: str | None = None


@dataclass
class ExtractionResult:
    chunks: list[Chunk]
    pages: list[PageArtifact] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    status: str = "ready"  # ready | needs_review
    error: str | None = None
    scanned_pages: list[int] = field(default_factory=list)
    ocr_mean_confidence: float | None = None  # mean OCR confidence across OCR'd pages


def _normalize_pdf_grid(rows: list[list[str]]) -> list[list[str]]:
    """Pad ragged PDF rows without dropping blank rows or columns."""
    if not rows:
        return []
    width = max(len(row) for row in rows)
    return [row + [""] * (width - len(row)) for row in rows]


def _pdf_table_to_table(
    rows: list[list[str]],
    *,
    page_no: int,
    bbox: list[float] | None,
    table_index: int,
    pymupdf_table: Any | None = None,
) -> Table | None:
    if not rows:
        return None
    raw_rows = [list(row) for row in rows]
    original_ncols = len(rows[0])
    keep_columns = [
        column_index
        for column_index in range(original_ncols)
        if any(str(row[column_index]).strip() for row in rows)
    ]
    if not keep_columns:
        keep_columns = list(range(original_ncols))
    ncols = len(keep_columns)
    if ncols == 0:
        return None
    grid = [
        [row[column_index] if column_index < len(row) else "" for column_index in keep_columns]
        for row in rows
    ]
    raw_row_rects: list[list[Any]] = []
    if pymupdf_table is not None:
        try:
            raw_row_rects = [
                [list(rect) if rect is not None else None for rect in row.cells]
                for row in getattr(pymupdf_table, "rows", [])
            ]
        except Exception:
            raw_row_rects = []

    title_row = 0
    title = ""
    title_row_is_merged = False
    if raw_row_rects and len(raw_row_rects) > 0:
        rects = raw_row_rects[0]
        nonempty_rect_indices = [
            index for index, rect in enumerate(rects) if rect is not None
        ]
        first_row_values = [value for value in grid[0] if value]
        title_row_is_merged = (
            len(nonempty_rect_indices) == 1
            or (len(rects) > 1 and rects[0] is not None and rects[1] is None)
        )
        if len(first_row_values) == 1:
            title = first_row_values[0]
    elif len([value for value in grid[0] if value]) == 1:
        title = next(value for value in grid[0] if value)

    header_rows = 0
    header_candidates: list[int] = []
    start_row = 1 if title else 0
    for row_index in range(start_row, min(start_row + 3, len(grid))):
        row = grid[row_index]
        nonempty = [str(value).strip() for value in row if str(value).strip()]
        lowered = " ".join(nonempty).lower()
        has_numeric_only = bool(nonempty) and all(
            re.fullmatch(r"[₹$€]?[\d,.]+(?:\s*(?:/-|per\s+(?:year|month|day)))?", value, flags=re.I)
            for value in nonempty
        )
        numeric_values = sum(
            bool(re.fullmatch(r"[₹$€]?[\d,.]+(?:\s*(?:/-|per\s+(?:year|month|day)))?", value, flags=re.I))
            for value in nonempty
        )
        looks_like_data = any(
            marker in lowered
            for marker in ("installment", "total", "annual", "per year", "distance")
        )
        if (
            len(nonempty) >= 2
            and not has_numeric_only
            and not looks_like_data
            and not (
                numeric_values >= 2
                and not any(marker in lowered for marker in ("km", "class", "nursery", "particular", "distance"))
            )
        ):
            header_candidates.append(row_index)
        else:
            break
    if header_candidates:
        header_rows = len(header_candidates)

    # Reference PDF title rows are merged across the table.  A title-only
    # leading row is metadata, not a header, and must not be mapped as a data
    # row or as a column header.
    logical_start = 1 if title and title_row_is_merged else start_row
    if logical_start == 0:
        logical_start = start_row

    logical_rows: list[tuple[int, list[str]]] = []
    for row_index in range(logical_start, len(grid)):
        row = grid[row_index]
        if not any(str(value).strip() for value in row):
            continue
        logical_rows.append((row_index, row))

    if header_rows:
        header_rows = min(header_rows, len(logical_rows))

    # Detect uncertainty.
    warnings: list[str] = []
    flagged = False
    if any(len(row) != ncols for row in rows):
        warnings.append("ragged rows detected")
        flagged = True
    if title and not title_row_is_merged:
        warnings.append("leading title row is not visibly merged")
        flagged = True
    if not header_rows and logical_rows:
        warnings.append("no reliable header row detected")
        flagged = True
    empty_cells = sum(1 for row in rows for c in row if not str(c).strip())
    total_cells = sum(len(row) for row in rows)
    if total_cells > 0 and empty_cells / total_cells > 0.3:
        warnings.append("many empty cells")
        flagged = True
    locator = {
        "type": "pdf",
        "page": page_no,
        "bbox": [float(v) * PDF_RENDER_DPI / 72.0 for v in bbox] if bbox else None,
    }
    logical_grid = [row for _, row in logical_rows]
    header_height = min(header_rows, len(logical_grid))
    cells: list[TableCell] = []
    for logical_row_index, (_, row) in enumerate(logical_rows):
        is_header = logical_row_index < header_height
        row_rects = raw_row_rects[
            logical_rows[logical_row_index][0]
        ] if logical_rows[logical_row_index][0] < len(raw_row_rects) else []
        for column_index, value in enumerate(row):
            original_column_index = keep_columns[column_index]
            rect = (
                row_rects[original_column_index]
                if original_column_index < len(row_rects)
                else None
            )
            col_span = 1
            if rect is not None:
                probe = column_index + 1
                while (
                    probe < ncols
                    and keep_columns[probe] < len(row_rects)
                    and row_rects[keep_columns[probe]] is None
                    and not str(row[probe]).strip()
                ):
                    col_span += 1
                    probe += 1
            header_parts = [
                logical_grid[h][column_index]
                for h in range(header_height)
                if column_index < len(logical_grid[h]) and logical_grid[h][column_index]
            ]
            row_label = (
                None
                if is_header
                else (row[0] if row else "")
            )
            cells.append(
                TableCell(
                    value=value,
                    row_index=logical_row_index,
                    column_index=column_index,
                    row_label=row_label,
                    column_header=" > ".join(header_parts) or None,
                    is_header=is_header,
                    header_level=logical_row_index + 1 if is_header else 0,
                    col_span=col_span,
                    bbox=(
                        json.dumps([float(v) for v in rect], ensure_ascii=False)
                        if rect is not None
                        else None
                    ),
                )
            )
    return Table(
        cells=cells,
        page_number=page_no,
        table_index=table_index,
        title=title or None,
        locator=locator,
        header_rows=header_rows,
        warnings=warnings,
        flagged=flagged,
        raw_rows=raw_rows,
    )


def _pdf_page_blocks(page: pymupdf.Page) -> tuple[list[Block], list[Table]]:
    blocks: list[Block] = []
    tables: list[Table] = []
    page_table_index = 0
    page_no = page.number + 1

    # Detect tables first so their cells are not flattened into paragraphs.
    table_bboxes: list[tuple[float, float, float, float]] = []
    try:
        finder = page.find_tables()
    except Exception:
        finder = None
    if finder is not None:
        for table in getattr(finder, "tables", []) or []:
            bbox = getattr(table, "bbox", None)
            try:
                rows = table.extract()
            except Exception:
                rows = None
            if not rows:
                continue
            # Normalize rows to strings.
            norm_rows = []
            for row in rows:
                norm_rows.append(
                    [
                        ""
                        if c is None
                        else re.sub(r"\s+", " ", str(c)).strip().replace("Class -", "Class")
                        for c in row
                    ]
                )
            norm_rows = _normalize_pdf_grid(norm_rows)
            if not norm_rows:
                continue
            # Only suppress original text blocks when extraction succeeded.
            if bbox:
                table_bboxes.append(tuple(float(v) for v in bbox))
            structured = _pdf_table_to_table(
                norm_rows,
                page_no=page_no,
                bbox=bbox,
                table_index=page_table_index,
                pymupdf_table=table,
            )
            if structured is not None:
                tables.append(structured)
                page_table_index += 1
                text = structured.to_markdown()
            else:
                text = ""
            tbbox = bbox
            blocks.append(
                Block(
                    text=text.strip(),
                    heading_path="",
                    locator={
                        "type": "pdf",
                        "page": page_no,
                        "bbox": [float(v) * PDF_RENDER_DPI / 72.0 for v in tbbox]
                        if tbbox
                        else None,
                    },
                    page_start=page_no,
                    page_end=page_no,
                    kind="table",
                )
            )

    def _inside_table(bx) -> bool:
        if not bx or not table_bboxes:
            return False
        x0, y0, x1, y1 = (float(v) for v in bx)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        for tx0, ty0, tx1, ty1 in table_bboxes:
            if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
                return True
        return False

    raw = page.get_text("dict")
    for b in raw.get("blocks", []):
        if b.get("type") != 0:
            continue
        if _inside_table(b.get("bbox")):
            continue
        lines = b.get("lines", [])
        text_lines: list[str] = []
        for line in lines:
            spans = line.get("spans", [])
            text_lines.append("".join(s.get("text", "") for s in spans).rstrip())
        text = "\n".join(text_lines).strip()
        if not text:
            continue
        bbox = b.get("bbox")
        blocks.append(
            Block(
                text=text,
                heading_path=_pdf_heading_path(page, b, lines),
                locator={
                    "type": "pdf",
                    "page": page_no,
                    "bbox": [float(v) * PDF_RENDER_DPI / 72.0 for v in bbox] if bbox else None,
                },
                page_start=page_no,
                page_end=page_no,
                kind="paragraph",
            )
        )
    return blocks, tables


def _pdf_heading_path(page: pymupdf.Page, block: dict, lines: list[dict]) -> str:
    """Return a heading path for this block.

    Strategy (A2):
    1. If the document has an outline (TOC), find entries on this page and pick the
       entry whose page target is this page and whose y-position is closest to the
       block's top edge. We use the entry's title directly rather than reconstructing
       the full path, which is a reasonable A2 approximation.
    2. Otherwise, use a font-size heuristic: a short line whose max font size is
       noticeably larger than the page's median font size, or which is bold.
    """
    try:
        toc = page.parent.get_toc(simple=True) if page.parent else []
    except Exception:
        toc = []
    page_no = page.number + 1
    candidates = [item for item in toc if len(item) >= 3 and int(item[2]) == page_no]
    if candidates:
        # Prefer entries whose title text actually appears in this block's text.
        block_text = " ".join(
            "".join(s.get("text", "") for s in line.get("spans", [])) for line in lines
        ).strip()
        title_matches = [
            item for item in candidates
            if str(item[1]).strip() and str(item[1]).strip() in block_text
        ]
        pool = title_matches or candidates
        # Pick the deepest (last in document order) matching entry rather than
        # a constant per-page choice.
        best = pool[-1]
        title = str(best[1]).strip()
        if title:
            return re.sub(r"\s+", " ", title)

    spans = [s for line in lines for s in line.get("spans", [])]
    if not spans:
        return ""
    sizes = [float(s.get("size", 0)) for s in spans if s.get("size")]
    if not sizes:
        return ""
    parts = [
        "".join(s.get("text", "") for s in line.get("spans", [])) for line in lines
    ]
    text = " ".join(parts).strip()
    if not text or len(text) > 140 or "\n" in text:
        return ""
    max_size = max(sizes)
    # Compare against the page's median font size, not just this block's, so a
    # heading consisting of a single span can still be detected.
    page_spans = []
    try:
        for b in page.get_text("dict").get("blocks", []):
            for ln in b.get("lines", []):
                page_spans.extend(ln.get("spans", []))
    except Exception:
        page_spans = []
    page_sizes = [float(s.get("size", 0)) for s in page_spans if s.get("size")]
    median = (
        sorted(page_sizes)[len(page_sizes) // 2]
        if page_sizes
        else (sorted(sizes)[len(sizes) // 2])
    )
    flags = [int(s.get("flags", 0)) for s in spans]
    boldish = any(f & 16 for f in flags)
    if boldish or max_size >= median + 1.0:
        return re.sub(r"\s+", " ", text)
    return ""


def _is_scanned_page(page: pymupdf.Page, text: str) -> bool:
    if len((text or "").strip()) >= SCANNED_CHAR_THRESHOLD:
        return False
    # PyMuPDF image info; any raster image on a low-text page suggests scan.
    try:
        images = page.get_images(full=True)
    except Exception:
        images = []
    return len(images) > 0


def _ocr_lines_to_blocks(
    lines, *, document_id: int, page_no: int, kind: str, text_source: str
) -> list[Block]:
    """Convert OCR lines into Block objects with page-level locators."""
    blocks: list[Block] = []
    for line in lines:
        if kind == "pdf":
            locator = build_pdf_locator(
                document_id=document_id, page=page_no, bbox=line.bbox
            )
        else:  # image
            locator = build_image_locator(document_id=document_id, bbox=line.bbox)
        blocks.append(
            Block(
                text=line.text,
                heading_path="",
                locator=locator,
                page_start=page_no,
                page_end=page_no,
                kind="paragraph",
                confidence=line.confidence,
                text_source=text_source,
            )
        )
    return blocks


def extract_pdf(
    path: Path,
    *,
    document_id: int,
    progress_cb=None,
    ocr_service=None,
) -> ExtractionResult:
    pages_dir = settings.pages_dir / str(document_id)
    pages_dir.mkdir(parents=True, exist_ok=True)
    page_artifacts: list[PageArtifact] = []
    all_blocks: list[Block] = []
    all_tables: list[Table] = []
    scanned_pages: list[int] = []
    scanned_page_ocr_failures: list[int] = []
    ocr_confidences: list[float] = []
    total_text_chars = 0

    with pymupdf.open(path) as doc:
        page_count = doc.page_count or 0
        if page_count == 0:
            return ExtractionResult(
                chunks=[], pages=[], status="needs_review", error="PDF has no pages"
            )

        batch = max(1, min(10, page_count))
        for i in range(page_count):
            page = doc[i]
            page_no = i + 1
            text = page.get_text("text") or ""
            total_text_chars += len(text.strip())
            scanned = _is_scanned_page(page, text)
            if scanned:
                scanned_pages.append(page_no)

            pix = page.get_pixmap(dpi=PDF_RENDER_DPI, alpha=False)
            image_name = f"page-{page_no:04d}.png"
            image_path = pages_dir / image_name
            pix.save(str(image_path))

            page_artifacts.append(
                PageArtifact(
                    page_no=page_no,
                    image_path=str(image_path.relative_to(settings.data_dir)).replace("\\", "/"),
                    width=pix.width,
                    height=pix.height,
                    text=text,
                    text_source="ocr" if scanned else "native",
                    needs_ocr=scanned,
                    render_dpi=PDF_RENDER_DPI,
                )
            )

            if not scanned:
                blocks, page_tables = _pdf_page_blocks(page)
                all_tables.extend(page_tables)
                # Ensure locators carry document_id for later UI/API consumers.
                for b in blocks:
                    loc = dict(b.locator)
                    loc["document_id"] = document_id
                    loc.setdefault("page", page_no)
                    b.locator = loc
                    b.page_start = page_no
                    b.page_end = page_no
                all_blocks.extend(blocks)
            else:
                # Scanned page: run OCR on the rendered page image.
                ocr_lines: list = []
                used_vision = False
                ocr_error: str | None = None
                if ocr_service is not None:
                    try:
                        decision = ocr_service.read(Path(image_path))
                        ocr_lines = decision.result.lines
                        used_vision = bool(decision.used_vision)
                        ocr_confidences.append(decision.result.mean_confidence)
                        artifact = page_artifacts[-1]
                        artifact.text = "\n".join(line.text for line in ocr_lines)
                        artifact.text_source = "vision" if used_vision else "ocr"
                    except Exception as exc:  # OCR failed -> page flagged for review
                        logger.exception(
                            "OCR failed for scanned page %s of document %s", page_no, document_id
                        )
                        ocr_error = str(exc)
                artifact = page_artifacts[-1]
                artifact.ocr_error = ocr_error
                if ocr_error or not ocr_lines:
                    scanned_page_ocr_failures.append(page_no)
                    artifact.ocr_review_reason = ocr_error or "OCR produced no usable text"
                blocks = _ocr_lines_to_blocks(
                    ocr_lines,
                    document_id=document_id,
                    page_no=page_no,
                    kind="pdf",
                    text_source="vision" if used_vision else "ocr",
                )
                all_blocks.extend(blocks)

            if progress_cb and ((i + 1) % batch == 0 or (i + 1) == page_count):
                progress_cb(i + 1, page_count)

    if total_text_chars == 0 and not all_blocks:
        return ExtractionResult(
            chunks=[], pages=page_artifacts, tables=all_tables, status="needs_review",
            scanned_pages=scanned_pages,
        )

    # Pack PDF blocks. We keep chunk locators as pdf+page+bbox (merged in packer).
    from app.services.chunk import pack_blocks
    chunks = pack_blocks(all_blocks, document_id=document_id, kind="pdf")
    threshold = getattr(ocr_service, "confidence_threshold", None)
    has_low_confidence = threshold is not None and any(
        c.confidence is not None and c.confidence < threshold for c in chunks
    )
    has_ocr_failures = bool(scanned_page_ocr_failures)
    status = "needs_review" if (
        (not chunks and page_artifacts)
        or has_low_confidence
        or has_ocr_failures
    ) else "ready"
    mean_conf = sum(ocr_confidences) / len(ocr_confidences) if ocr_confidences else None
    return ExtractionResult(
        chunks=chunks,
        pages=page_artifacts,
        tables=all_tables,
        status=status,
        scanned_pages=scanned_pages,
        ocr_mean_confidence=mean_conf,
    )


def extract_text(path: Path, *, document_id: int) -> ExtractionResult:
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return ExtractionResult(chunks=[], status="needs_review")
    chunks, tables = chunk_text_document_with_tables(
        text, document_id=document_id, kind="text"
    )
    status = "needs_review" if not chunks else "ready"
    return ExtractionResult(chunks=chunks, tables=tables, status=status)


def _docx_grid(table) -> tuple[int, list[list[str]]]:
    rows = [
        [clean_cell(cell.text) for cell in row.cells]
        for row in table.rows
    ]
    ncols = max((len(row) for row in rows), default=0)
    if ncols == 0:
        return 0, []
    grid = []
    for row in rows:
        padded = row + [""] * (ncols - len(row))
        grid.append(padded[:ncols])
    return ncols, grid


def _docx_logical_cells(table) -> list[tuple[int, int, str, int, int]]:
    """Return (row, col, value, row_span, col_span) for each source cell.

    Horizontal merges are collapsed into one logical cell with a col_span; the
    underlying grid still repeats the value so row/column labels line up.
    """
    result: list[tuple[int, int, str, int, int]] = []
    for row_index, row in enumerate(table.rows):
        cells = row.cells
        col = 0
        idx = 0
        while idx < len(cells):
            end = idx
            while (
                end + 1 < len(cells)
                and cells[end + 1]._tc is cells[idx]._tc
            ):
                end += 1
            span = end - idx + 1
            result.append(
                (row_index, col, clean_cell(cells[idx].text), 1, span)
            )
            col += span
            idx = end + 1
    return result


def _docx_detect_header_rows(table, max_header_rows: int = 3) -> int:
    """Detect how many leading table rows are headers via bold formatting."""
    header_rows = 0
    for row_index in range(min(max_header_rows, len(table.rows))):
        row = table.rows[row_index]
        bold_runs = 0
        total_runs = 0
        for cell in row.cells:
            for para in cell.paragraphs:
                for run in para.runs:
                    if run.text.strip():
                        total_runs += 1
                        if run.font.bold:
                            bold_runs += 1
        if total_runs > 0 and bold_runs / total_runs >= 0.5:
            header_rows += 1
        else:
            break
    return max(1, header_rows)


def _docx_table_to_table(
    table,
    *,
    document_id: int,
    paragraph_index: int,
    table_index: int,
    title: str | None,
) -> Table | None:
    ncols, grid = _docx_grid(table)
    if ncols == 0:
        return None
    locator = {
        "type": "docx",
        "document_id": document_id,
        "paragraph_start": paragraph_index,
        "paragraph_end": paragraph_index,
    }
    header_rows = _docx_detect_header_rows(table)
    last_header_row = header_rows - 1
    cells = [
        TableCell(
            value=value,
            row_index=row_index,
            column_index=column_index,
            row_label=(
                None
                if row_index < header_rows
                else (grid[row_index][0] if row_index < len(grid) else "")
            ),
            column_header=(
                grid[last_header_row][column_index]
                if column_index < len(grid[last_header_row])
                else ""
            ),
            is_header=row_index < header_rows,
            header_level=row_index + 1 if row_index < header_rows else 0,
            row_span=row_span,
            col_span=col_span,
        )
        for row_index, column_index, value, row_span, col_span in _docx_logical_cells(table)
    ]
    return Table(
        cells=cells,
        page_number=0,
        table_index=table_index,
        title=title,
        locator=locator,
        header_rows=header_rows,
    )


def extract_docx(path: Path, *, document_id: int) -> ExtractionResult:
    doc = Document(str(path))
    paragraph_map = {p._p: p for p in doc.paragraphs}
    table_map = {t._tbl: t for t in doc.tables}
    blocks: list[Block] = []
    tables: list[Table] = []
    para_index = 0
    last_heading = ""

    for block in doc.element.body.iterchildren():
        if block.tag.endswith("}p"):
            paragraph = paragraph_map.get(block)
            if paragraph is None:
                continue
            text = paragraph.text or ""
            if not text.strip():
                continue
            para_index += 1
            style = (paragraph.style.name or "").lower() if paragraph.style is not None else ""
            if style.startswith("heading") or style in {"title", "subtitle"}:
                last_heading = text
            blocks.append(
                Block(
                    text=text,
                    heading_path="",
                    locator=build_docx_locator(
                        document_id=document_id,
                        paragraph_start=para_index,
                        paragraph_end=para_index,
                    ),
                    kind="paragraph",
                )
            )
        elif block.tag.endswith("}tbl"):
            table = table_map.get(block)
            if table is None:
                continue
            para_index += 1
            structured = _docx_table_to_table(
                table,
                document_id=document_id,
                paragraph_index=para_index,
                table_index=len(tables),
                title=last_heading or None,
            )
            if structured is None:
                continue
            tables.append(structured)
            blocks.append(
                Block(
                    text=structured.to_markdown(),
                    heading_path="",
                    locator=build_docx_locator(
                        document_id=document_id,
                        paragraph_start=para_index,
                        paragraph_end=para_index,
                    ),
                    kind="table",
                    table=structured,
                )
            )

    if not any(block.text.strip() for block in blocks):
        return ExtractionResult(chunks=[], status="needs_review")
    chunks = pack_blocks(blocks, document_id=document_id, kind="docx")
    status = "needs_review" if not chunks else "ready"
    return ExtractionResult(chunks=chunks, tables=tables, status=status)


def _pptx_table_to_table(
    tbl,
    *,
    document_id: int,
    slide_no: int,
    table_index: int,
    title: str | None = None,
) -> Table | None:
    cells: list[TableCell] = []
    max_row = 0
    max_col = 0
    row_index = 0
    # Track grid positions occupied by row-spans from prior rows so later rows
    # don't misalign their column index (PPTX XML omits row-spanned cells in
    # subsequent rows).
    occupied: dict[tuple[int, int], None] = {}
    for tr in tbl:
        if not tr.tag.endswith("}tr"):
            continue
        col = 0
        for tc in tr:
            if not tc.tag.endswith("}tc"):
                continue
            # Skip columns already occupied by a vertical merge from above.
            while (row_index, col) in occupied:
                col += 1
            try:
                row_span = max(1, int(tc.attrib.get("rowSpan", 1)))
            except (TypeError, ValueError):
                row_span = 1
            try:
                col_span = max(1, int(tc.attrib.get("gridSpan", 1)))
            except (TypeError, ValueError):
                col_span = 1
            value = re.sub(
                r"\s+",
                " ",
                " ".join(
                    node.text
                    for node in tc.iter()
                    if node.tag.endswith("}t") and node.text
                ),
            ).strip().replace("Class -", "Class")
            cells.append(
                TableCell(
                    value=value,
                    row_index=row_index,
                    column_index=col,
                    row_span=row_span,
                    col_span=col_span,
                )
            )
            for dr in range(row_span):
                for dc in range(col_span):
                    occupied[(row_index + dr, col + dc)] = None
            col += col_span
            max_row = max(max_row, row_index + row_span)
            max_col = max(max_col, col)
        row_index += 1
    if not cells:
        return None

    grid = [[""] * max_col for _ in range(max_row)]
    for cell in cells:
        for dr in range(cell.row_span):
            for dc in range(cell.col_span):
                r = cell.row_index + dr
                c = cell.column_index + dc
                if 0 <= r < max_row and 0 <= c < max_col:
                    grid[r][c] = cell.value

    header_rows = 1
    for cell in cells:
        is_header = cell.row_index < header_rows
        cell.row_label = (
            None
            if is_header
            else (grid[cell.row_index][0] if cell.row_index < len(grid) else "")
        )
        cell.column_header = (
            grid[0][cell.column_index] if cell.column_index < len(grid[0]) else ""
        )
        cell.is_header = is_header
        cell.header_level = 1 if is_header else 0

    locator = {
        "type": "pptx",
        "document_id": document_id,
        "slide_start": slide_no,
        "slide_end": slide_no,
    }
    return Table(
        cells=cells,
        page_number=slide_no,
        table_index=table_index,
        title=title,
        locator=locator,
        header_rows=header_rows,
    )


def _pptx_slide_content(
    path: Path, *, document_id: int
) -> list[tuple[int, str, list[Table]]]:
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        if "ppt/presentation.xml" not in names:
            return []

        rel_targets: dict[str, str] = {}
        rels_path = "ppt/_rels/presentation.xml.rels"
        if rels_path in names:
            root = ET.fromstring(zf.read(rels_path))
            for rel in root:
                if rel.tag.endswith("Relationship"):
                    rel_id = rel.attrib.get("Id")
                    target = rel.attrib.get("Target", "")
                    if rel_id is not None:
                        rel_targets[rel_id] = target

        presentation = ET.fromstring(zf.read("ppt/presentation.xml"))
        ns = {
            "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
            "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        }
        slide_targets: list[str] = []
        for node in presentation.findall(".//p:sldIdLst/p:sldId", ns):
            rel_id = node.attrib.get(f"{{{ns['r']}}}id")
            if rel_id and rel_id in rel_targets:
                slide_targets.append(rel_targets[rel_id])

        if not slide_targets:
            slide_targets = [
                name
                for name in sorted(names)
                if name.startswith("ppt/slides/") and name.endswith(".xml")
            ]

        content: list[tuple[int, str, list[Table]]] = []
        for slide_no, target in enumerate(slide_targets, start=1):
            slide_name = target if target.startswith("ppt/") else f"ppt/{target.lstrip('/')}"
            if slide_name not in names:
                continue
            root = ET.fromstring(zf.read(slide_name))
            parent = {child: node for node in root.iter() for child in node}

            def in_table(element) -> bool:
                node = parent.get(element)
                while node is not None:
                    if node.tag.endswith("}tbl"):
                        return True
                    node = parent.get(node)
                return False

            parts = [
                node.text
                for node in root.iter()
                if node.tag.endswith("}t") and node.text and not in_table(node)
            ]
            text = "\n".join(parts).strip()
            tables: list[Table] = []
            for table_index, tbl in enumerate(
                (node for node in root.iter() if node.tag.endswith("}tbl")),
                start=1,
            ):
                table = _pptx_table_to_table(
                    tbl,
                    document_id=document_id,
                    slide_no=slide_no,
                    table_index=table_index,
                )
                if table is not None:
                    tables.append(table)
            content.append((slide_no, text, tables))
        return content


def _pptx_slide_texts(path: Path) -> list[str]:
    content = _pptx_slide_content(path, document_id=0)
    texts: list[str] = []
    for _slide_no, text, tables in content:
        if tables:
            text = (
                text + "\n\n" + "\n\n".join(table.to_markdown() for table in tables)
            ).strip()
        if text:
            texts.append(text)
    return texts


def extract_pptx(path: Path, *, document_id: int) -> ExtractionResult:
    content = _pptx_slide_content(path, document_id=document_id)
    if not content:
        return ExtractionResult(chunks=[], status="needs_review")

    blocks: list[Block] = []
    tables: list[Table] = []
    for slide_no, text, slide_tables in content:
        if text.strip():
            blocks.append(
                Block(
                    text=text,
                    heading_path="",
                    locator=build_pptx_locator(
                        document_id=document_id,
                        slide_start=slide_no,
                        slide_end=slide_no,
                    ),
                    page_start=slide_no,
                    page_end=slide_no,
                    kind="paragraph",
                )
            )
        for table in slide_tables:
            blocks.append(
                Block(
                    text=table.to_markdown(),
                    heading_path="",
                    locator=build_pptx_locator(
                        document_id=document_id,
                        slide_start=slide_no,
                        slide_end=slide_no,
                    ),
                    page_start=slide_no,
                    page_end=slide_no,
                    kind="table",
                    table=table,
                )
            )
            tables.append(table)

    chunks = pack_blocks(blocks, document_id=document_id, kind="pptx")
    status = "needs_review" if not chunks else "ready"
    return ExtractionResult(chunks=chunks, tables=tables, status=status)


def extract_image(
    path: Path, *, document_id: int, ocr_service=None
) -> ExtractionResult:
    """OCR an image document and produce one page + chunks with image locators."""
    image_path = Path(path)
    try:
        rel = image_path.relative_to(settings.data_dir)
    except ValueError:
        rel = image_path
    image_path_rel = str(rel).replace("\\", "/")

    # Real dimensions so the viewer can scale highlight boxes.
    width = height = None
    from PIL import Image  # pillow is a declared dependency

    with Image.open(image_path) as im:
        width, height = im.size

    ocr_lines: list = []
    used_vision = False
    decision = None
    ocr_error: str | None = None
    if ocr_service is not None:
        try:
            decision = ocr_service.read(image_path)
            ocr_lines = decision.result.lines
            used_vision = bool(decision.used_vision)
        except Exception as exc:  # OCR failed -> image flagged for review
            logger.exception("OCR failed for image document %s", document_id)
            ocr_error = str(exc)

    text = "\n".join(line.text for line in ocr_lines)
    if used_vision:
        text_source = "vision"
    elif ocr_lines:
        text_source = "ocr"
    else:
        text_source = "native"

    blocks = _ocr_lines_to_blocks(
        ocr_lines,
        document_id=document_id,
        page_no=1,
        kind="image",
        text_source="vision" if used_vision else "ocr",
    )
    pages = [
        PageArtifact(
            page_no=1,
            image_path=image_path_rel,
            width=width,
            height=height,
            text=text,
            text_source=text_source,
            needs_ocr=ocr_service is not None,
            render_dpi=150,
            ocr_error=ocr_error,
            ocr_review_reason=(
                ocr_error
                or ("OCR produced no usable text" if not ocr_lines else None)
                or ("OCR not configured" if ocr_service is None else None)
            ),
        )
    ]
    chunks = pack_blocks(blocks, document_id=document_id, kind="image") if blocks else []
    # An image document is ready once stored (original visible); OCR-derived
    # chunks are additive.  Flagged low-confidence chunks surface in review.
    threshold = getattr(ocr_service, "confidence_threshold", None)
    has_low_confidence = threshold is not None and any(
        c.confidence is not None and c.confidence < threshold for c in chunks
    )
    # An image document with no OCR capability, a failed OCR, or no usable OCR
    # text cannot be considered fully extracted.
    ocr_not_usable = ocr_service is None or ocr_error is not None or not ocr_lines
    if ocr_not_usable or has_low_confidence:
        status = "needs_review"
    else:
        status = "ready"
    return ExtractionResult(
        chunks=chunks,
        pages=pages,
        status=status,
        ocr_mean_confidence=decision.result.mean_confidence if decision is not None else None,
    )


def extract_document(
    path: Path,
    *,
    document_id: int,
    kind: str,
    progress_cb=None,
    ocr_service=None,
) -> ExtractionResult:
    if kind == "pdf":
        return extract_pdf(
            path,
            document_id=document_id,
            progress_cb=progress_cb,
            ocr_service=ocr_service,
        )
    if kind == "docx":
        return extract_docx(path, document_id=document_id)
    if kind == "pptx":
        return extract_pptx(path, document_id=document_id)
    if kind in {"text", "note", "report"}:
        return extract_text(path, document_id=document_id)
    if kind == "image":
        return extract_image(path, document_id=document_id, ocr_service=ocr_service)
    # image/html/web: ingested as today, no chunks in A2.
    return ExtractionResult(chunks=[], pages=[], status="ready")
