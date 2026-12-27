"""A2 extraction: PDF/native text blocks + page images, DOCX, text/markdown.

CPU/PyMuPDF work is synchronous; call via asyncio.to_thread from handlers.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from docx import Document

from app.core.config import settings
from app.core.locators import build_image_locator, build_pdf_locator, build_pptx_locator
from app.services.chunk import Block, Chunk, chunk_docx_paragraphs, chunk_text_document, pack_blocks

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
    status: str = "ready"  # ready | needs_review
    error: str | None = None
    scanned_pages: list[int] = field(default_factory=list)
    ocr_mean_confidence: float | None = None  # mean OCR confidence across OCR'd pages


def _pdf_page_blocks(page: pymupdf.Page) -> list[Block]:
    blocks: list[Block] = []
    page_no = page.number + 1

    # Detect tables first so their cells are not flattened into paragraphs.
    table_bboxes: list[tuple[float, float, float, float]] = []
    try:
        tables = page.find_tables()
    except Exception:
        tables = None
    if tables is not None:
        for table in getattr(tables, "tables", []) or []:
            bbox = getattr(table, "bbox", None)
            if bbox:
                table_bboxes.append(tuple(float(v) for v in bbox))
            try:
                rows = table.extract()
            except Exception:
                rows = None
            if not rows:
                continue
            # Normalize rows to strings.
            norm_rows = []
            for row in rows:
                norm_rows.append(["" if c is None else re.sub(r"\s+", " ", str(c)).strip().replace("Class -", "Class") for c in row])
            if not norm_rows:
                continue
            header = norm_rows[0]
            md_lines = [" | ".join(header), " | ".join(["---"] * len(header))]
            for row in norm_rows[1:]:
                # pad row
                padded = row + [""] * (len(header) - len(row))
                md_lines.append(" | ".join(padded[: len(header)]))
            # Also emit explicit cell-to-header mappings to aid retrieval.
            mapping_lines = []
            for row in norm_rows[1:]:
                padded = row + [""] * (len(header) - len(row))
                pairs = [
                    f"{h}: {v}" for h, v in zip(header, padded[: len(header)]) if h or v
                ]
                if pairs:
                    row_label = padded[0] if padded else ""
                    if row_label and len(pairs) > 1:
                        mapping_lines.append(f"{row_label} — " + "; ".join(pairs[1:]))
                    else:
                        mapping_lines.append("; ".join(pairs))
            text = "\n".join(md_lines)
            if mapping_lines:
                text = text + "\n\n" + "\n".join(mapping_lines)
            tbbox = bbox
            blocks.append(
                Block(
                    text=text.strip(),
                    heading_path="",
                    locator={
                        "type": "pdf",
                        "page": page_no,
                        "bbox": [float(v) * PDF_RENDER_DPI / 72.0 for v in tbbox] if tbbox else None,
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
    return blocks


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
                blocks = _pdf_page_blocks(page)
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
            chunks=[], pages=page_artifacts, status="needs_review",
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
        status=status,
        scanned_pages=scanned_pages,
        ocr_mean_confidence=mean_conf,
    )


def extract_text(path: Path, *, document_id: int) -> ExtractionResult:
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return ExtractionResult(chunks=[], status="needs_review")
    chunks = chunk_text_document(text, document_id=document_id, kind="text")
    status = "needs_review" if not chunks else "ready"
    return ExtractionResult(chunks=chunks, status=status)


def extract_docx(path: Path, *, document_id: int) -> ExtractionResult:
    doc = Document(str(path))
    paragraphs: list[str] = []
    for block in doc.element.body.iterchildren():
        if block.tag.endswith("}p"):
            # find corresponding paragraph
            for p in doc.paragraphs:
                if p._p is block:
                    paragraphs.append(p.text or "")
                    break
        elif block.tag.endswith("}tbl"):
            # find table
            for t in doc.tables:
                if t._tbl is block:
                    rows = [[re.sub(r"\s+", " ", c.text).strip().replace("Class -", "Class") for c in row.cells] for row in t.rows]
                    if not rows:
                        break
                    header = rows[0]
                    md = [" | ".join(header), " | ".join(["---"] * len(header))]
                    mappings = []
                    for row in rows[1:]:
                        padded = row + [""] * (len(header) - len(row))
                        md.append(" | ".join(padded[: len(header)]))
                        pairs = [f"{h}: {v}" for h, v in zip(header, padded[: len(header)]) if h or v]
                        if pairs:
                            row_label = padded[0] if padded else ""
                            if row_label and len(pairs) > 1:
                                mappings.append(f"{row_label} — " + "; ".join(pairs[1:]))
                            else:
                                mappings.append("; ".join(pairs))
                    table_text = "\n".join(md)
                    if mappings:
                        table_text += "\n\n" + "\n".join(mappings)
                    paragraphs.append(table_text)
                    break
    if not any(p.strip() for p in paragraphs):
        return ExtractionResult(chunks=[], status="needs_review")
    chunks = chunk_docx_paragraphs(paragraphs, document_id=document_id)
    status = "needs_review" if not chunks else "ready"
    return ExtractionResult(chunks=chunks, status=status)


def _pptx_slide_texts(path: Path) -> list[str]:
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

        text_by_slide: list[str] = []
        for target in slide_targets:
            slide_name = target if target.startswith("ppt/") else f"ppt/{target.lstrip('/')}"
            if slide_name not in names:
                continue
            root = ET.fromstring(zf.read(slide_name))
            parts = [node.text for node in root.iter() if node.tag.endswith("}t") and node.text]
            text = "\n".join(parts).strip()
            # Preserve PPTX table structure (cell-to-header) when present.
            table_blocks: list[str] = []
            for tbl in root.iter():
                if not tbl.tag.endswith("}tbl"):
                    continue
                rows: list[list[str]] = []
                for tr in tbl:
                    if not tr.tag.endswith("}tr"):
                        continue
                    cells = []
                    for tc in tr:
                        if not tc.tag.endswith("}tc"):
                            continue
                    cell_text = re.sub(r"\s+", " ", " ".join(
                        node.text for node in tc.iter() if node.tag.endswith("}t") and node.text
                    )).strip().replace("Class -", "Class")
                    cells.append(cell_text)
                    if cells:
                        rows.append(cells)
                if not rows:
                    continue
                header = rows[0]
                md = [" | ".join(header), " | ".join(["---"] * len(header))]
                mappings = []
                for row in rows[1:]:
                    padded = row + [""] * (len(header) - len(row))
                    md.append(" | ".join(padded[: len(header)]))
                pairs = [f"{h}: {v}" for h, v in zip(header, padded[: len(header)]) if h or v]
                if pairs:
                    row_label = padded[0] if padded else ""
                    if row_label and len(pairs) > 1:
                        mappings.append(f"{row_label} — " + "; ".join(pairs[1:]))
                    else:
                        mappings.append("; ".join(pairs))
                ttext = "\n".join(md)
                if mappings:
                    ttext += "\n\n" + "\n".join(mappings)
                table_blocks.append(ttext)
            if table_blocks:
                text = (text + "\n\n" + "\n\n".join(table_blocks)).strip()
            if text:
                text_by_slide.append(text)
        return text_by_slide


def extract_pptx(path: Path, *, document_id: int) -> ExtractionResult:
    slides = _pptx_slide_texts(path)
    if not slides:
        return ExtractionResult(chunks=[], status="needs_review")

    blocks: list[Block] = []
    for idx, slide_text in enumerate(slides, start=1):
        text = (slide_text or "").strip()
        if not text:
            continue
        blocks.append(
            Block(
                text=text,
                heading_path="",
                locator=build_pptx_locator(
                    document_id=document_id,
                    slide_start=idx,
                    slide_end=idx,
                ),
                page_start=idx,
                page_end=idx,
                kind="paragraph",
            )
        )

    chunks = pack_blocks(blocks, document_id=document_id, kind="pptx")
    status = "needs_review" if not chunks else "ready"
    return ExtractionResult(chunks=chunks, status=status)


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
