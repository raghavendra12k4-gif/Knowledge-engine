export function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

// Human-readable "where in the document" text for a source locator.
// Supports the locator types from the spec: pdf, image, docx, note, web.
export function sourceLocationText(source) {
  if (!source) return "Document";
  if (
    source.retrieval_type === "structured_table" ||
    (source.chunk_id == null &&
      source.table_id != null &&
      source.row_index != null &&
      source.column_index != null)
  ) {
    const parts = [source.table_title || `Table ${source.table_id}`];
    if (source.row_label) parts.push(`row ${source.row_label}`);
    if (source.column_header) parts.push(`column ${source.column_header}`);
    if (source.value != null) parts.push(`value ${source.value}`);
    return parts.join(" \u00b7 ");
  }
  const loc = source.locator || {};
  const page =
    source.page_start != null
      ? source.page_start
      : loc.page != null
        ? loc.page
        : source.page_end != null
          ? source.page_end
          : null;

  switch (loc.type) {
    case "pdf":
      return page != null ? `Page ${page}` : "Document";
    case "image":
      return "Image region";
    case "docx":
      if (loc.paragraph_start != null && loc.paragraph_end != null)
        return `Paragraphs ${loc.paragraph_start}\u2013${loc.paragraph_end}`;
      if (loc.paragraph_start != null) return `Paragraph ${loc.paragraph_start}`;
      return "Document";
    case "note":
      if (loc.line_start != null && loc.line_end != null)
        return `Lines ${loc.line_start}\u2013${loc.line_end}`;
      if (loc.line_start != null) return `Line ${loc.line_start}`;
      return "Document";
    case "web":
      return "Web page";
    default:
      return page != null ? `Page ${page}` : "Document";
  }
}

// A chunk is low-confidence OCR when it came from OCR and is flagged for review.
export function isLowConfidenceOCR(source) {
  if (!source) return false;
  return source.text_source === "ocr" && (source.flagged === true || source.flagged === 1);
}

export function ocrWarningHTML(source) {
  if (!isLowConfidenceOCR(source)) return "";
  return `<span class="cite-ocr" title="Source contains low-confidence OCR text" aria-label="Source contains low-confidence OCR text">&#9888;</span>`;
}

export function citationChipHTML(sourceId, source) {
  const label = escapeHtml((source && source.title) || "document");
  const location = sourceLocationText(source);
  const warning = ocrWarningHTML(source);
  return `<button class="cite" data-source="${escapeHtml(
    sourceId
  )}" title="${location} \u00b7 ${label}">[${escapeHtml(sourceId)}]</button>${warning}`;
}

export function renderCitations(text, sources) {
  return String(text ?? "").replace(/\[S(\d+)\]/g, (match, id) => {
    const source = sources && sources[`S${id}`];
    return source ? citationChipHTML(`S${id}`, source) : match;
  });
}
