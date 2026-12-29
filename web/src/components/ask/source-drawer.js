import {
  escapeHtml,
  sourceLocationText,
  isLowConfidenceOCR,
} from "./citation.js";

export function createSourceDrawer(container, { onOpenDocument } = {}) {
  const drawerEl = document.createElement("div");
  drawerEl.className = "ask-drawer";
  drawerEl.style.display = "none";
  drawerEl.innerHTML = `
    <div class="ask-drawer-backdrop" id="ask-drawer-backdrop"></div>
    <div class="ask-drawer-panel">
      <button class="btn" id="ask-drawer-close" type="button">Close</button>
      <h3 id="ask-drawer-title">Source</h3>
      <div id="ask-drawer-meta" class="ask-drawer-meta"></div>
      <div id="ask-drawer-actions" class="ask-drawer-actions"></div>
      <div id="ask-drawer-text" class="ask-drawer-text"></div>
    </div>
  `;
  container.appendChild(drawerEl);

  const backdrop = drawerEl.querySelector("#ask-drawer-backdrop");
  const closeBtn = drawerEl.querySelector("#ask-drawer-close");
  const titleEl = drawerEl.querySelector("#ask-drawer-title");
  const metaEl = drawerEl.querySelector("#ask-drawer-meta");
  const actionsEl = drawerEl.querySelector("#ask-drawer-actions");
  const textEl = drawerEl.querySelector("#ask-drawer-text");

  function open(source) {
    const loc = source.locator || {};
    titleEl.textContent = escapeHtml(source.title || "Source");

    const location = sourceLocationText(source);
    const ocr = isLowConfidenceOCR(source);
    const pageBits = [];
    if (source.page_start != null) pageBits.push(`page ${source.page_start}`);
    if (source.page_end != null && source.page_end !== source.page_start) {
      pageBits.push(`\u2013 ${source.page_end}`);
    }

    metaEl.innerHTML = `
      <div><strong>Document:</strong> ${escapeHtml(source.title || "unknown")}</div>
      <div><strong>Location:</strong> ${escapeHtml(location)}</div>
      <div><strong>Extraction:</strong> ${escapeHtml(
        source.text_source || "native"
      )}${ocr ? " \u00b7 low confidence" : ""}</div>
      ${ocr ? '<div class="ask-ocr-warning">&#9888; Source contains low-confidence OCR text</div>' : ""}
    `;

    textEl.textContent = source.text || "";

    actionsEl.innerHTML = "";
    const openViewer = document.createElement("button");
    openViewer.type = "button";
    openViewer.className = "btn btn-primary";
    openViewer.textContent = "Open in document viewer";
    openViewer.addEventListener("click", () => {
      close();
      if (onOpenDocument) {
        onOpenDocument({
          document_id: source.document_id,
          page: source.page_start != null ? source.page_start : loc.page,
          bbox: loc.bbox || source.bbox,
          chunk_id: source.chunk_id,
          table_id: source.table_id != null ? source.table_id : loc.table_id,
          row_index: source.row_index != null ? source.row_index : loc.row_index,
          column_index: source.column_index != null ? source.column_index : loc.column_index,
        });
      }
    });
    actionsEl.appendChild(openViewer);

    if (loc.type === "web" && loc.url) {
      const openWeb = document.createElement("button");
      openWeb.type = "button";
      openWeb.className = "btn";
      openWeb.textContent = "Open source";
      openWeb.addEventListener("click", () => {
        window.open(loc.url, "_blank", "noopener");
      });
      actionsEl.appendChild(openWeb);
    }

    drawerEl.style.display = "block";
  }

  function close() {
    drawerEl.style.display = "none";
  }

  closeBtn.addEventListener("click", close);
  backdrop.addEventListener("click", close);

  return {
    open,
    close,
    unmount: () => {
      close();
      drawerEl.remove();
    },
  };
}
