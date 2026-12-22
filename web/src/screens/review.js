import {
  correctChunk,
  getDocumentPages,
  getDocumentChunks,
  listDocuments,
  pageImageUrl,
} from "../api.js";

export function mountReview(container) {
  container.innerHTML = `
    <div class="review">
      <div class="review-header">
        <a href="#/library" class="btn btn-link">← Back to Library</a>
        <h2>Review OCR regions</h2>
        <p class="review-subtitle">Low-confidence OCR chunks and pages where OCR yielded no usable text. Saving a correction stores it as <code>text_source='manual'</code> and re-indexes it for search.</p>
        <div class="review-toolbar">
          <span id="review-count" class="review-count">0 items</span>
        </div>
      </div>
      <p id="review-error" class="review-error" role="alert" hidden></p>
      <div id="review-list" class="review-list"></div>
      <p id="review-empty" class="review-empty" style="display:none;">
        No OCR regions need review. All extracted text is confirmed or above the confidence threshold.
      </p>
    </div>
  `;

  const listEl = container.querySelector("#review-list");
  const emptyEl = container.querySelector("#review-empty");
  const countEl = container.querySelector("#review-count");
  const errorEl = container.querySelector("#review-error");
  const pageCache = new Map(); // docId -> pages[]

  let items = [];

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text ?? "";
    return div.innerHTML;
  }

  function whereLabel(chunk) {
    const loc = chunk.locator || {};
    if (loc.type === "pdf") return `p.${chunk.locator.page ?? chunk.page_start ?? "?"}`;
    if (loc.type === "image") return "image";
    if (chunk.page_start) return `p.${chunk.page_start}`;
    return "chunk";
  }

  async function load() {
    try {
      const docsRes = await listDocuments();
      const docs = docsRes.documents || [];
      items = [];
      for (const doc of docs) {
        const [chunksRes, pagesRes] = await Promise.all([
          getDocumentChunks(doc.id, { flagged: true }),
          getDocumentPages(doc.id),
        ]);
        const chunks = chunksRes.chunks || [];
        const pages = pagesRes.pages || [];
        pageCache.set(doc.id, pages);

        for (const chunk of chunks) {
          const pageNo = chunk.page_start || (chunk.locator && chunk.locator.page);
          const page = pages.find((p) => p.page_no === pageNo);
          items.push({ doc, chunk, page, kind: "chunk" });
        }

         for (const page of pages) {
           if (page.ocr_error || page.ocr_review_reason || !page.text) {
             items.push({ doc, page, kind: "pageError" });
           }
         }
      }
      countEl.textContent = `${items.length} item${items.length === 1 ? "" : "s"}`;
      render();
    } catch (err) {
      errorEl.textContent = `Could not load review queue: ${err.message}`;
      errorEl.hidden = false;
    }
  }

  function render() {
    listEl.innerHTML = "";
    if (!items.length) {
      emptyEl.style.display = "block";
      return;
    }
    emptyEl.style.display = "none";
    for (const item of items) listEl.appendChild(buildCard(item));
  }

  function buildCard(item) {
    if (item.kind === "pageError") {
      return buildPageErrorCard(item);
    }
    return buildChunkCard(item);
  }

  function buildChunkCard({ doc, chunk, page }) {
    const card = document.createElement("article");
    card.className = "review-card";
    const conf = chunk.confidence == null ? "n/a" : Math.round(chunk.confidence * 100) + "%";
    card.innerHTML = `
      <div class="review-meta">
        <div class="review-doc">${escapeHtml(doc.title)} <span class="review-kind">(${escapeHtml(doc.kind)})</span></div>
        <div class="review-loc">#${chunk.ordinal} &middot; ${escapeHtml(whereLabel(chunk))} &middot; confidence ${conf} &middot; ${escapeHtml(chunk.text_source)}</div>
      </div>
      <div class="review-body">
        <div class="review-crop-wrap">
          <label class="review-crop-label">Original image region</label>
          <canvas class="review-crop" aria-label="Original image region" width="260" height="120"></canvas>
        </div>
        <div class="review-editor">
          <label class="review-edit-label">Corrected text</label>
          <textarea class="review-textarea" rows="4">${escapeHtml(chunk.text)}</textarea>
          <button class="btn btn-primary review-save" type="button">Save correction</button>
          <p class="review-status" role="status"></p>
          <a href="#/document/${doc.id}" class="btn btn-link review-open">Open in viewer</a>
        </div>
      </div>
    `;

    const canvas = card.querySelector(".review-crop");
    const textarea = card.querySelector(".review-textarea");
    const save = card.querySelector(".review-save");
    const status = card.querySelector(".review-status");

    if (page && chunk.locator && chunk.locator.bbox) {
      drawCrop(canvas, doc.id, page, chunk.locator.bbox);
    }

    save.addEventListener("click", async () => {
      const text = textarea.value.trim();
      if (!text) {
        status.textContent = "Correction must not be blank.";
        return;
      }
      save.disabled = true;
      status.textContent = "Saving…";
      try {
        await correctChunk(doc.id, chunk.id, text);
        items = items.filter((i) => i.kind === "chunk" && i.chunk.id !== chunk.id);
        countEl.textContent = `${items.length} item${items.length === 1 ? "" : "s"}`;
        render();
        if (!items.length) emptyEl.style.display = "block";
      } catch (err) {
        status.textContent = `Could not save: ${err.message}`;
        save.disabled = false;
      }
    });

    return card;
  }

  function buildPageErrorCard({ doc, page }) {
    const card = document.createElement("article");
    card.className = "review-card review-card-page-error";
    card.innerHTML = `
      <div class="review-meta">
        <div class="review-doc">${escapeHtml(doc.title)} <span class="review-kind">(${escapeHtml(doc.kind)})</span></div>
        <div class="review-loc">Page ${escapeHtml(String(page.page_no))} &middot; OCR failed &middot; no text extracted</div>
      </div>
      <div class="review-body">
        <div class="review-page-error">
          <label class="review-crop-label">Page image</label>
          <img class="review-page-img" src="${pageImageUrl(doc.id, page.page_no)}" alt="Page ${page.page_no}" />
          <p class="review-page-error-msg">${escapeHtml(page.ocr_error || "OCR produced no usable text")}</p>
        </div>
        <a href="#/document/${doc.id}" class="btn btn-link review-open">Open in viewer</a>
      </div>
    `;
    return card;
  }

  function drawCrop(canvas, docId, page, bbox) {
    if (!bbox || bbox.length !== 4 || !page) return;
    const [x0, y0, x1, y1] = bbox.map(Number);
    const cropW = Math.max(1, x1 - x0);
    const cropH = Math.max(1, y1 - y0);
    canvas.width = cropW;
    canvas.height = cropH;
    const img = new Image();
    img.src = pageImageUrl(docId, page.page_no);
    img.onload = () => {
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, x0, y0, cropW, cropH, 0, 0, cropW, cropH);
    };
  }

  load();

  return {
    unmount: () => {
      container.innerHTML = "";
    },
  };
}
