import "./viewer.css";
import {
  addDocumentComment,
  correctChunk,
  getDocument,
  getDocumentChunks,
  getDocumentComments,
  getDocxParagraphs,
  getDocumentPages,
  getTable,
  pageImageUrl,
  updateDocxParagraphs,
} from "../api.js";

export function mountViewer(container, docId, target = {}) {
  container.innerHTML = `
    <div class="viewer">
      <div class="viewer-header">
        <a href="#/library" class="btn btn-link">← Back to Library</a>
        <h2 id="viewer-title">Loading…</h2>
        <p id="viewer-meta" class="viewer-meta"></p>
<p id="viewer-error" class="library-error" role="alert" hidden></p>
        <div id="viewer-tools" class="viewer-tools"></div>
      </div>
      <div class="viewer-body">
        <section class="viewer-pages" id="viewer-pages" aria-label="Page images"></section>
        <section class="viewer-chunks" aria-label="Chunks">
          <h3>Chunks</h3>
          <div id="viewer-chunks-list" class="viewer-chunks-list"></div>
        </section>
      </div>
    </div>
  `;

  const titleEl = container.querySelector("#viewer-title");
  const metaEl = container.querySelector("#viewer-meta");
const errorEl = container.querySelector("#viewer-error");
  const toolsEl = container.querySelector("#viewer-tools");
  const pagesEl = container.querySelector("#viewer-pages");
  const chunksEl = container.querySelector("#viewer-chunks-list");
  let activeChunkId = null;
  const targetPage = target.page ? Number(target.page) : null;
  const targetBbox = target.bbox;
  const targetChunk = target.chunk ? Number(target.chunk) : null;
  const targetTable = target.table_id != null ? Number(target.table_id) : null;
  const targetRow = target.row_index != null ? Number(target.row_index) : null;
  const targetColumn = target.column_index != null ? Number(target.column_index) : null;

  function showError(message) {
    errorEl.textContent = message;
    errorEl.hidden = false;
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text ?? "";
    return div.innerHTML;
  }

  function drawHighlight(pageWrap, bbox, width, height) {
    if (!bbox || bbox.length !== 4 || !width || !height) return;
    const img = pageWrap.querySelector("img");
    if (!img) return;
    const [x0, y0, x1, y1] = bbox.map(Number);
    const scaleX = img.clientWidth / width;
    const scaleY = img.clientHeight / height;
    const hl = document.createElement("div");
    hl.className = "viewer-highlight";
    hl.style.left = `${x0 * scaleX}px`;
    hl.style.top = `${y0 * scaleY}px`;
    hl.style.width = `${Math.max(2, (x1 - x0) * scaleX)}px`;
    hl.style.height = `${Math.max(2, (y1 - y0) * scaleY)}px`;
    pageWrap.appendChild(hl);
  }

  function drawOriginalCrop(canvas, page, bbox) {
    if (!bbox || bbox.length !== 4 || !page) return;
    const [x0, y0, x1, y1] = bbox.map(Number);
    const cropWidth = Math.max(1, x1 - x0);
    const cropHeight = Math.max(1, y1 - y0);
    canvas.width = cropWidth;
    canvas.height = cropHeight;
    const img = new Image();
    img.onload = () => {
      const ctx = canvas.getContext("2d");
      ctx.drawImage(
        img,
        x0,
        y0,
        cropWidth,
        cropHeight,
        0,
        0,
        cropWidth,
        cropHeight,
      );
    };
    img.src = pageImageUrl(docId, page.page_no);
  }

  function clearHighlights() {
    container.querySelectorAll(".viewer-highlight").forEach((el) => el.remove());
  }

  function renderPages(doc, pages, targetPage, bbox) {
    pagesEl.innerHTML = "";
    if (!pages.length) {
      const msg = document.createElement("p");
      msg.className = "viewer-empty";
      msg.textContent =
        doc.kind === "pdf"
          ? "No rendered pages available."
          : "No page images for this file type.";
      pagesEl.appendChild(msg);
      return;
    }

    function parseBbox(value) {
      if (Array.isArray(value)) return value.map(Number);
      if (typeof value !== "string") return null;
      try {
        const parsed = JSON.parse(value);
        return Array.isArray(parsed) ? parsed.map(Number) : null;
      } catch {
        return value
          .split(",")
          .map((part) => Number(part.trim()))
          .filter((part) => Number.isFinite(part));
      }
    }

    async function applyTableTarget(pages) {
      if (targetTable == null || targetRow == null || targetColumn == null) return;
      try {
        const table = await getTable(targetTable);
        if (!table || table.document_id !== docId) return;
        const cell = (table.cells || []).find(
          (candidate) =>
            Number(candidate.row_index) === targetRow &&
            Number(candidate.column_index) === targetColumn,
        );
        if (!cell) return;
        const pageNo = table.page_number || targetPage;
        const bbox = parseBbox(cell.bbox);
        if (pageNo) {
          const pageWrap = container.querySelector(`#page-${pageNo}`);
          if (pageWrap) pageWrap.scrollIntoView({ behavior: "smooth", block: "start" });
        }
        if (pageNo && bbox && bbox.length === 4) {
          const page = pages.find((candidate) => candidate.page_no === pageNo);
          const pageWrap = container.querySelector(`#page-${pageNo} .viewer-page-image`);
          if (page && pageWrap) {
            const image = pageWrap.querySelector("img");
            const draw = () => drawHighlight(pageWrap, bbox, page.width, page.height);
            if (image?.complete) draw();
            else image?.addEventListener("load", draw, { once: true });
          }
        }
      } catch (err) {
        showError(`Could not load table cell: ${err.message}`);
      }
    }
    for (const page of pages) {
      const wrap = document.createElement("div");
      wrap.className = "viewer-page";
      wrap.id = `page-${page.page_no}`;
      wrap.dataset.page = String(page.page_no);
      const label = document.createElement("div");
      label.className = "viewer-page-label";
      label.textContent = `Page ${page.page_no}`;
      const imgWrap = document.createElement("div");
      imgWrap.className = "viewer-page-image";
      const img = document.createElement("img");
      img.alt = `Page ${page.page_no}`;
      img.loading = "lazy";
      img.src = pageImageUrl(docId, page.page_no);
      imgWrap.appendChild(img);
      wrap.append(label, imgWrap);
      pagesEl.appendChild(wrap);
      if (targetPage === page.page_no && bbox) {
        img.addEventListener("load", () =>
          drawHighlight(imgWrap, bbox, page.width, page.height)
        );
        if (img.complete) drawHighlight(imgWrap, bbox, page.width, page.height);
      }
    }
  }

  function selectChunk(chunk, pages) {
    activeChunkId = chunk.id;
    container.querySelectorAll(".chunk-card").forEach((el) => {
      el.classList.toggle("active", Number(el.dataset.chunkId) === chunk.id);
    });
    clearHighlights();
    const pageNo = chunk.page_start || chunk.locator?.page;
    const bbox = chunk.locator?.bbox;
    if (pageNo) {
      const target = container.querySelector(`#page-${pageNo}`);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
      if (bbox) {
        const page = pages.find((p) => p.page_no === pageNo);
        if (page) {
          const wrap = target?.querySelector(".viewer-page-image");
          if (wrap) drawHighlight(wrap, bbox, page.width, page.height);
        }
      }
    }
  }

  function renderChunks(chunks, pages) {
    chunksEl.innerHTML = "";
    if (!chunks.length) {
      const msg = document.createElement("p");
      msg.className = "viewer-empty";
      msg.textContent = "No searchable chunks yet.";
      chunksEl.appendChild(msg);
      return;
    }
    for (const chunk of chunks) {
      const card = document.createElement("article");
      card.className = "chunk-card";
      card.dataset.chunkId = String(chunk.id);
      const loc = chunk.locator || {};
      const where =
        loc.type === "pdf"
          ? `p.${loc.page ?? chunk.page_start ?? "?"}`
          : loc.type === "pptx"
            ? `slide ${loc.slide_start ?? chunk.page_start ?? "?"}-${loc.slide_end ?? loc.slide_start ?? chunk.page_end ?? "?"}`
            : loc.type === "docx"
              ? `¶ ${loc.paragraph_start}-${loc.paragraph_end}`
              : loc.type === "note"
                ? `lines ${loc.line_start}-${loc.line_end}`
                : loc.type || "chunk";
      card.innerHTML = `
        <div class="chunk-meta">
          <span>#${chunk.ordinal}</span>
          <span>${escapeHtml(where)}</span>
          ${chunk.flagged ? '<span class="chunk-warning">Needs review</span>' : ""}
          ${chunk.text_source === "manual" ? '<span class="chunk-manual">Manual correction</span>' : ""}
          ${chunk.heading_path ? `<span class="chunk-path">${escapeHtml(chunk.heading_path)}</span>` : ""}
        </div>
        <pre class="chunk-text">${escapeHtml(chunk.text)}</pre>
      `;
      card.addEventListener("click", (event) => {
        if (!event.target.closest("textarea,button")) selectChunk(chunk, pages);
      });

      if (chunk.flagged) {
        const review = document.createElement("div");
        review.className = "chunk-review";
        const pageNo = chunk.page_start || chunk.locator?.page;
        const page = pages.find((p) => p.page_no === pageNo);
        const bbox = chunk.locator?.bbox;
        const crop = document.createElement("canvas");
        crop.className = "chunk-crop";
        crop.setAttribute("aria-label", "Original image region");
        if (page && bbox) drawOriginalCrop(crop, page, bbox);

        const editor = document.createElement("div");
        editor.className = "chunk-editor";
        const label = document.createElement("label");
        label.textContent = "Correct OCR text";
        const textarea = document.createElement("textarea");
        textarea.value = chunk.text;
        textarea.rows = 4;
        const save = document.createElement("button");
        save.type = "button";
        save.className = "btn";
        save.textContent = "Save correction";
        const status = document.createElement("p");
        status.className = "chunk-save-status";
        status.setAttribute("role", "status");

        save.addEventListener("click", async () => {
          const text = textarea.value.trim();
          if (!text) {
            status.textContent = "Correction must not be blank.";
            return;
          }
          save.disabled = true;
          status.textContent = "Saving…";
          try {
            await correctChunk(docId, chunk.id, text);
            chunk.text = text;
            chunk.flagged = false;
            chunk.text_source = "manual";
            renderChunks(chunks, pages);
          } catch (err) {
            status.textContent = `Could not save: ${err.message}`;
            save.disabled = false;
          }
        });

        label.appendChild(textarea);
        editor.append(label, save, status);
        review.append(crop, editor);
        card.appendChild(review);
      }
      chunksEl.appendChild(card);
    }
  }

  function renderTools(doc) {
    toolsEl.innerHTML = "";
    if (doc.kind === "docx") {
      const button = document.createElement("button");
      button.className = "btn btn-link";
      button.textContent = "Edit paragraphs";
      button.addEventListener("click", async () => {
        try {
          const data = await getDocxParagraphs(docId);
          openParagraphsDialog(data.paragraphs);
        } catch (err) {
          showError(`Could not load DOCX: ${err.message}`);
        }
      });
      toolsEl.appendChild(button);
    }
    const commentButton = document.createElement("button");
    commentButton.className = "btn btn-link";
    commentButton.textContent = "Add comment";
    commentButton.addEventListener("click", async () => {
      const page = Number(window.prompt("Page number:", "1") || "1");
      const text = window.prompt("Comment text:");
      if (!text) return;
      try {
        await addDocumentComment(docId, { page, text });
        await renderComments(docId);
      } catch (err) {
        showError(`Could not add comment: ${err.message}`);
      }
    });
    toolsEl.appendChild(commentButton);
    const clear = document.createElement("button");
    clear.className = "btn btn-link";
    clear.textContent = "Clear comments";
    clear.addEventListener("click", async () => {
      if (!window.confirm("Clear all comments?")) return;
      try {
        await clearDocumentComments(docId);
        await renderComments(docId);
      } catch (err) {
        showError(`Could not clear comments: ${err.message}`);
      }
    });
    toolsEl.appendChild(clear);
    const list = document.createElement("div");
    list.className = "viewer-comments";
    list.id = "viewer-comments";
    toolsEl.appendChild(list);
    renderComments(docId);
  }

  async function renderComments(docId) {
    const list = container.querySelector("#viewer-comments");
    if (!list) return;
    try {
      const data = await getDocumentComments(docId);
      const comments = data.comments || [];
      list.innerHTML = comments.length
        ? comments
            .map(
              (comment) =>
                `<div class="viewer-comment"><strong>Page ${comment.page}</strong> ${escapeHtml(
                  comment.text
                )}</div>`
            )
            .join("")
        : '<span class="viewer-comment muted">No comments.</span>';
    } catch (err) {
      list.textContent = `Could not load comments: ${err.message}`;
    }
  }

  function openParagraphsDialog(paragraphs) {
    const dialog = document.createElement("dialog");
    dialog.className = "document-dialog";
    dialog.innerHTML = `
      <form method="dialog" class="dialog-close"><button class="btn btn-link">Close</button></form>
      <h3>Edit DOCX paragraphs</h3>
      <p class="ask-hint">Editing replaces each paragraph's text. Saving re-runs extraction and indexing.</p>
      <textarea id="paragraph-editor" class="note-content" rows="20" style="width:100%;font-family:var(--mono);"></textarea>
      <div class="note-editor-tools" style="margin-top:8px;">
        <button class="btn btn-primary" id="paragraph-save">Save & reprocess</button>
        <span id="paragraph-status" class="note-save-status"></span>
      </div>
    `;
    dialog.querySelector("textarea").value = paragraphs.join("\n\n");
    dialog.querySelector("#paragraph-save").addEventListener("click", async () => {
      const status = dialog.querySelector("#paragraph-status");
      const save = dialog.querySelector("#paragraph-save");
      const text = dialog.querySelector("textarea").value;
      const paragraphs = text
        .split(/\n\s*\n/)
        .map((paragraph) => paragraph.trim())
        .filter(Boolean);
      save.disabled = true;
      status.textContent = "Saving…";
      try {
        await updateDocxParagraphs(docId, paragraphs);
        status.textContent = "Queued for reprocessing.";
        dialog.close();
        await load();
      } catch (err) {
        status.textContent = `Could not save: ${err.message}`;
        save.disabled = false;
      }
    });
    document.body.appendChild(dialog);
    dialog.showModal();
  }

  async function load() {
    try {
      const [doc, pagesRes, chunksRes] = await Promise.all([
        getDocument(docId),
        getDocumentPages(docId),
        getDocumentChunks(docId),
      ]);
      titleEl.textContent = doc.title;
      metaEl.textContent = `${doc.kind} · ${doc.status}${doc.error ? ` · ${doc.error}` : ""}`;
      const pages = pagesRes.pages || [];
      const chunks = chunksRes.chunks || [];
      renderTools(doc);
      renderPages(doc, pages, targetPage, targetBbox);
      renderChunks(chunks, pages);
      if (targetTable != null) await applyTableTarget(pages);
      if (targetChunk) {
        const chunk = chunks.find((c) => c.id === targetChunk);
        if (chunk) selectChunk(chunk, pages);
      }
    } catch (err) {
      titleEl.textContent = "Document";
      showError(`Could not load document: ${err.message}`);
    }
  }

  load();

  return {
    unmount: () => {
      container.innerHTML = "";
    },
  };
}
