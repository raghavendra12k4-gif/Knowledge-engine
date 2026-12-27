import "./notes.css";
import {
  createNote,
  deleteNote,
  getDailyNote,
  getNote,
  listNotes,
  suggestNotes,
  updateNote,
} from "../api.js";

const SAVE_DEBOUNCE_MS = 2000;
const PREVIEW_DEBOUNCE_MS = 150;

const HTML_ESCAPES = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => HTML_ESCAPES[char]);
}

function escapeAttr(value) {
  return escapeHtml(value).replace(/\//g, "&#47;");
}

function renderInline(text, resolveLink) {
  let source = escapeHtml(text);
  const codeSpans = [];

  source = source.replace(/`([^`\n]+)`/g, (_match, code) => {
    codeSpans.push(`<code>${code}</code>`);
    return `\u0000${codeSpans.length - 1}\u0000`;
  });

  source = source.replace(
    /\[\[([^\[\]\n]*?)(?:\|([^\[\]\n]*))?\]\]/g,
    (_match, target, alias) => {
      const cleanTarget = (target ?? "").trim();
      const label = ((alias ?? "").trim() || cleanTarget) || cleanTarget;
      const id = resolveLink(cleanTarget);
      if (id) {
        return `<a class="wikilink" href="#/note/${id}">${escapeHtml(label)}</a>`;
      }
      return `<span class="wikilink wikilink-unresolved">[[${escapeHtml(
        cleanTarget
      )}]]</span>`;
    }
  );

  source = source.replace(
    /\[([^\]\n]+)\]\((https?:\/\/[^\s)]+|#[^)\s]+)\)/g,
    (_match, label, url) =>
      `<a href="${escapeAttr(url)}">${escapeHtml(label)}</a>`
  );

  source = source.replace(/\*\*\*([^*\n]+)\*\*\*/g, "<strong>$1</strong>");
  source = source.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  source = source.replace(
   /(?<![\w*])\*([^*\n]+)\*(?![\w*])/g,
    "<em>$1</em>"
  );

  source = source.replace(/\u0000(\d+)\u0000/g, (_match, index) => {
    return codeSpans[Number(index)] ?? "";
  });
  return source;
}

export function renderMarkdown(markdown, resolveLink) {
  const lines = String(markdown ?? "").replace(/\r\n?/g, "\n").split("\n");
  const html = [];
  const paragraph = [];
  let listType = null;
  let listItems = [];
  let inCode = false;
  let codeLines = [];

  const flushParagraph = () => {
    if (paragraph.length) {
      html.push(`<p>${renderInline(paragraph.join(" "), resolveLink)}</p>`);
      paragraph.length = 0;
    }
  };
  const flushList = () => {
    if (listItems.length) {
      const tag = listType === "ol" ? "ol" : "ul";
      html.push(
        `<${tag}>${listItems
          .map((item) => `<li>${renderInline(item, resolveLink)}</li>`)
          .join("")}</${tag}>`
      );
      listItems = [];
      listType = null;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.replace(/\t/g, "    ");
    const fence = line.match(/^```(\w*)\s*$/);

    if (fence) {
      if (inCode) {
        html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
        codeLines = [];
        inCode = false;
      } else {
        flushParagraph();
        flushList();
        inCode = true;
      }
      continue;
    }

    if (inCode) {
      codeLines.push(rawLine);
      continue;
    }
    if (!line.trim()) {
      flushParagraph();
      flushList();
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/);
    if (heading) {
      flushParagraph();
      flushList();
      const level = heading[1].length;
      html.push(`<h${level}>${renderInline(heading[2], resolveLink)}</h${level}>`);
      continue;
    }

    if (/^---+\s*$/.test(line)) {
      flushParagraph();
      flushList();
      html.push("<hr>");
      continue;
    }

    if (line.startsWith("> ")) {
      flushParagraph();
      flushList();
      html.push(
        `<blockquote>${renderInline(line.slice(2), resolveLink)}</blockquote>`
      );
      continue;
    }

    const listItem =
      line.match(/^\s*[-*]\s+(.*)$/) || line.match(/^\s*\d+\.\s+(.*)$/);
    if (listItem) {
      flushParagraph();
      const type = /^\s*\d+\./.test(line) ? "ol" : "ul";
      if (listType !== type) {
        flushList();
        listType = type;
      }
      listItems.push(listItem[1]);
      continue;
    }

    flushList();
    paragraph.push(line);
  }

  if (inCode) {
    html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
  }
  flushParagraph();
  flushList();
  return html.join("\n");
}

export function mountNotes(container) {
  container.innerHTML = `
    <div class="notes-page">
      <header class="notes-header">
        <div>
          <h2>Notes</h2>
          <p class="notes-subtitle">Markdown notes with wikilinks and backlinks.</p>
        </div>
        <div class="notes-actions">
          <button class="btn" id="daily-note" type="button">Daily note</button>
          <button class="btn btn-primary" id="new-note" type="button">New note</button>
        </div>
      </header>
      <p id="notes-error" class="library-error" role="alert" hidden></p>
      <div id="notes-list" class="notes-list"></div>
    </div>
  `;

  const listEl = container.querySelector("#notes-list");
  const errorEl = container.querySelector("#notes-error");
  let requestId = 0;

  function showError(message) {
    errorEl.textContent = message;
    errorEl.hidden = false;
  }

  function clearError() {
    errorEl.hidden = true;
    errorEl.textContent = "";
  }

  function render(notes) {
    listEl.innerHTML = "";
    if (!notes.length) {
      listEl.innerHTML =
        '<p class="notes-empty">No notes yet. Create one or open a daily note.</p>';
      return;
    }
    for (const note of notes) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "note-card";
      card.addEventListener("click", () => {
        window.location.hash = `#/note/${note.document_id}`;
      });
      const tags = (note.tags || [])
        .map((tag) => `<span class="tag-chip">${escapeHtml(tag)}</span>`)
        .join("");
      card.innerHTML = `
        <span class="note-card-title">${escapeHtml(note.title)}</span>
        <span class="note-card-excerpt">${escapeHtml(note.excerpt || "Empty note")}</span>
        <span class="note-card-meta">
          ${note.backlink_count ? `${note.backlink_count} backlink(s)` : "No backlinks"}
          · ${new Date(note.updated_at).toLocaleString()}
        </span>
        <span class="note-card-tags">${tags}</span>
      `;
      listEl.appendChild(card);
    }
  }

  async function load() {
    const request = ++requestId;
    try {
      clearError();
      const data = await listNotes();
      if (request !== requestId) return;
      render(data.notes || []);
    } catch (error) {
      if (request !== requestId) return;
      showError(`Could not load notes: ${error.message}`);
    }
  }

  container.querySelector("#new-note").addEventListener("click", async () => {
    const title = window.prompt("Note title", "Untitled note");
    if (title === null) return;
    try {
      const note = await createNote({ title: title.trim() || "Untitled note" });
      window.location.hash = `#/note/${note.document.id}`;
    } catch (error) {
      showError(`Could not create note: ${error.message}`);
    }
  });

  container.querySelector("#daily-note").addEventListener("click", async () => {
    try {
      const note = await getDailyNote();
      window.location.hash = `#/note/${note.document.id}`;
    } catch (error) {
      showError(`Could not open daily note: ${error.message}`);
    }
  });

  load();

  return {
    unmount: () => {
      requestId += 1;
      container.innerHTML = "";
    },
  };
}

export function mountNoteEditor(container, noteId) {
  container.innerHTML = `
    <div class="note-editor-page">
      <header class="note-editor-header">
        <a href="#/notes" class="btn btn-link">← Notes</a>
        <input id="note-title" class="note-title-input" type="text" placeholder="Note title" aria-label="Note title" />
        <span id="note-save-status" class="note-save-status" role="status">Loading…</span>
        <div class="note-editor-tools">
          <label class="note-tags-label">Tags
            <input id="note-tags" class="note-tags-input" type="text" placeholder="tag1, tag2" />
          </label>
          <button class="btn btn-link" id="note-delete" type="button">Delete</button>
        </div>
      </header>
      <p id="note-error" class="library-error" role="alert" hidden></p>
      <div class="note-editor-body">
        <section class="note-editor-pane">
          <div class="note-pane-header"><span>Markdown</span><span id="note-word-count"></span></div>
          <textarea id="note-content" class="note-content" spellcheck="true" aria-label="Note markdown"></textarea>
          <div id="wikilink-suggest" class="wikilink-suggest" hidden></div>
        </section>
        <section class="note-preview-pane">
          <div class="note-pane-header"><span>Preview</span></div>
          <div id="note-preview" class="note-preview"></div>
        </section>
      </div>
      <section class="note-links-panel">
        <h3>Backlinks <span id="backlink-count" class="note-count"></span></h3>
        <div id="backlinks" class="note-links"></div>
        <h3>Links out</h3>
        <div id="outgoing" class="note-links"></div>
      </section>
    </div>
  `;

  const titleEl = container.querySelector("#note-title");
  const tagsEl = container.querySelector("#note-tags");
  const contentEl = container.querySelector("#note-content");
  const previewEl = container.querySelector("#note-preview");
  const statusEl = container.querySelector("#note-save-status");
  const wordCountEl = container.querySelector("#note-word-count");
  const errorEl = container.querySelector("#note-error");
  const suggestEl = container.querySelector("#wikilink-suggest");
  const backlinksEl = container.querySelector("#backlinks");
  const outgoingEl = container.querySelector("#outgoing");
  const backlinkCountEl = container.querySelector("#backlink-count");

  let note = null;
  let noteById = new Map();
  let saveTimer = null;
  let previewTimer = null;
  let saving = false;
  let pendingSave = false;
  let dirty = false;
  let selectedIndex = 0;
  let suggestRequest = 0;
  const beforeUnloadHandler = (event) => {
    if (dirty) {
      event.preventDefault();
      event.returnValue = "";
    }
  };

  function showError(message) {
    errorEl.textContent = message;
    errorEl.hidden = false;
  }

  function clearError() {
    errorEl.hidden = true;
    errorEl.textContent = "";
  }

  function setStatus(text) {
    statusEl.textContent = text;
  }

  function renderPreview() {
    const resolveLink = (target) => noteById.get(target.trim())?.document_id ?? null;
    previewEl.innerHTML = renderMarkdown(contentEl.value, resolveLink) ||
      '<p class="note-preview-empty">Nothing to preview.</p>';
    const words = contentEl.value
      .split(/\s+/)
      .filter(Boolean).length;
    wordCountEl.textContent = `${words} word${words === 1 ? "" : "s"}`;
  }

  function renderLinks(payload) {
    const backlinks = payload.backlinks || [];
    backlinkCountEl.textContent = `(${payload.backlink_count ?? backlinks.length})`;
    backlinksEl.innerHTML = backlinks.length
      ? backlinks
          .map(
            (link) =>
              `<button type="button" class="note-link" data-note-id="${link.document_id}"><span>${escapeHtml(
                link.title
              )}</span><small>line ${link.line_start}</small></button>`
          )
          .join("")
      : '<p class="note-empty">No backlinks yet.</p>';

    const outgoing = payload.outgoing || [];
    outgoingEl.innerHTML = outgoing.length
      ? outgoing
          .map((link) =>
            link.resolved
              ? `<button type="button" class="note-link" data-note-id="${link.document_id}"><span>${escapeHtml(
                  link.title
                )}</span><small>${escapeHtml(link.raw_target)}</small></button>`
              : `<span class="note-link note-link-unresolved">[[${escapeHtml(
                  link.raw_target
                )}]]</span>`
          )
          .join("")
      : '<p class="note-empty">No outgoing links.</p>';
  }

  function noteLinkHandler(event) {
    const button = event.target.closest("[data-note-id]");
    if (!button) return;
    window.location.hash = `#/note/${button.dataset.noteId}`;
  }

  backlinksEl.addEventListener("click", noteLinkHandler);
  outgoingEl.addEventListener("click", noteLinkHandler);

  function hideSuggest() {
    suggestEl.hidden = true;
    suggestEl.innerHTML = "";
    suggestEl.dataset.index = "-1";
  }

  function moveSelection(direction) {
    const buttons = [...suggestEl.querySelectorAll("button[data-id]")];
    if (!buttons.length) return;
    selectedIndex = (selectedIndex + direction + buttons.length) % buttons.length;
    [...suggestEl.querySelectorAll("button[data-id]")].forEach((button, index) => {
      button.classList.toggle("selected", index === selectedIndex);
    });
  }

  async function updateSuggest() {
    const value = contentEl.value;
    const caret = contentEl.selectionStart ?? value.length;
    const before = value.slice(0, caret);
    const match = before.match(/\[\[([^\]\n]*)$/);
    if (!match) {
      hideSuggest();
      return;
    }
    const query = match[1];
    const request = ++suggestRequest;
    let options = [];
    try {
      const data = await suggestNotes(query, 8);
      if (request !== suggestRequest) return;
      options = data.notes || [];
    } catch {
      if (request !== suggestRequest) return;
      options = [];
    }
    if (request !== suggestRequest) return;
    selectedIndex = 0;
    if (!options.length) {
      suggestEl.innerHTML = `<button type="button" class="wikilink-suggestion create" data-create="1">Create note “${escapeHtml(
        query
      )}”</button>`;
      suggestEl.dataset.query = query;
      suggestEl.hidden = false;
      suggestEl.dataset.index = "-1";
      return;
    }
    suggestEl.innerHTML = options
      .map(
        (item, index) =>
          `<button type="button" data-id="${item.document_id}" data-title="${escapeAttr(
            item.title
          )}" class="${index === selectedIndex ? "selected" : ""}">${escapeHtml(
            item.title
          )}</button>`
      )
      .join("");
    suggestEl.hidden = false;
    suggestEl.dataset.index = String(selectedIndex);
  }

  function insertWikilink(title, id) {
    const value = contentEl.value;
    const caret = contentEl.selectionStart ?? value.length;
    const match = value.slice(0, caret).match(/\[\[([^\]\n]*)$/);
    if (!match) return;
    const start = caret - match[0].length;
    contentEl.setRangeText(`[[${title}]]`, start, caret, "end");
    contentEl.focus();
    hideSuggest();
    scheduleSave();
    renderPreview();
  }

  async function createNoteFromQuery(query) {
    const title = (query || "").trim() || "Untitled note";
    try {
      const created = await createNote({ title, content: "" });
      noteById.set(created.document.id, {
        document_id: created.document.id,
        title: created.note.title,
      });
      insertWikilink(created.note.title, created.document.id);
    } catch (error) {
      showError(`Could not create note: ${error.message}`);
    }
  }

  suggestEl.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.create) {
      createNoteFromQuery(suggestEl.dataset.query || "");
      return;
    }
    const id = Number(button.dataset.id);
    const title = button.dataset.title;
    insertWikilink(title, id);
  });

  contentEl.addEventListener("input", () => {
    dirty = true;
    setStatus("Unsaved changes");
    window.clearTimeout(previewTimer);
    previewTimer = window.setTimeout(renderPreview, PREVIEW_DEBOUNCE_MS);
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => saveNote(), SAVE_DEBOUNCE_MS);
    updateSuggest();
  });

  contentEl.addEventListener("keydown", (event) => {
    if (suggestEl.hidden) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      moveSelection(1);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      moveSelection(-1);
    } else if (event.key === "Enter" || event.key === "Tab") {
      event.preventDefault();
      const button = suggestEl.querySelector(
        `button[data-id].selected, button.create`
      );
      if (button) button.click();
    } else if (event.key === "Escape") {
      hideSuggest();
    }
  });

  contentEl.addEventListener("blur", () => {
    window.setTimeout(hideSuggest, 100);
  });

  titleEl.addEventListener("input", () => {
    dirty = true;
    setStatus("Unsaved changes");
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => saveNote(), SAVE_DEBOUNCE_MS);
  });

  tagsEl.addEventListener("input", () => {
    dirty = true;
    setStatus("Unsaved changes");
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => saveNote(), SAVE_DEBOUNCE_MS);
  });

  async function saveNote() {
    if (!note) return;
    if (saving) {
      pendingSave = true;
      return;
    }
    window.clearTimeout(saveTimer);
    const content = contentEl.value;
    const title = titleEl.value.trim() || note.note?.title || "Untitled note";
    const tags = tagsEl.value
      .split(",")
      .map((tag) => tag.trim())
      .filter(Boolean);
    const payload = { content };
    if (title !== note.note.title) payload.title = title;
    if (tags.join(",") !== (note.document.tags || []).join(",")) payload.tags = tags;

    if (
      payload.content === note.note.content &&
      !payload.title &&
      !payload.tags
    ) {
      dirty = false;
      setStatus("Saved");
      return;
    }

    saving = true;
    setStatus("Saving…");
    clearError();
    let stillDirty = false;
    try {
      const updated = await updateNote(note.document.id, payload);
      note = updated;
      noteById.set(updated.document.id, {
        document_id: updated.document.id,
        title: updated.note.title,
      });
      stillDirty =
        contentEl.value !== updated.note.content ||
        titleEl.value.trim() !== updated.note.title ||
        tagsEl.value
          .split(",")
          .map((tag) => tag.trim())
          .filter(Boolean)
          .join(",") !== (updated.document.tags || []).join(",");
      dirty = false;
      setStatus(`Saved ${new Date().toLocaleTimeString()}`);
      renderPreview();
      renderLinks(updated);
    } catch (error) {
      setStatus("Save failed");
      showError(`Could not save note: ${error.message}`);
    } finally {
      saving = false;
      if (pendingSave || stillDirty) {
        pendingSave = false;
        saveNote();
      }
    }
  }

  container.querySelector("#note-delete").addEventListener("click", async () => {
    if (!note) return;
    if (!window.confirm(`Delete “${note.note.title}”? This cannot be undone.`)) return;
    try {
      await deleteNote(note.document.id);
      window.location.hash = "#/notes";
    } catch (error) {
      showError(`Could not delete note: ${error.message}`);
    }
  });

  window.addEventListener("beforeunload", beforeUnloadHandler);

  (async function load() {
    try {
      const [data, notes] = await Promise.all([
        getNote(noteId),
        listNotes({ limit: 200 }),
      ]);
      note = data;
      noteById = new Map(
        notes.notes.map((item) => [
          item.document_id,
          { document_id: item.document_id, title: item.title },
        ])
      );
      titleEl.value = note.note.title;
      tagsEl.value = (note.document.tags || []).join(", ");
      contentEl.value = note.note.content;
      renderPreview();
      renderLinks(note);
      setStatus("Loaded");
    } catch (error) {
      setStatus("Failed to load");
      showError(`Could not load note: ${error.message}`);
    }
  })();

  return {
    unmount: () => {
      window.clearTimeout(saveTimer);
      window.clearTimeout(previewTimer);
      window.removeEventListener("beforeunload", beforeUnloadHandler);
      container.innerHTML = "";
    },
  };
}