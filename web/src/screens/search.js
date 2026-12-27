import { rebuildEmbeddings, searchDocuments, subscribeJobEvents } from "../api.js";
import "./search.css";

const KINDS = [
  ["", "All types"],
  ["text", "text"],
  ["pdf", "pdf"],
  ["docx", "docx"],
  ["pptx", "pptx"],
  ["image", "image"],
  ["web", "web"],
  ["note", "note"],
  ["report", "report"],
];

const MODES = [
  ["hybrid", "Hybrid (keyword + semantic)"],
  ["keyword", "Keyword only"],
  ["semantic", "Semantic only"],
];

const MARK_START = "\ue000";
const MARK_END = "\ue001";

export function mountSearch(container) {
  container.innerHTML = `
    <div class="search-page">
      <header class="search-header">
        <div>
          <h2>Search</h2>
          <p class="search-subtitle">Keyword and semantic search across every indexed chunk.</p>
        </div>
        <button class="btn" id="rebuild-btn" type="button">Rebuild embeddings</button>
      </header>

      <form id="search-form" class="search-form">
        <input id="search-q" class="search-q" type="search" placeholder="Search notes, PDFs, docs…" autocomplete="off" />
        <select id="search-mode" aria-label="Search mode">
          ${MODES.map(([value, label]) => `<option value="${value}">${label}</option>`).join("")}
        </select>
        <select id="search-type" aria-label="Document type">
          ${KINDS.map(([value, label]) => `<option value="${value}">${label}</option>`).join("")}
        </select>
        <input id="search-tag" type="text" placeholder="tag" />
        <input id="search-date" type="date" />
        <button class="btn btn-primary" id="search-submit" type="submit">Search</button>
      </form>

      <p id="search-status" class="search-status" role="status"></p>
      <div id="search-results" class="search-results"></div>
    </div>
  `;

  const form = container.querySelector("#search-form");
  const queryInput = container.querySelector("#search-q");
  const modeSelect = container.querySelector("#search-mode");
  const typeSelect = container.querySelector("#search-type");
  const tagInput = container.querySelector("#search-tag");
  const dateInput = container.querySelector("#search-date");
  const statusEl = container.querySelector("#search-status");
  const resultsEl = container.querySelector("#search-results");
  const rebuildBtn = container.querySelector("#rebuild-btn");

  let activeJob = null;
  let lastParams = null;

  function truncate(text, limit = 600) {
    const value = text ?? "";
    return value.length > limit ? `${value.slice(0, limit)}…` : value;
  }

  function locatorLabel(result) {
    const locator = result.locator || {};
    if (locator.type === "pdf") return `page ${locator.page ?? result.page_start ?? "?"}`;
    if (locator.type === "pptx") {
      return `slide ${locator.slide_start ?? result.page_start ?? "?"}${
        locator.slide_end ? `-${locator.slide_end}` : ""
      }`;
    }
    if (locator.type === "docx") {
      return `paragraphs ${locator.paragraph_start}-${locator.paragraph_end}`;
    }
    if (locator.type === "note") return `lines ${locator.line_start}-${locator.line_end}`;
    if (locator.type === "image") return "image region";
    return "";
  }

  function appendHighlighted(parent, highlight, fallback) {
    if (!highlight) {
      parent.textContent = truncate(fallback);
      return;
    }
    let highlighted = false;
    for (const token of highlight.split(new RegExp(`(${MARK_START}|${MARK_END})`))) {
      if (token === MARK_START) {
        highlighted = true;
        continue;
      }
      if (token === MARK_END) {
        highlighted = false;
        continue;
      }
      if (!token) continue;
      if (highlighted) {
        const mark = document.createElement("mark");
        mark.textContent = token;
        parent.appendChild(mark);
      } else {
        parent.appendChild(document.createTextNode(token));
      }
    }
  }

  function renderResults(data) {
    resultsEl.innerHTML = "";
    if (!data.results || data.results.length === 0) {
      const empty = document.createElement("p");
      empty.className = "search-empty";
      empty.textContent = "No matching chunks. Try a different term or mode.";
      resultsEl.appendChild(empty);
      return;
    }

    const meta = document.createElement("p");
    meta.className = "search-meta";
    meta.textContent =
      `${data.results.length} result(s) · ` +
      `${data.counts?.fts_candidates ?? 0} keyword candidate(s) · ` +
      `${data.counts?.vector_candidates ?? 0} semantic candidate(s)`;
    resultsEl.appendChild(meta);

    for (const result of data.results) {
      const article = document.createElement("article");
      article.className = "search-result";

      const head = document.createElement("div");
      head.className = "search-result-head";

      const rank = document.createElement("span");
      rank.className = "search-rank";
      rank.textContent = `#${result.rank}`;

      const title = document.createElement("a");
      title.className = "search-title";
      title.href =
        result.kind === "note"
          ? `#/note/${result.document_id}`
          : `#/document/${result.document_id}`;
      title.textContent = result.title;

      const labels = document.createElement("span");
      labels.className = "search-labels";
      labels.textContent = `${result.kind} · ${result.status}`;

      head.append(rank, title, labels);
      article.appendChild(head);

      const snippet = document.createElement("div");
      snippet.className = "search-snippet";
      appendHighlighted(snippet, result.highlight, result.text);
      article.appendChild(snippet);

      const metaLines = document.createElement("div");
      metaLines.className = "search-meta-lines";
      const where = locatorLabel(result);
      const details = [
        where,
        result.heading_path,
        `${result.token_count} tokens`,
        result.text_source,
      ].filter(Boolean);
      metaLines.textContent = details.join(" · ");
      article.appendChild(metaLines);

      if (result.flagged) {
        const warning = document.createElement("span");
        warning.className = "search-warning";
        warning.textContent = "Needs review (low-confidence OCR)";
        article.appendChild(warning);
      }
      if (result.text_source === "manual") {
        const manual = document.createElement("span");
        manual.className = "search-warning";
        manual.textContent = "Manual correction";
        article.appendChild(manual);
      }

      if (result.matched_terms?.length) {
        const terms = document.createElement("div");
        terms.className = "search-terms";
        const label = document.createElement("span");
        label.textContent = "Matched:";
        terms.appendChild(label);
        for (const term of result.matched_terms) {
          const chip = document.createElement("span");
          chip.className = "term-chip";
          chip.textContent = term;
          terms.appendChild(chip);
        }
        article.appendChild(terms);
      }

      const breakdown = document.createElement("div");
      breakdown.className = "search-breakdown";
      if (result.bm25_rank != null) {
        breakdown.appendChild(
          document.createTextNode(
            `BM25 #${result.bm25_rank} (score ${result.bm25_score.toFixed(2)})`
          )
        );
        breakdown.appendChild(document.createTextNode("  "));
      }
      if (result.vector_rank != null) {
        breakdown.appendChild(
          document.createTextNode(
            `Vector #${result.vector_rank} (score ${result.vector_score.toFixed(3)})`
          )
        );
        breakdown.appendChild(document.createTextNode("  "));
      }
      breakdown.appendChild(
        document.createTextNode(`Score ${result.score.toFixed(4)}`)
      );
      article.appendChild(breakdown);

      const footer = document.createElement("div");
      footer.className = "search-result-footer";
      const open = document.createElement("a");
      open.className = "btn btn-link";
      open.href =
        result.kind === "note"
          ? `#/note/${result.document_id}`
          : `#/document/${result.document_id}`;
      open.textContent =
        result.kind === "note" ? "Open in note" : "Open in viewer";
      footer.appendChild(open);
      article.appendChild(footer);

      resultsEl.appendChild(article);
    }
  }

  async function runSearch() {
    const params = {
      q: queryInput.value.trim(),
      mode: modeSelect.value,
      limit: "20",
    };
    if (typeSelect.value) params.type = typeSelect.value;
    if (tagInput.value.trim()) params.tag = tagInput.value.trim();
    if (dateInput.value) params.date = dateInput.value;

    lastParams = params;
    statusEl.textContent = "Searching…";
    try {
      const data = await searchDocuments(params);
      renderResults(data);
      statusEl.textContent = "";
    } catch (err) {
      statusEl.textContent = `Search failed: ${err.message}`;
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    runSearch();
  });

  rebuildBtn.addEventListener("click", async () => {
    rebuildBtn.disabled = true;
    statusEl.textContent = "Starting embedding rebuild…";
    try {
      const { job_id } = await rebuildEmbeddings(false);
      if (activeJob) activeJob.close();
      activeJob = subscribeJobEvents(job_id, (event) => {
        if (event.progress != null) {
          statusEl.textContent = `Rebuilding embeddings… ${Math.round(event.progress)}%`;
        }
        if (event.kind === "completed") {
          if (activeJob) activeJob.close();
          activeJob = null;
          rebuildBtn.disabled = false;
          const embedded = event.result?.embedded ?? 0;
          statusEl.textContent = `Embedding rebuild complete (${embedded} chunk(s) indexed).`;
          if (lastParams) runSearch();
        } else if (event.kind === "failed") {
          if (activeJob) activeJob.close();
          activeJob = null;
          rebuildBtn.disabled = false;
          statusEl.textContent = `Rebuild failed: ${event.error || "unknown error"}`;
        }
      });
    } catch (err) {
      rebuildBtn.disabled = false;
      statusEl.textContent = `Rebuild failed: ${err.message}`;
    }
  });

  return {
    unmount: () => {
      if (activeJob) activeJob.close();
      container.innerHTML = "";
    },
  };
}