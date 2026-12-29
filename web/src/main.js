import "./styles/tokens.css";
import "./style.css";
import { health } from "./api.js";
import { mountLibrary } from "./screens/library.js";
import { mountViewer } from "./screens/viewer.js";
import { mountReview } from "./screens/review.js";
import { mountSearch } from "./screens/search.js";
import { mountAsk } from "./screens/ask.js";
import { mountNotes, mountNoteEditor } from "./screens/notes.js";

const app = document.getElementById("app");
let currentMount = null;

function renderHome() {
  app.innerHTML = `
    <div class="home">
      <h1>Knowledge Engine</h1>
      <p id="server-status" class="status">Checking server…</p>
      <nav class="home-nav">
        <a href="#/library" class="btn btn-primary">Go to Library</a>
        <a href="#/search" class="btn btn-link">Search</a>
        <a href="#/notes" class="btn btn-link">Notes</a>
        <a href="#/review" class="btn btn-link">Review flagged OCR</a>
        <a href="#/ask" class="btn btn-link">Ask</a>
      </nav>
    </div>
  `;
  health()
    .then((h) => {
      const statusEl = document.getElementById("server-status");
      if (statusEl) {
        statusEl.textContent = `Server OK (schema v${h.schema_version})`;
        statusEl.classList.add("ok");
      }
    })
    .catch((err) => {
      const statusEl = document.getElementById("server-status");
      if (statusEl) {
        statusEl.textContent = `Server unreachable: ${err.message}`;
        statusEl.classList.add("bad");
      }
    });
}

function unmountCurrent() {
  if (currentMount) {
    currentMount.unmount();
    currentMount = null;
  }
}

function navigate(path) {
  unmountCurrent();
  const docMatch = (path || "").match(/^#\/document\/(\d+)(\?[^#]*)?$/);
  const noteMatch = (path || "").match(/^#\/note\/(\d+)(\?[^#]*)?$/);
  if (path === "#/library") {
    currentMount = mountLibrary(app);
  } else if (path === "#/notes") {
    currentMount = mountNotes(app);
  } else if (noteMatch) {
    currentMount = mountNoteEditor(app, Number(noteMatch[1]));
  } else if (path === "#/review") {
    currentMount = mountReview(app);
  } else if (path === "#/search") {
    currentMount = mountSearch(app);
  } else if (path === "#/ask") {
    currentMount = mountAsk(app);
  } else if (docMatch) {
    const params = new URLSearchParams(docMatch[2] || "");
    const page = params.get("page") ? Number(params.get("page")) : null;
    const bbox = params.get("bbox")
      ? params.get("bbox").split(",").map(Number)
      : null;
    const chunk = params.get("chunk") ? Number(params.get("chunk")) : null;
    const table_id = params.get("table_id") != null ? Number(params.get("table_id")) : null;
    const row_index = params.get("row_index") != null ? Number(params.get("row_index")) : null;
    const column_index = params.get("column_index") != null
      ? Number(params.get("column_index"))
      : null;
    currentMount = mountViewer(app, Number(docMatch[1]), {
      page,
      bbox,
      chunk,
      table_id,
      row_index,
      column_index,
    });
  } else {
    renderHome();
  }
}

window.addEventListener("hashchange", () => navigate(location.hash));
navigate(location.hash || "#/");
