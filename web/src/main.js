import "./styles/tokens.css";
import "./style.css";
import { health } from "./api.js";
import { mountLibrary } from "./screens/library.js";
import { mountViewer } from "./screens/viewer.js";
import { mountReview } from "./screens/review.js";
import { mountSearch } from "./screens/search.js";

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
        <a href="#/review" class="btn btn-link">Review flagged OCR</a>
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
  const docMatch = (path || "").match(/^#\/document\/(\d+)$/);
  if (path === "#/library") {
    currentMount = mountLibrary(app);
  } else if (path === "#/review") {
    currentMount = mountReview(app);
  } else if (path === "#/search") {
    currentMount = mountSearch(app);
  } else if (docMatch) {
    currentMount = mountViewer(app, Number(docMatch[1]));
  } else {
    renderHome();
  }
}

window.addEventListener("hashchange", () => navigate(location.hash));
navigate(location.hash || "#/");
