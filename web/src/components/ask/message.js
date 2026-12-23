import { escapeHtml, renderCitations } from "./citation.js";

export function createUserMessage(text) {
  const div = document.createElement("div");
  div.className = "ask-message ask-message-user";
  const meta = document.createElement("div");
  meta.className = "ask-message-meta";
  meta.textContent = "You";
  const body = document.createElement("div");
  body.className = "ask-message-body";
  body.textContent = text;
  div.appendChild(meta);
  div.appendChild(body);
  return div;
}

export function createAssistantShell() {
  const div = document.createElement("div");
  div.className = "ask-message ask-message-assistant";
  const meta = document.createElement("div");
  meta.className = "ask-message-meta";
  meta.textContent = "Assistant";
  div.appendChild(meta);
  const body = document.createElement("div");
  body.className = "ask-message-body";
  div.appendChild(body);
  return { el: div, body };
}

export function renderMessage(message, sources) {
  const div = document.createElement("div");
  div.className = `ask-message ask-message-${message.role}`;
  const meta = document.createElement("div");
  meta.className = "ask-message-meta";
  meta.textContent = message.role === "user" ? "You" : "Assistant";
  div.appendChild(meta);

  const body = document.createElement("div");
  body.className = "ask-message-body";

  // Citations in history messages resolve against the sources stored with that
  // answer; the current streaming answer resolves against the live map.
  const messageSources =
    message.answer && Array.isArray(message.answer.sources)
      ? Object.fromEntries(
          message.answer.sources.map((s) => [s.source_id, s])
        )
      : sources;

  if (message.role === "user") {
    body.textContent = message.content;
  } else {
    const answer = message.answer;
    if (answer && answer.kind === "abstention") {
      body.innerHTML = `<div class="ask-abstention"><p>${escapeHtml(
        answer.missing_info || message.content
      )}</p></div>`;
    } else {
      let html = renderCitations(message.content, messageSources);
      if (answer && answer.verification) {
        const unsupported = (answer.verification.claims || []).filter(
          (c) => c.action === "removed" || c.status === "unsupported"
        ).length;
        if (unsupported) {
          html += `<p class="ask-verification">${unsupported} claim(s) could not be verified against the cited sources and were removed.</p>`;
        }
      }
      body.innerHTML = html;
    }
  }

  div.appendChild(body);
  return div;
}
