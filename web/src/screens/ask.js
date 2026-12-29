import {
  ask,
  createConversation,
  listConversations,
  getConversation,
} from "../api.js";
import { escapeHtml, renderCitations } from "../components/ask/citation.js";
import { verificationNoteHTML } from "../components/ask/verification-note.js";
import { createSourceDrawer } from "../components/ask/source-drawer.js";
import { createConversationList } from "../components/ask/conversation-list.js";
import { createChatInput } from "../components/ask/chat-input.js";
import {
  createUserMessage,
  createAssistantShell,
  renderMessage,
} from "../components/ask/message.js";

export function mountAsk(container) {
  container.innerHTML = `
    <div class="ask-page">
      <header class="ask-header">
        <div>
          <h2>Ask your notes</h2>
          <p class="ask-subtitle">Answers are grounded in your documents. Each claim cites its source.</p>
        </div>
        <div class="ask-controls">
          <button class="btn" id="ask-new-conv" type="button">New conversation</button>
        </div>
      </header>

      <div class="ask-body">
        <nav class="ask-sidebar">
          <div class="ask-sidebar-title">Conversations</div>
          <ul id="ask-conv-list" class="ask-conv-list"></ul>
        </nav>

        <main class="ask-main">
          <div id="ask-empty" class="ask-empty">
            <p>Select a conversation or start a new one.</p>
          </div>
          <div id="ask-chat" class="ask-chat" style="display:none"></div>
          <div id="ask-loading" class="ask-loading" style="display:none">
            <span class="ask-loading-dots"></span> Assistant is streaming…
          </div>
          <div id="ask-error" class="ask-error" role="alert" style="display:none"></div>
          <form id="ask-form" class="ask-form" style="display:none">
            <input id="ask-q" class="ask-q" type="text" placeholder="Ask a question about your notes…" autocomplete="off" />
            <button class="btn btn-primary" id="ask-submit" type="button">Ask</button>
          </form>
          <div id="ask-research" class="ask-callout callout-info" style="display:none">
            <strong>Not enough evidence in your documents.</strong>
            <span id="ask-missing-info"></span>
            <button class="btn" id="ask-research-btn" type="button" disabled>
              Research this on the web
            </button>
            <span class="ask-hint">Web research is a placeholder until Part B.</span>
          </div>
        </main>
      </div>
    </div>
  `;

  const convListEl = container.querySelector("#ask-conv-list");
  const emptyEl = container.querySelector("#ask-empty");
  const chatEl = container.querySelector("#ask-chat");
  const loadingEl = container.querySelector("#ask-loading");
  const errorEl = container.querySelector("#ask-error");
  const formEl = container.querySelector("#ask-form");
  const researchEl = container.querySelector("#ask-research");
  const missingInfoEl = container.querySelector("#ask-missing-info");
  const researchBtn = container.querySelector("#ask-research-btn");
  const newConvBtn = container.querySelector("#ask-new-conv");

  const drawer = createSourceDrawer(container, {
    onOpenDocument: openDocumentViewer,
  });
  const convList = createConversationList(convListEl, { onSelect: selectConversation });
  const chatInput = createChatInput(formEl, { onSubmit: handleSubmit });

  let conversations = [];
  let currentConversationId = null;
  let sources = {};
  let streaming = false;
  let currentAssistantEl = null;
  let currentAssistantBody = null;

  function showError(message) {
    errorEl.textContent = message;
    errorEl.style.display = "block";
  }

  function hideError() {
    errorEl.style.display = "none";
  }

  function showChat() {
    emptyEl.style.display = "none";
    chatEl.style.display = "flex";
    formEl.style.display = "flex";
  }

  function loadConversations() {
    return listConversations().then((data) => {
      conversations = data.conversations || [];
      convList.render(conversations, currentConversationId);
      if (conversations.length && !currentConversationId) {
        selectConversation(conversations[0].id);
      }
    });
  }

  function selectConversation(id) {
    currentConversationId = id;
    convList.render(conversations, id);
    showChat();
    chatEl.innerHTML = "";
    sources = {};
    currentAssistantEl = null;
    currentAssistantBody = null;
    researchEl.style.display = "none";
    hideError();
    return getConversation(id).then((data) => {
      for (const message of data.messages || []) {
        chatEl.appendChild(renderMessage(message, sources));
      }
      chatEl.scrollTop = chatEl.scrollHeight;
    });
  }

  function openDocumentViewer({
    document_id,
    page,
    bbox,
    chunk_id,
    table_id,
    row_index,
    column_index,
  }) {
    const params = new URLSearchParams();
    if (page != null) params.set("page", String(page));
    if (bbox) params.set("bbox", String(bbox));
    if (chunk_id != null) params.set("chunk", String(chunk_id));
    if (table_id != null) params.set("table_id", String(table_id));
    if (row_index != null) params.set("row_index", String(row_index));
    if (column_index != null) params.set("column_index", String(column_index));
    location.hash = `#/document/${document_id}?${params.toString()}`;
  }

  function startAssistantMessage() {
    const { el, body } = createAssistantShell();
    chatEl.appendChild(el);
    chatEl.scrollTop = chatEl.scrollHeight;
    currentAssistantEl = el;
    currentAssistantBody = body;
    return body;
  }

  newConvBtn.addEventListener("click", async () => {
    if (streaming) return;
    const title = prompt("Conversation title", "New conversation");
    if (title === null) return;
    try {
      const data = await createConversation(title || undefined);
      conversations = [data, ...conversations.filter((c) => c.id !== data.id)];
      convList.render(conversations, null);
      selectConversation(data.id);
      chatInput.focus();
    } catch (err) {
      showError(`Could not create conversation: ${err.message}`);
    }
  });

  // Citation chips open the source drawer; the drawer offers "Open in document
  // viewer" to jump to the exact source region.
  chatEl.addEventListener("click", (ev) => {
    if (streaming) return;
    const cite = ev.target.closest(".cite");
    if (!cite) return;
    const source = sources[cite.dataset.source];
    if (source) drawer.open(source);
  });

  function handleSubmit(question) {
    if (!question || streaming) return;
    hideError();
    researchEl.style.display = "none";
    streaming = true;
    chatInput.disable();

    const userEl = createUserMessage(question);
    chatEl.appendChild(userEl);
    chatEl.scrollTop = chatEl.scrollHeight;

    const assistantBody = startAssistantMessage();
    loadingEl.style.display = "flex";
    let assistantContent = "";

    ask(question, currentConversationId, (event) => {
      switch (event.type) {
        case "started":
          break;
        case "sources":
          sources = {};
          for (const s of event.sources || []) {
            sources[s.source_id] = s;
          }
          break;
        case "token":
          assistantContent += event.delta || "";
          assistantBody.innerHTML = renderCitations(assistantContent, sources);
          chatEl.scrollTop = chatEl.scrollHeight;
          break;
        case "abstained": {
          loadingEl.style.display = "none";
          streaming = false;
          chatInput.enable();
          chatInput.focus();
          assistantBody.innerHTML = `<div class="ask-abstention"><p>${escapeHtml(
            event.missing_info || ""
          )}</p></div>`;
          missingInfoEl.textContent = event.missing_info || "";
          researchEl.style.display = "block";
          researchBtn.disabled = true;
          researchBtn.title = "Web research is part of Part B and is not implemented yet.";
          currentAssistantEl = null;
          currentAssistantBody = null;
          break;
        }
        case "completed": {
          loadingEl.style.display = "none";
          streaming = false;
          chatInput.enable();
          chatInput.focus();
          if (event.answer) {
            const finalAnswer = event.answer.answer || {};
            assistantBody.innerHTML = renderCitations(
              finalAnswer.answer_markdown || assistantContent,
              sources
            );
            if (event.answer.verification) {
              assistantBody.innerHTML += verificationNoteHTML(event.answer.verification);
            }
          }
          currentAssistantEl = null;
          currentAssistantBody = null;
          break;
        }
        case "error": {
          loadingEl.style.display = "none";
          streaming = false;
          chatInput.enable();
          chatInput.focus();
          const errMsg = event.message || event.missing_info || "Request failed.";
          assistantBody.innerHTML = `<div class="ask-error-msg"><p>${escapeHtml(
            errMsg
          )}</p></div>`;
          showError(errMsg);
          currentAssistantEl = null;
          currentAssistantBody = null;
          break;
        }
      }
    }).catch((err) => {
      loadingEl.style.display = "none";
      streaming = false;
      chatInput.enable();
      chatInput.focus();
      showError(err.message || "Request failed.");
    });

    chatInput.clear();
  }

  loadConversations().catch((err) => {
    console.error("Failed to load conversations", err);
    showError(`Could not load conversations: ${err.message}`);
  });

  return {
    unmount: () => {
      drawer.unmount();
      convList.unmount();
      container.innerHTML = "";
    },
  };
}
