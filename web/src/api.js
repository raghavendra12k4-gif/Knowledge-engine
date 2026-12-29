const BASE = "/api";

async function getJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

async function postJSON(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail || res.statusText;
    throw new Error(detail);
  }
  return res.json();
}

export const health = () => getJSON(`${BASE}/health`);

export const searchDocuments = (params = {}) => {
  const qs = new URLSearchParams(params).toString();
  return getJSON(`${BASE}/search${qs ? `?${qs}` : ""}`);
};

export const rebuildEmbeddings = (full = false) =>
  postJSON(`${BASE}/embeddings/rebuild`, { full });

export const listDocuments = (params = {}) => {
  const qs = new URLSearchParams(params).toString();
  return getJSON(`${BASE}/documents${qs ? `?${qs}` : ""}`);
};

export const getDocument = (id) => getJSON(`${BASE}/documents/${id}`);
export const getDocumentChunks = (id, params = {}) => {
  const qs = new URLSearchParams(params).toString();
  return getJSON(`${BASE}/documents/${id}/chunks${qs ? `?${qs}` : ""}`);
};
export const getDocumentPages = (id) => getJSON(`${BASE}/documents/${id}/pages`);
export const getDocumentTables = (id) => getJSON(`${BASE}/documents/${id}/tables`);
export const getTable = (tableId) => getJSON(`${BASE}/tables/${tableId}`);
export const searchTableCells = (q, limit = 20) =>
  getJSON(`${BASE}/tables/search?q=${encodeURIComponent(q)}&limit=${encodeURIComponent(limit)}`);
export const correctChunk = (docId, chunkId, text) =>
  fetch(`${BASE}/documents/${docId}/chunks/${chunkId}/correction`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  }).then(async (res) => {
    if (!res.ok) {
      const detail = (await res.json().catch(() => ({}))).detail || res.statusText;
      throw new Error(detail);
    }
    return res.json();
  });
export const pageImageUrl = (docId, pageNo) =>
  `${BASE}/documents/${docId}/pages/${pageNo}/image`;

export const deleteDocument = (id) =>
  fetch(`${BASE}/documents/${id}`, { method: "DELETE" }).then((res) => {
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
  });

export const listNotes = (params = {}) => {
  const qs = new URLSearchParams(params).toString();
  return getJSON(`${BASE}/notes${qs ? `?${qs}` : ""}`);
};

export const createNote = (payload) => postJSON(`${BASE}/notes`, payload);

export const getNote = (id) => getJSON(`${BASE}/notes/${id}`);

export const updateNote = (id, payload) =>
  fetch(`${BASE}/notes/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then(async (res) => {
    if (!res.ok) {
      const detail = (await res.json().catch(() => ({}))).detail || res.statusText;
      throw new Error(detail);
    }
    return res.json();
  });

export const deleteNote = (id) =>
  fetch(`${BASE}/notes/${id}`, { method: "DELETE" }).then((res) => {
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
  });

export const getNoteBacklinks = (id) => getJSON(`${BASE}/notes/${id}/backlinks`);

export const suggestNotes = (q, limit = 20) =>
  getJSON(
    `${BASE}/notes/suggest?q=${encodeURIComponent(q)}&limit=${encodeURIComponent(
      limit
    )}`
  );

export const getDailyNote = (date) =>
  postJSON(`${BASE}/notes/daily`, date ? { date } : {});

export const reprocessDocument = (id) =>
  postJSON(`${BASE}/documents/${id}/reprocess`, {});

export const uploadDocument = (file) => {
  const form = new FormData();
  form.append("file", file);
  return fetch(`${BASE}/documents/upload`, {
    method: "POST",
    body: form,
  }).then(async (res) => {
    if (!res.ok) {
      const detail = (await res.json().catch(() => ({}))).detail || res.statusText;
      throw new Error(detail);
    }
    return res.json();
  });
};

function dispatchSSEEvent(data, onEvent) {
  const eventLine = data.split("\n").find((l) => l.startsWith("data: "));
  if (!eventLine) return;

  let event;
  try {
    event = JSON.parse(eventLine.slice("data: ".length));
  } catch {
    onEvent({ type: "raw", data: eventLine.slice("data: ".length) });
    return;
  }

  // Invoke the callback outside the parse try/catch so frontend exceptions
  // are not mistaken for malformed JSON.
  onEvent(event);
}

export const subscribeJobEvents = (jobId, onEvent) => {
  const es = new EventSource(`${BASE}/jobs/${jobId}/events`);
  const handler = (e) => dispatchSSEEvent(e.data, onEvent);
  for (const name of ["state", "started", "progress", "completed", "failed"]) {
    es.addEventListener(name, handler);
  }
  es.onmessage = handler;
  es.onerror = () => es.close();
  return es;
};

export const createConversation = (title) =>
  postJSON(`${BASE}/conversations`, { title });

export const listConversations = (params = {}) => {
  const qs = new URLSearchParams(params).toString();
  return getJSON(`${BASE}/conversations${qs ? `?${qs}` : ""}`);
};

export const getConversation = (id) => getJSON(`${BASE}/conversations/${id}`);

export const deleteConversation = (id) =>
  fetch(`${BASE}/conversations/${id}`, { method: "DELETE" }).then(async (res) => {
    if (!res.ok) {
      const detail = (await res.json().catch(() => ({}))).detail || res.statusText;
      throw new Error(detail);
    }
    return res.json();
  });

export const ask = (question, conversationId, onEvent) => {
  return fetch(`${BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      conversation_id: conversationId,
    }),
  }).then(async (res) => {
    if (!res.ok) {
      const detail = (await res.json().catch(() => ({}))).detail || res.statusText;
      throw new Error(detail);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        const eventLine = line.split("\n").find((l) => l.startsWith("data: "));
        if (!eventLine) continue;
        dispatchSSEEvent(eventLine, onEvent);
      }
    }
    if (buffer.trim()) {
      dispatchSSEEvent(buffer, onEvent);
    }
  });
};
export const getDocxParagraphs = (id) =>
  getJSON(`${BASE}/documents/${id}/docx/paragraphs`);

export const updateDocxParagraphs = (id, paragraphs) =>
  fetch(`${BASE}/documents/${id}/docx`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paragraphs }),
  }).then(async (res) => {
    if (!res.ok) {
      const detail = (await res.json().catch(() => ({}))).detail || res.statusText;
      throw new Error(detail);
    }
    return res.json();
  });

export const getDocumentComments = (id) =>
  getJSON(`${BASE}/documents/${id}/comments`);

export const addDocumentComment = (id, payload) =>
  postJSON(`${BASE}/documents/${id}/comments`, payload);

export const clearDocumentComments = (id) =>
  fetch(`${BASE}/documents/${id}/comments`, { method: "DELETE" }).then(
    async (res) => {
      if (!res.ok) {
        const detail =
          (await res.json().catch(() => ({}))).detail || res.statusText;
        throw new Error(detail);
      }
      return res.json();
    }
  );
