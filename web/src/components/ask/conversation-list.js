export function createConversationList(listEl, { onSelect }) {
  let conversations = [];
  let currentId = null;

  function render(convs, currentId_) {
    conversations = convs;
    currentId = currentId_;
    listEl.innerHTML = "";
    for (const conv of conversations) {
      const li = document.createElement("li");
      li.className = "ask-conv-item" + (currentId === conv.id ? " active" : "");
      li.textContent = conv.title;
      li.title = conv.updated_at || "";
      li.addEventListener("click", () => onSelect(conv.id));
      listEl.appendChild(li);
    }
  }

  return {
    render,
    unmount: () => {
      listEl.innerHTML = "";
    },
  };
}
