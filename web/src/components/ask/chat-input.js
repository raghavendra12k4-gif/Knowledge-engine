export function createChatInput(formEl, { onSubmit }) {
  const qInput = formEl.querySelector("#ask-q");
  const submitBtn = formEl.querySelector("#ask-submit");

  function submit() {
    const value = qInput.value.trim();
    if (value) onSubmit(value);
  }

  formEl.addEventListener("submit", (ev) => {
    ev.preventDefault();
    submit();
  });
  submitBtn.addEventListener("click", submit);

  return {
    el: formEl,
    disable() {
      qInput.disabled = true;
      submitBtn.disabled = true;
    },
    enable() {
      qInput.disabled = false;
      submitBtn.disabled = false;
    },
    focus() {
      qInput.focus();
    },
    clear() {
      qInput.value = "";
    },
  };
}
