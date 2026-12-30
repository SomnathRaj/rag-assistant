// Personal Knowledge Base AI Assistant — client-side logic.
// All dynamic text is rendered exclusively via textContent / createElement to prevent XSS.
"use strict";

function formatBytes(bytes) {
  const num = Number(bytes) || 0;
  if (num < 1024) return `${num} B`;
  if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
  return `${(num / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTimestamp(isoString) {
  if (!isoString) return "";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return String(isoString);
  return date.toLocaleString();
}

function extractErrorMessage(data, fallback) {
  if (data && data.error && typeof data.error.message === "string") {
    return data.error.message;
  }
  if (data && typeof data.message === "string") {
    return data.message;
  }
  return fallback;
}

function setAlert(el, message, variant) {
  if (!el) return;
  el.textContent = message;
  el.className = `alert alert-${variant}`;
}

function clearAlert(el) {
  if (!el) return;
  el.textContent = "";
  el.className = "alert hidden";
}

function createEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined && text !== null) el.textContent = String(text);
  return el;
}

// ---------------------------------------------------------------------------
// Dashboard (index.html)
// ---------------------------------------------------------------------------
function initDashboard() {
  const uploadForm = document.getElementById("upload-form");
  const fileInput = document.getElementById("file-input");
  const uploadBtn = document.getElementById("upload-btn");
  const uploadProgress = document.getElementById("upload-progress");
  const uploadFeedback = document.getElementById("upload-feedback");
  const documentList = document.getElementById("document-list");
  const docCount = document.getElementById("doc-count");
  const docsLoading = document.getElementById("docs-loading");
  const docsError = document.getElementById("docs-error");
  const refreshBtn = document.getElementById("refresh-docs-btn");
  const deleteDialog = document.getElementById("delete-dialog");
  const deleteDialogMsg = document.getElementById("delete-dialog-message");
  const cancelDeleteBtn = document.getElementById("cancel-delete-btn");
  const confirmDeleteBtn = document.getElementById("confirm-delete-btn");

  if (!uploadForm || !documentList) return;

  const maxSizeMb = Number(uploadForm.dataset.maxSizeMb) || 10;
  const maxSizeBytes = maxSizeMb * 1024 * 1024;
  let pendingDeleteDoc = null;
  let pollTimer = null;

  function stopPolling() {
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function schedulePollIfActive(docs) {
    stopPolling();
    const hasActive = docs.some(
      (doc) => doc.status === "Pending" || doc.status === "Processing"
    );
    if (hasActive) {
      pollTimer = window.setTimeout(() => loadDocuments({ silent: true }), 3000);
    }
  }

  function getBadgeClass(status) {
    const normalized = String(status || "").toLowerCase();
    if (normalized === "completed") return "badge badge-completed";
    if (normalized === "processing") return "badge badge-processing";
    if (normalized === "pending") return "badge badge-pending";
    return "badge badge-failed";
  }

  function renderDocuments(docs) {
    documentList.replaceChildren();
    if (docCount) docCount.textContent = String(docs.length);

    if (!docs.length) {
      const empty = createEl("div", "empty-state");
      empty.appendChild(createEl("p", "empty-title", "No documents uploaded yet"));
      empty.appendChild(
        createEl("p", "muted", "Upload a PDF or TXT file above to start building your knowledge base.")
      );
      documentList.appendChild(empty);
      return;
    }

    for (const doc of docs) {
      const item = createEl("div", "doc-item");

      const main = createEl("div", "doc-main");
      const titleRow = createEl("div", "doc-title-row");
      titleRow.appendChild(createEl("span", "doc-filename", doc.filename));
      titleRow.appendChild(createEl("span", getBadgeClass(doc.status), doc.status));
      main.appendChild(titleRow);

      const metaParts = [
        String(doc.file_type || "").toUpperCase(),
        formatBytes(doc.size_bytes),
      ];
      if (doc.status === "Completed") {
        metaParts.push(`${doc.page_count || 0} page(s)`);
        metaParts.push(`${doc.chunk_count || 0} chunk(s)`);
      }
      if (doc.updated_at || doc.created_at) {
        metaParts.push(formatTimestamp(doc.updated_at || doc.created_at));
      }
      main.appendChild(createEl("div", "doc-meta", metaParts.join(" · ")));

      if (doc.status === "Failed" && doc.error_message) {
        main.appendChild(createEl("div", "doc-error", doc.error_message));
      }

      const actions = createEl("div", "doc-actions");
      if (doc.status === "Failed") {
        const retryBtn = createEl("button", "btn btn-secondary btn-sm", "Retry");
        retryBtn.type = "button";
        retryBtn.addEventListener("click", () => handleRetry(doc, retryBtn));
        actions.appendChild(retryBtn);
      }

      const deleteBtn = createEl("button", "btn btn-danger btn-sm", "Delete");
      deleteBtn.type = "button";
      deleteBtn.addEventListener("click", () => openDeleteConfirm(doc));
      actions.appendChild(deleteBtn);

      item.appendChild(main);
      item.appendChild(actions);
      documentList.appendChild(item);
    }
  }

  async function loadDocuments(options = {}) {
    const { silent = false } = options;
    if (!silent) {
      clearAlert(docsError);
      if (docsLoading) docsLoading.classList.remove("hidden");
    }

    try {
      const response = await fetch("/api/documents");
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) {
        throw new Error(extractErrorMessage(data, "Failed to load documents."));
      }
      const docs = Array.isArray(data.documents) ? data.documents : [];
      renderDocuments(docs);
      schedulePollIfActive(docs);
    } catch (err) {
      setAlert(docsError, err.message || "Failed to load documents.", "error");
    } finally {
      if (docsLoading) docsLoading.classList.add("hidden");
    }
  }

  async function handleRetry(doc, button) {
    clearAlert(uploadFeedback);
    clearAlert(docsError);
    button.disabled = true;
    button.textContent = "Retrying…";

    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(doc.id)}/retry`,
        { method: "POST" }
      );
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) {
        throw new Error(extractErrorMessage(data, "Retry failed."));
      }
      setAlert(
        uploadFeedback,
        `Reprocessed "${doc.filename}" successfully (${data.chunk_count || 0} chunk(s)).`,
        "success"
      );
    } catch (err) {
      setAlert(docsError, err.message || "Failed to retry document.", "error");
    } finally {
      await loadDocuments({ silent: true });
    }
  }

  function openDeleteConfirm(doc) {
    pendingDeleteDoc = doc;
    if (deleteDialog && typeof deleteDialog.showModal === "function") {
      deleteDialogMsg.textContent = `Delete "${doc.filename}"? This permanently removes the file, its metadata, and all indexed vectors from ChromaDB.`;
      deleteDialog.showModal();
    } else if (window.confirm(`Delete "${doc.filename}" and all indexed vectors?`)) {
      performDelete(doc);
    }
  }

  async function performDelete(doc) {
    clearAlert(uploadFeedback);
    clearAlert(docsError);
    if (confirmDeleteBtn) confirmDeleteBtn.disabled = true;

    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(doc.id)}`,
        { method: "DELETE" }
      );
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) {
        throw new Error(extractErrorMessage(data, "Failed to delete document."));
      }
      setAlert(uploadFeedback, `Deleted "${doc.filename}".`, "info");
    } catch (err) {
      setAlert(docsError, err.message || "Failed to delete document.", "error");
    } finally {
      if (confirmDeleteBtn) confirmDeleteBtn.disabled = false;
      pendingDeleteDoc = null;
      if (deleteDialog && deleteDialog.open) deleteDialog.close();
      await loadDocuments({ silent: true });
    }
  }

  if (cancelDeleteBtn && deleteDialog) {
    cancelDeleteBtn.addEventListener("click", () => {
      pendingDeleteDoc = null;
      deleteDialog.close();
    });
  }

  if (confirmDeleteBtn) {
    confirmDeleteBtn.addEventListener("click", () => {
      if (pendingDeleteDoc) performDelete(pendingDeleteDoc);
    });
  }

  if (refreshBtn) {
    refreshBtn.addEventListener("click", () => loadDocuments());
  }

  uploadForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearAlert(uploadFeedback);
    clearAlert(docsError);

    const file = fileInput && fileInput.files ? fileInput.files[0] : null;
    if (!file) {
      setAlert(uploadFeedback, "Please choose a PDF or TXT file to upload.", "error");
      return;
    }
    if (file.size === 0) {
      setAlert(uploadFeedback, "The selected file is empty.", "error");
      return;
    }
    if (file.size > maxSizeBytes) {
      setAlert(
        uploadFeedback,
        `File exceeds the maximum allowed size of ${maxSizeMb} MB.`,
        "error"
      );
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    uploadBtn.disabled = true;
    fileInput.disabled = true;
    if (uploadProgress) uploadProgress.classList.remove("hidden");

    try {
      const response = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) {
        throw new Error(extractErrorMessage(data, "Upload failed."));
      }

      if (data.duplicate) {
        setAlert(
          uploadFeedback,
          `"${data.filename}" is already uploaded and indexed (duplicate skipped).`,
          "info"
        );
      } else {
        setAlert(
          uploadFeedback,
          `Uploaded "${data.filename}" (${data.page_count || 0} page(s), ${data.chunk_count || 0} chunk(s)).`,
          "success"
        );
      }
      uploadForm.reset();
    } catch (err) {
      setAlert(uploadFeedback, err.message || "Upload failed.", "error");
    } finally {
      uploadBtn.disabled = false;
      fileInput.disabled = false;
      if (uploadProgress) uploadProgress.classList.add("hidden");
      await loadDocuments({ silent: true });
    }
  });

  loadDocuments();
}

// ---------------------------------------------------------------------------
// Chat (chat.html)
// ---------------------------------------------------------------------------
function initChat() {
  const chatForm = document.getElementById("chat-form");
  const questionInput = document.getElementById("question-input");
  const sendBtn = document.getElementById("send-btn");
  const chatMessages = document.getElementById("chat-messages");
  const emptyState = document.getElementById("chat-empty-state");
  const chatError = document.getElementById("chat-error");

  if (!chatForm || !chatMessages || !questionInput) return;

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function hideEmptyState() {
    if (emptyState) emptyState.classList.add("hidden");
  }

  function appendUserMessage(text) {
    hideEmptyState();
    const box = createEl("div", "message message-user");
    box.appendChild(createEl("div", "message-role", "You"));
    box.appendChild(createEl("p", "message-body", text));
    chatMessages.appendChild(box);
    scrollToBottom();
  }

  function appendLoadingMessage() {
    hideEmptyState();
    const box = createEl("div", "message message-assistant");
    box.appendChild(createEl("div", "message-role", "Assistant"));
    const loading = createEl("div", "message-loading");
    const spinner = createEl("span", "spinner");
    spinner.setAttribute("aria-hidden", "true");
    loading.appendChild(spinner);
    loading.appendChild(
      createEl("span", "", "Searching documents and generating answer…")
    );
    box.appendChild(loading);
    chatMessages.appendChild(box);
    scrollToBottom();
    return box;
  }

  function appendAssistantMessage(data) {
    hideEmptyState();
    const box = createEl("div", "message message-assistant");
    box.appendChild(createEl("div", "message-role", "Assistant"));
    box.appendChild(createEl("p", "message-body", data.answer || ""));

    if (Array.isArray(data.sources) && data.sources.length > 0) {
      const sourcesBlock = createEl("div", "sources-block");
      sourcesBlock.appendChild(createEl("span", "sources-label", "Sources:"));
      const list = createEl("div", "sources-list");
      for (const src of data.sources) {
        const label =
          typeof src.page === "number"
            ? `${src.filename} · p. ${src.page}`
            : String(src.filename || "");
        if (label) {
          list.appendChild(createEl("span", "source-chip", label));
        }
      }
      sourcesBlock.appendChild(list);
      box.appendChild(sourcesBlock);
    }

    if (Array.isArray(data.retrieved_chunks) && data.retrieved_chunks.length > 0) {
      const details = createEl("details", "chunks-details");
      const summary = createEl(
        "summary",
        "",
        `View retrieved chunks (${data.retrieved_chunks.length})`
      );
      details.appendChild(summary);

      const hasDistance = data.retrieved_chunks.some(
        (chunk) => typeof chunk.distance === "number"
      );
      if (hasDistance) {
        details.appendChild(
          createEl(
            "p",
            "chunks-caveat",
            "Note: Cosine distance (lower is more similar) is a retrieval signal only — it is not a probability or a measure of factual correctness."
          )
        );
      }

      for (const chunk of data.retrieved_chunks) {
        const card = createEl("div", "chunk-card");
        const meta = chunk.metadata || {};
        const metaParts = [];
        if (meta.source) metaParts.push(String(meta.source));
        if (typeof meta.page === "number") metaParts.push(`p. ${meta.page}`);
        if (typeof meta.chunk_index === "number") {
          metaParts.push(`chunk #${meta.chunk_index}`);
        }
        if (typeof chunk.distance === "number") {
          metaParts.push(`distance: ${chunk.distance}`);
        }
        card.appendChild(createEl("div", "chunk-meta", metaParts.join(" · ")));
        card.appendChild(createEl("pre", "chunk-text", chunk.text || ""));
        details.appendChild(card);
      }
      box.appendChild(details);
    }

    chatMessages.appendChild(box);
    scrollToBottom();
  }

  function appendErrorMessage(text) {
    hideEmptyState();
    const box = createEl("div", "message message-error");
    box.appendChild(createEl("div", "message-role", "Error"));
    box.appendChild(createEl("p", "message-body", text));
    chatMessages.appendChild(box);
    scrollToBottom();
  }

  async function submitQuestion() {
    clearAlert(chatError);
    const question = questionInput.value.trim();
    if (!question) {
      setAlert(chatError, "Please enter a question before sending.", "error");
      questionInput.focus();
      return;
    }

    appendUserMessage(question);
    questionInput.value = "";
    questionInput.disabled = true;
    sendBtn.disabled = true;
    const loadingEl = appendLoadingMessage();

    try {
      const response = await fetch("/api/chat/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const data = await response.json().catch(() => ({}));
      loadingEl.remove();

      if (!response.ok || !data.success) {
        throw new Error(extractErrorMessage(data, "Could not generate an answer."));
      }
      appendAssistantMessage(data);
    } catch (err) {
      loadingEl.remove();
      appendErrorMessage(err.message || "Something went wrong. Please try again.");
    } finally {
      questionInput.disabled = false;
      sendBtn.disabled = false;
      questionInput.focus();
    }
  }

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion();
  });

  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitQuestion();
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initDashboard();
  initChat();
});
