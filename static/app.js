const healthPill = document.getElementById("health-pill");
const healthText = document.getElementById("health-text");

const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const chatSubmit = document.getElementById("chat-submit");
const chatError = document.getElementById("chat-error");

const predictForm = document.getElementById("predict-form");
const predictSubmit = document.getElementById("predict-submit");
const predictLoading = document.getElementById("predict-loading");
const predictError = document.getElementById("predict-error");
const predictResult = document.getElementById("predict-result");

const historyList = document.getElementById("history-list");
const historyError = document.getElementById("history-error");
const refreshHistoryBtn = document.getElementById("refresh-history");
const clearHistoryBtn = document.getElementById("clear-history");

let activeHistoryKind = "all";

function showError(el, message) {
  el.textContent = message;
  el.classList.remove("hidden");
}

function hideError(el) {
  el.textContent = "";
  el.classList.add("hidden");
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = String(str ?? "");
  return div.innerHTML;
}

async function fetchHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    healthPill.classList.remove("loading", "error");
    healthPill.classList.add("ok");
    healthText.textContent = `API OK · ${data.knowledge_docs} docs · ${data.llm_mode}`;
  } catch (err) {
    healthPill.classList.remove("loading", "ok");
    healthPill.classList.add("error");
    healthText.textContent = "API Offline";
  }
}

function appendUserBubble(text) {
  const row = document.createElement("div");
  row.className = "message-row user";
  row.innerHTML = `<div class="bubble"><div class="bubble-text">${escapeHtml(text)}</div></div>`;
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendLoadingBubble() {
  const row = document.createElement("div");
  row.className = "message-row assistant";
  row.innerHTML = `
    <div class="bubble">
      <div class="typing-dots" aria-label="Generating response">
        <span></span><span></span><span></span>
      </div>
    </div>
  `;
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return row;
}

function appendAssistantBubble(data) {
  const row = document.createElement("div");
  row.className = "message-row assistant";

  const formattedAnswer = escapeHtml(data.answer)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\n/g, "<br>");

  let sourcesHtml = "";
  if (Array.isArray(data.sources) && data.sources.length > 0) {
    const itemsHtml = data.sources
      .map(
        (src) => `
          <div class="source-item">
            <div class="source-item-header">
              <span>${escapeHtml(src.title)} (${escapeHtml(src.category)})</span>
              <span>score: ${Number(src.score).toFixed(2)}</span>
            </div>
            <div class="source-snippet">${escapeHtml(src.snippet)}</div>
          </div>
        `
      )
      .join("");
    sourcesHtml = `
      <div class="sources-box">
        <div class="sources-label">Retrieved Sources</div>
        ${itemsHtml}
      </div>
    `;
  }

  row.innerHTML = `
    <div class="bubble">
      <div class="bubble-text">${formattedAnswer}</div>
      ${sourcesHtml}
    </div>
    <div class="bubble-meta">mode: ${escapeHtml(data.mode)}</div>
  `;
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function sendChatMessage(message) {
  hideError(chatError);
  const trimmed = message.trim();
  if (!trimmed) {
    showError(chatError, "Please enter a question before sending.");
    return;
  }

  appendUserBubble(trimmed);
  chatInput.value = "";
  chatSubmit.disabled = true;
  chatInput.disabled = true;

  const loadingRow = appendLoadingBubble();

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: trimmed, top_k: 3 }),
    });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.detail || `Request failed (${res.status})`);
    }
    loadingRow.remove();
    appendAssistantBubble(payload);
    loadHistory();
  } catch (err) {
    loadingRow.remove();
    showError(chatError, `Chat error: ${err.message}`);
  } finally {
    chatSubmit.disabled = false;
    chatInput.disabled = false;
    chatInput.focus();
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendChatMessage(chatInput.value);
});

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const prompt = btn.getAttribute("data-prompt") || "";
    chatInput.value = prompt;
    sendChatMessage(prompt);
  });
});

predictForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  hideError(predictError);

  const body = {
    study_hours: Number(document.getElementById("study_hours").value),
    attendance_pct: Number(document.getElementById("attendance_pct").value),
    previous_score: Number(document.getElementById("previous_score").value),
    assignments_completed: Number(document.getElementById("assignments_completed").value),
    sleep_hours: Number(document.getElementById("sleep_hours").value),
  };

  if (Object.values(body).some((v) => Number.isNaN(v))) {
    showError(predictError, "All predictor fields must be valid numbers.");
    return;
  }

  predictSubmit.disabled = true;
  predictLoading.classList.remove("hidden");

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg).join("; ")
        : data.detail || `Request failed (${res.status})`;
      throw new Error(detail);
    }

    document.getElementById("res-score").textContent = `${data.predicted_score} / 100`;
    document.getElementById("res-grade").textContent = data.grade;
    const statusEl = document.getElementById("res-status");
    statusEl.textContent = data.status;
    statusEl.className = `status-badge ${data.status === "Pass" ? "pass" : "support"}`;
    document.getElementById("res-rec").textContent = data.recommendation;

    predictResult.classList.remove("hidden");
    loadHistory();
  } catch (err) {
    showError(predictError, `Prediction error: ${err.message}`);
  } finally {
    predictSubmit.disabled = false;
    predictLoading.classList.add("hidden");
  }
});

async function loadHistory() {
  hideError(historyError);
  try {
    const res = await fetch(`/history?kind=${encodeURIComponent(activeHistoryKind)}&limit=25`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (!data.items || data.items.length === 0) {
      historyList.innerHTML = `<p class="muted">No saved interactions yet. Ask a question or run a prediction!</p>`;
      return;
    }

    historyList.innerHTML = data.items
      .map((item) => {
        const timeStr = new Date(item.created_at).toLocaleString();
        if (item.kind === "chat") {
          const srcCount = Array.isArray(item.sources) ? item.sources.length : 0;
          return `
            <div class="history-entry">
              <div class="history-entry-top">
                <span class="kind-tag chat">chat</span>
                <span>${escapeHtml(timeStr)}</span>
              </div>
              <div><strong>Q:</strong> ${escapeHtml(item.message)}</div>
              <div class="muted">${srcCount} source(s) · ${escapeHtml(item.mode || "local-rag")}</div>
            </div>
          `;
        }
        return `
          <div class="history-entry">
            <div class="history-entry-top">
              <span class="kind-tag predict">predict</span>
              <span>${escapeHtml(timeStr)}</span>
            </div>
            <div><strong>Score:</strong> ${escapeHtml(item.predicted_score)} (${escapeHtml(item.grade)} · ${escapeHtml(item.status)})</div>
            <div class="muted">Study: ${escapeHtml(item.inputs?.study_hours)}h · Att: ${escapeHtml(item.inputs?.attendance_pct)}%</div>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    showError(historyError, `Failed to load history: ${err.message}`);
  }
}

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    activeHistoryKind = tab.getAttribute("data-kind") || "all";
    loadHistory();
  });
});

refreshHistoryBtn.addEventListener("click", loadHistory);

clearHistoryBtn.addEventListener("click", async () => {
  hideError(historyError);
  try {
    const res = await fetch("/history", { method: "DELETE" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    loadHistory();
  } catch (err) {
    showError(historyError, `Failed to clear history: ${err.message}`);
  }
});

// Initialize on page load
fetchHealth();
loadHistory();
