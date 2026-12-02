const state = {
  sessionId: "default",
  models: [],
  eventSource: null,
};

const SAMPLE_PAYLOAD = {
  model: "o3-mini",
  messages: [
    {
      role: "system",
      content: "You are an autonomous coding agent. Verify tests before finishing.",
    },
    {
      role: "user",
      content: "Inspect repository files and summarize token cost drivers.",
    },
    {
      role: "tool",
      tool_call_id: "call_1",
      content: JSON.stringify(
        {
          files: ["src/api.py", "src/storage.py", "tests/test_api.py"],
          status: "ok",
          metrics: { lines: 420, warnings: 0 },
        },
        null,
        2
      ),
    },
  ],
  tools: [
    {
      type: "function",
      function: {
        name: "read_file",
        description: "Read file contents from workspace",
        parameters: {
          type: "object",
          properties: { path: { type: "string" } },
          required: ["path"],
        },
      },
    },
  ],
};

function byId(id) {
  return document.getElementById(id);
}

function showToast(message) {
  const toast = byId("toast");
  toast.textContent = message;
  toast.classList.remove("hidden");
  window.setTimeout(() => toast.classList.add("hidden"), 2600);
}

function clearElement(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const errText = await response.text();
    throw new Error(errText || `HTTP ${response.status}`);
  }
  return response.json();
}

function applyAlertClass(el, level) {
  el.classList.remove("alert-ok", "alert-warning", "alert-critical");
  if (level === "critical") {
    el.classList.add("alert-critical");
  } else if (level === "warning") {
    el.classList.add("alert-warning");
  } else {
    el.classList.add("alert-ok");
  }
}

function renderSummary(summary) {
  byId("kpi-spend").textContent = `$${summary.total_cost_usd.toFixed(4)}`;
  byId("kpi-budget-sub").textContent =
    `Limit: $${summary.settings.budget_limit_usd.toFixed(2)} | Left: $${summary.remaining_budget_usd.toFixed(4)}`;
  const reqText =
    summary.estimated_remaining_requests !== null
      ? `~${summary.estimated_remaining_requests} requests left`
      : "~N/A requests left";
  byId("kpi-remaining-reqs").textContent = reqText;

  const pct = Math.min(100, Math.max(0, summary.latest_context_utilization_pct));
  byId("kpi-context-pct").textContent = `${summary.latest_context_utilization_pct.toFixed(1)}%`;
  const bar = byId("kpi-context-bar");
  bar.style.width = `${pct}%`;
  if (summary.latest_context_alert_level === "critical") {
    bar.style.background = "var(--crit)";
  } else if (summary.latest_context_alert_level === "warning") {
    bar.style.background = "var(--warn)";
  } else {
    bar.style.background = "var(--ok)";
  }
  const alertEl = byId("kpi-context-alert");
  alertEl.textContent = `Alert: ${summary.latest_context_alert_level.toUpperCase()}`;
  applyAlertClass(alertEl, summary.latest_context_alert_level);

  byId("kpi-saved-tokens").textContent = `${summary.total_saved_tokens.toLocaleString()} tok`;
  byId("kpi-saved-usd").textContent = `$${summary.total_saved_usd.toFixed(6)} saved`;
  byId("kpi-token-split").textContent =
    `In: ${summary.total_input_tokens} | Think: ${summary.total_reasoning_tokens} | Out: ${summary.total_output_tokens}`;

  byId("kpi-water-ratio").textContent = `${summary.avg_thinking_to_output_ratio.toFixed(2)}x`;
  byId("kpi-cb-triggers").textContent = `CB Triggers: ${summary.circuit_breaker_triggers}`;
  byId("kpi-cb-policy").textContent = `Policy: ${summary.settings.circuit_breaker_action}`;

  byId("set-budget").value = summary.settings.budget_limit_usd;
  byId("set-compression").value = summary.settings.compression_mode;
  byId("set-cb-action").value = summary.settings.circuit_breaker_action;
  byId("set-max-reasoning").value = summary.settings.max_reasoning_tokens;
  byId("set-max-tools").value = summary.settings.max_identical_tool_calls;
  byId("set-max-water").value = summary.settings.max_thinking_to_output_ratio;
  byId("set-privacy").checked = summary.settings.privacy_mode;
  byId("privacy-indicator").textContent = summary.settings.privacy_mode
    ? "Privacy: ON (Hashes Only)"
    : "Privacy: OFF";
}

function makeCell(text, extraClass = "") {
  const td = document.createElement("td");
  td.textContent = text;
  if (extraClass) {
    td.className = extraClass;
  }
  return td;
}

function renderSteps(steps) {
  const tbody = byId("steps-body");
  clearElement(tbody);
  byId("steps-count-badge").textContent = `${steps.length} steps`;

  if (steps.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 10;
    td.className = "muted-text";
    td.textContent = "No requests recorded yet. Send traffic through localhost:8787 or run a Dry-Run.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const step of [...steps].reverse()) {
    const tr = document.createElement("tr");
    const timeStr = new Date(step.created_at).toLocaleTimeString();
    const cbText = step.circuit_breaker_triggered
      ? `${step.circuit_breaker_action.toUpperCase()}: ${step.circuit_breaker_reasons.join("; ")}`
      : "OK";
    const cbClass = step.circuit_breaker_triggered ? "alert-critical" : "alert-ok";

    tr.appendChild(makeCell(timeStr));
    tr.appendChild(makeCell(`${step.provider}/${step.model_id}`));
    tr.appendChild(makeCell(`${step.input_tokens} (${step.original_input_tokens})`));
    tr.appendChild(makeCell(String(step.reasoning_tokens)));
    tr.appendChild(makeCell(String(step.output_tokens)));
    tr.appendChild(makeCell(`${step.saved_tokens} ($${step.saved_usd.toFixed(5)})`));
    tr.appendChild(makeCell(`$${step.cost_usd.toFixed(6)}`));
    tr.appendChild(makeCell(`${step.thinking_to_output_ratio.toFixed(2)}x`));
    tr.appendChild(makeCell(`${step.context_utilization_pct.toFixed(1)}% (${step.context_alert_level})`));
    tr.appendChild(makeCell(cbText, cbClass));
    tbody.appendChild(tr);
  }
}

function renderDryRun(result) {
  byId("dry-results").classList.remove("hidden");
  byId("dry-summary-line").textContent =
    `Total: ${result.compressed_breakdown.total_tokens} tok | Saved: ${result.saved_tokens} tok ($${result.saved_usd.toFixed(6)})`;

  const breakdownList = byId("breakdown-list");
  clearElement(breakdownList);
  const b = result.compressed_breakdown;
  const rows = [
    ["System Prompt", b.system_prompt, b.system_prompt_pct],
    ["Conversation History", b.conversation_history, b.conversation_history_pct],
    ["Tool Schemas / MCP", b.tool_schemas, b.tool_schemas_pct],
    ["Attached Files", b.attached_files, b.attached_files_pct],
    ["Other", b.other, b.other_pct],
  ];

  for (const [label, toks, pct] of rows) {
    const row = document.createElement("div");
    row.className = "breakdown-row";

    const head = document.createElement("div");
    head.className = "breakdown-head mono";
    const left = document.createElement("span");
    left.textContent = label;
    const right = document.createElement("span");
    right.textContent = `${toks.toLocaleString()} (${pct.toFixed(1)}%)`;
    head.appendChild(left);
    head.appendChild(right);

    const track = document.createElement("div");
    track.className = "breakdown-bar-bg";
    const fill = document.createElement("div");
    fill.className = "breakdown-bar-fill";
    fill.style.width = `${Math.min(100, pct)}%`;
    track.appendChild(fill);

    row.appendChild(head);
    row.appendChild(track);
    breakdownList.appendChild(row);
  }

  const forecastBox = byId("forecast-box");
  clearElement(forecastBox);
  const f = result.forecast;
  const forecastLines = [
    `Basis: ${f.is_cold_start ? "Cold-start heuristic" : `Session history (${f.sample_size} steps)`}`,
    `Reasoning Corridor: ${f.min_reasoning_tokens} .. ${f.expected_reasoning_tokens} .. ${f.high_reasoning_tokens} tok`,
    `Output Corridor: ${f.min_output_tokens} .. ${f.expected_output_tokens} .. ${f.high_output_tokens} tok`,
    `Cost Corridor: $${f.min_total_cost_usd.toFixed(6)} .. $${f.expected_total_cost_usd.toFixed(6)} .. $${f.high_total_cost_usd.toFixed(6)}`,
    `Target Context: ${result.context_utilization_pct.toFixed(2)}% (${result.context_alert_level.toUpperCase()})`,
  ];
  if (result.budget_warning) {
    forecastLines.push(`Budget Warning: ${result.budget_warning}`);
  }
  for (const text of forecastLines) {
    const line = document.createElement("div");
    line.textContent = text;
    forecastBox.appendChild(line);
  }

  const whatIfBody = byId("what-if-body");
  clearElement(whatIfBody);
  for (const item of result.what_if) {
    const tr = document.createElement("tr");
    tr.appendChild(makeCell(item.model_id));
    tr.appendChild(makeCell(item.context_window.toLocaleString()));
    tr.appendChild(makeCell(item.projected_total_tokens.toLocaleString()));
    tr.appendChild(makeCell(`${item.context_utilization_pct.toFixed(1)}%`));
    tr.appendChild(
      makeCell(item.fits_context ? "FITS" : "OVERFLOW", item.fits_context ? "alert-ok" : "alert-critical")
    );
    tr.appendChild(makeCell(`$${item.estimated_cost_usd.toFixed(6)}`));
    whatIfBody.appendChild(tr);
  }
}

async function loadPricing() {
  const models = await fetchJson("/api/pricing");
  state.models = models;
  const select = byId("dry-model");
  clearElement(select);
  for (const m of models) {
    const opt = document.createElement("option");
    opt.value = m.model_id;
    opt.textContent = `${m.model_id} (${m.provider})`;
    select.appendChild(opt);
  }
}

async function loadSessions() {
  const data = await fetchJson("/api/sessions");
  const select = byId("session-select");
  clearElement(select);
  for (const id of data.sessions) {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = id;
    if (id === state.sessionId) {
      opt.selected = true;
    }
    select.appendChild(opt);
  }
}

async function refreshDashboard() {
  const [summary, steps] = await Promise.all([
    fetchJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/summary`),
    fetchJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/steps`),
  ]);
  renderSummary(summary);
  renderSteps(steps);
}

function connectEvents() {
  if (state.eventSource) {
    state.eventSource.close();
  }
  const pill = byId("live-status");
  const source = new EventSource("/api/events");
  state.eventSource = source;

  source.addEventListener("connected", () => {
    pill.textContent = "Live Telemetry";
    pill.className = "status-pill status-live";
  });

  const onUpdate = () => {
    refreshDashboard().catch(() => {});
  };
  source.addEventListener("step_recorded", onUpdate);
  source.addEventListener("settings_updated", onUpdate);
  source.addEventListener("session_cleared", onUpdate);

  source.onerror = () => {
    pill.textContent = "Reconnecting...";
    pill.className = "status-pill status-error";
  };
}

function bindEvents() {
  byId("session-select").addEventListener("change", async (ev) => {
    state.sessionId = ev.target.value;
    await refreshDashboard();
  });

  byId("switch-session-btn").addEventListener("click", async () => {
    const raw = byId("new-session-input").value.trim();
    if (!raw) {
      return;
    }
    state.sessionId = raw;
    await refreshDashboard();
    await loadSessions();
    byId("new-session-input").value = "";
    showToast(`Switched to session "${state.sessionId}"`);
  });

  byId("load-sample-btn").addEventListener("click", () => {
    byId("dry-payload").value = JSON.stringify(SAMPLE_PAYLOAD, null, 2);
  });

  byId("dry-run-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const payload = JSON.parse(byId("dry-payload").value);
      const compVal = byId("dry-compression").value;
      const body = {
        session_id: state.sessionId,
        provider: byId("dry-provider").value,
        model_id: byId("dry-model").value,
        payload,
        compression_mode: compVal || null,
      };
      const result = await fetchJson("/api/dry-run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      renderDryRun(result);
      showToast("Dry-Run simulation completed");
    } catch (err) {
      showToast(`Dry-Run error: ${err.message}`);
    }
  });

  byId("settings-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const patch = {
        budget_limit_usd: Number(byId("set-budget").value),
        compression_mode: byId("set-compression").value,
        circuit_breaker_action: byId("set-cb-action").value,
        max_reasoning_tokens: Number(byId("set-max-reasoning").value),
        max_identical_tool_calls: Number(byId("set-max-tools").value),
        max_thinking_to_output_ratio: Number(byId("set-max-water").value),
        privacy_mode: byId("set-privacy").checked,
      };
      await fetchJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/settings`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      await refreshDashboard();
      showToast("Session policy updated");
    } catch (err) {
      showToast(`Settings error: ${err.message}`);
    }
  });

  byId("export-json-btn").addEventListener("click", () => {
    window.location.href = `/api/sessions/${encodeURIComponent(state.sessionId)}/export?format=json`;
    showToast("Downloading JSON receipt");
  });

  byId("export-md-btn").addEventListener("click", () => {
    window.location.href = `/api/sessions/${encodeURIComponent(state.sessionId)}/export?format=markdown`;
    showToast("Downloading Markdown receipt");
  });

  byId("clear-session-btn").addEventListener("click", async () => {
    await fetchJson(`/api/sessions/${encodeURIComponent(state.sessionId)}`, {
      method: "DELETE",
    });
    await refreshDashboard();
    showToast("Session steps cleared");
  });
}

async function init() {
  byId("dry-payload").value = JSON.stringify(SAMPLE_PAYLOAD, null, 2);
  bindEvents();
  await Promise.all([loadPricing(), loadSessions()]);
  await refreshDashboard();
  connectEvents();
}

init().catch((err) => showToast(`Init error: ${err.message}`));
