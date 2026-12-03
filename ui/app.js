/* HumanizePro frontend logic.
   All heavy lifting happens in Python via window.pywebview.api. */

const $ = (id) => document.getElementById(id);

const el = {
  inputText: $("inputText"),
  outputText: $("outputText"),
  outputMeta: $("outputMeta"),
  humanizeBtn: $("humanizeBtn"),
  copyBtn: $("copyBtn"),
  saveBtn: $("saveBtn"),
  toInputBtn: $("toInputBtn"),
  uploadBtn: $("uploadBtn"),
  clearBtn: $("clearBtn"),
  inputStats: $("inputStats"),
  historyBtn: $("historyBtn"),
  historyPanel: $("historyPanel"),
  historyList: $("historyList"),
  settingsModal: $("settingsModal"),
  providerSelect: $("providerSelect"),
  modelInput: $("modelInput"),
  apiKeyInput: $("apiKeyInput"),
  apiKeyField: $("apiKeyField"),
  baseUrlField: $("baseUrlField"),
  baseUrlInput: $("baseUrlInput"),
  keyState: $("keyState"),
  modelList: $("modelList"),
  loadModelsBtn: $("loadModelsBtn"),
  connStatus: $("connStatus"),
  tempSlider: $("tempSlider"),
  tempValue: $("tempValue"),
  lengthSelect: $("lengthSelect"),
  extraInput: $("extraInput"),
  defaultModeSelect: $("defaultModeSelect"),
  autoCopyCheck: $("autoCopyCheck"),
  fontSizeInput: $("fontSizeInput"),
  historyLimitInput: $("historyLimitInput"),
  progressBar: $("progressBar"),
  progressFill: $("progressFill"),
  progressLabel: $("progressLabel"),
  diffView: $("diffView"),
  viewTextBtn: $("viewTextBtn"),
  viewDiffBtn: $("viewDiffBtn"),
  toast: $("toast"),
};

/* ------------------------------------------------- diff + stats */

function diffWords(oldText, newText) {
  // simple LCS-based word diff, fine for document-sized inputs
  const a = oldText.split(/(\s+)/);
  const b = newText.split(/(\s+)/);
  const n = a.length, m = b.length;
  // The LCS table costs n*m*4 bytes. The old cap allowed ~6 GB of
  // Int32Arrays, which froze the window on a long document, so keep it to a
  // size the WebView can actually allocate.
  const MAX_DIFF_CELLS = 25_000_000;
  if (n * m > MAX_DIFF_CELLS) return null;
  const dp = [];
  for (let i = 0; i <= n; i++) { dp[i] = new Int32Array(m + 1); }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1
                              : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const out = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { out.push(esc(a[i])); i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) {
      if (a[i].trim()) out.push(`<del>${esc(a[i])}</del>`); i++;
    } else {
      if (b[j].trim()) out.push(`<ins>${esc(b[j])}</ins>`); j++;
    }
  }
  while (i < n) { if (a[i].trim()) out.push(`<del>${esc(a[i])}</del>`); i++; }
  while (j < m) { if (b[j].trim()) out.push(`<ins>${esc(b[j])}</ins>`); j++; }
  return out.join("");
}

function esc(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function sentenceStats(text) {
  const sentences = text.split(/[.!?]+/).map(s => s.trim())
    .filter(s => s.length > 1);
  if (!sentences.length) return null;
  const lens = sentences.map(s => s.split(/\s+/).length);
  const avg = lens.reduce((x, y) => x + y, 0) / lens.length;
  const variance = lens.reduce((x, y) => x + (y - avg) ** 2, 0) / lens.length;
  const sd = Math.sqrt(variance);
  // burstiness = SD / mean; humans typically land 0.4+, uniform AI text < 0.25
  const burstiness = avg ? sd / avg : 0;
  return {
    count: lens.length,
    avg: avg.toFixed(1),
    min: Math.min(...lens),
    max: Math.max(...lens),
    burstiness: burstiness.toFixed(2),
  };
}

let currentMode = "balanced";
let currentOutput = "";
let busy = false;

/* ---------------------------------------------------------- helpers */

function toast(msg, kind = "ok", ms = 2600) {
  el.toast.textContent = msg;
  el.toast.className = "toast " + kind;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.toast.classList.add("hidden"), ms);
}

function words(text) {
  return (text.trim().match(/\S+/g) || []).length;
}

function setBusy(state) {
  busy = state;
  el.humanizeBtn.disabled = state;
  el.humanizeBtn.innerHTML = state
    ? 'Humanizing<span class="loading-dots"></span>'
    : "Humanize &#10148;";
}

function openPywebview() {
  return new Promise((resolve) => {
    if (window.pywebview && window.pywebview.api) return resolve();
    window.addEventListener("pywebviewready", () => resolve());
  });
}

/* ---------------------------------------------------------- engine */

async function runHumanize() {
  if (busy) return;
  const text = el.inputText.value.trim();
  if (!text) { toast("Paste or upload some text first.", "error"); return; }

  setBusy(true);
  el.outputText.classList.remove("output-empty");
  el.outputText.textContent = "";
  el.outputMeta.textContent = "";
  el.diffView.innerHTML = "";
  showView("text");
  el.progressBar.classList.remove("hidden");
  setProgress(0, "Starting...");

  const options = {
    temperature: parseFloat(el.tempSlider.value),
    length: el.lengthSelect.value,
    extra_instructions: el.extraInput.value.trim(),
  };

  try {
    const res = await window.pywebview.api.humanize(text, currentMode, options);
    if (!res.ok) {
      // long errors are the actionable ones (quota, key, provider)
      const msg = res.error || "Humanization failed.";
      toast(msg, "error", msg.length > 120 ? 20000 : 5000);
      return;
    }

    currentOutput = res.text;
    lastInput = text;
    el.outputText.textContent = res.text;
    renderDiff();
    el.copyBtn.disabled = el.saveBtn.disabled = el.toInputBtn.disabled = false;

    // stats row: words, burstiness, provider info
    const st = sentenceStats(res.text);
    const bits = [`${words(res.text)} words`];
    if (st) bits.push(`<span class="stat-chip">sentences <b>${st.count}</b></span>` +
      `<span class="stat-chip">avg len <b>${st.avg}</b></span>` +
      `<span class="stat-chip">burstiness <b>${st.burstiness}</b></span>`);
    if (res.provider === "local") {
      bits.push("local cleanup (no API key)");
    } else {
      bits.push(`${res.provider} · ${res.model} · ${res.passes} pass(es)` +
                (res.seconds ? ` · ${res.seconds}s` : ""));
      // the configured model was busy/gone and another one answered
      if (res.model_note) bits.push(esc(res.model_note));
      // how many requests this cost, and what the free allowance has left
      if (res.requests && res.requests !== res.passes) {
        bits.push(`${res.requests} requests`);
      }
      const q = res.quota || {};
      if (q.limit && q.remaining !== undefined && q.remaining !== null) {
        bits.push(`${q.remaining} of ${q.limit} free requests left today`);
      }
    }
    el.outputMeta.innerHTML = bits.join("  ");

    if (res.note) toast(res.note, "error", 6000);
    else toast("Done.");

    if (el.autoCopyCheck.checked && currentOutput) {
      await window.pywebview.api.copy_to_clipboard(currentOutput);
      toast("Done -- copied to clipboard.");
    }
  } catch (err) {
    toast("Bridge error: " + err, "error", 5000);
  } finally {
    setBusy(false);
    el.progressBar.classList.add("hidden");
  }
}

let lastInput = "";

function setProgress(pct, label) {
  el.progressFill.style.width = pct + "%";
  el.progressLabel.textContent = label || "";
}

window.__hpProgress = (info) => {
  if (!busy || !info) return;
  const steps = info.total_passes * info.total_chunks;
  const done = (info.pass - 1) * info.total_chunks + (info.chunk - 1);
  const pct = Math.round((done / steps) * 100);
  const chunkWord = info.total_chunks > 1 ? ` · chunk ${info.chunk}/${info.total_chunks}` : "";
  setProgress(pct, `Pass ${info.pass}/${info.total_passes}${chunkWord} -- ${info.stage}`);
};

function showView(which) {
  const isDiff = which === "diff";
  el.outputText.classList.toggle("hidden", isDiff);
  el.diffView.classList.toggle("hidden", !isDiff);
  el.viewTextBtn.classList.toggle("active", !isDiff);
  el.viewDiffBtn.classList.toggle("active", isDiff);
}

function renderDiff() {
  if (!lastInput || !currentOutput) { el.diffView.innerHTML = ""; return; }
  const html = diffWords(lastInput, currentOutput);
  el.diffView.innerHTML = html ||
    "<span class=\"muted\">Text too large for diff view.</span>";
}

/* ---------------------------------------------------------- file IO */

async function handleUpload() {
  const res = await window.pywebview.api.pick_and_read_file();
  if (res.cancelled) return;
  if (!res.ok) { toast(res.error, "error"); return; }
  el.inputText.value = res.text;
  updateStats();
  toast(`Loaded ${res.name}`);
}

async function saveResult() {
  if (!currentOutput) return;
  const res = await window.pywebview.api.save_text_dialog(currentOutput);
  if (res.cancelled) return;
  if (res.ok) toast("Saved: " + res.path);
  else toast(res.error, "error");
}

/* ---------------------------------------------------------- history */

async function loadHistory() {
  const items = await window.pywebview.api.get_history();
  el.historyList.innerHTML = "";
  if (!items.length) {
    el.historyList.innerHTML = '<li class="history-empty">No history yet.</li>';
    return;
  }
  for (const it of items) {
    const li = document.createElement("li");
    li.innerHTML =
      `<div class="h-meta"><span>${it.ts}</span><span>${it.mode} · ${it.provider}</span></div>` +
      `<div class="h-preview"></div>`;
    li.querySelector(".h-preview").textContent = it.preview;
    li.addEventListener("click", async () => {
      const entry = await window.pywebview.api.get_history_entry(it.id);
      if (entry.error) return;
      el.inputText.value = entry.input;
      currentOutput = entry.output;
      el.outputText.classList.remove("output-empty");
      el.outputText.textContent = entry.output;
      el.copyBtn.disabled = el.saveBtn.disabled = el.toInputBtn.disabled = false;
      el.historyPanel.classList.add("hidden");
      updateStats();
    });
    el.historyList.appendChild(li);
  }
}

/* ---------------------------------------------------------- settings */

const NEEDS_BASE_URL = ["ollama", "lmstudio", "custom", "azure"];
const NO_KEY_NEEDED = ["ollama", "lmstudio"];
const BASE_HINTS = {
  ollama: "(default http://localhost:11434/v1)",
  lmstudio: "(default http://localhost:1234/v1)",
  custom: "(required, e.g. http://host:8080/v1)",
  azure: "(required, e.g. https://YOUR-RESOURCE.openai.azure.com)",
};

/* Per-provider model + base URL memory, sent by get_settings. Without this
   the fields kept whatever the previous provider had, so switching from
   OpenRouter to OpenAI asked OpenAI for an OpenRouter model id. */
let settingsSnapshot = { models: {}, bases: {}, defaults: {} };

function restoreProviderFields() {
  const p = el.providerSelect.value;
  const remembered = (settingsSnapshot.models || {})[p];
  el.modelInput.value = remembered
    || (settingsSnapshot.defaults || {})[p]
    || "";
  el.baseUrlInput.value = (settingsSnapshot.bases || {})[p] || "";
}

function refreshSettingsFields() {
  const p = el.providerSelect.value;
  el.apiKeyField.classList.toggle("hidden", NO_KEY_NEEDED.includes(p));
  el.baseUrlField.classList.toggle("hidden", !NEEDS_BASE_URL.includes(p));
  const hint = document.getElementById("baseUrlHint");
  if (hint) hint.textContent = BASE_HINTS[p] || "";
}

function showConnStatus(msg, kind = "ok") {
  el.connStatus.textContent = msg;
  const cls = kind === true ? "ok" : kind === false ? "error" : kind;
  el.connStatus.className = "conn-status " + cls;
}

async function loadModels() {
  el.loadModelsBtn.disabled = true;
  el.loadModelsBtn.textContent = "Loading...";
  try {
    // save current field values first so the right provider/key is used
    await window.pywebview.api.save_settings(
      el.providerSelect.value,
      el.modelInput.value.trim(),
      el.apiKeyInput.value.trim(),
      el.baseUrlInput.value.trim()
    );
    const res = await window.pywebview.api.get_models();
    if (!res.ok) { showConnStatus(res.error, false); return; }
    el.modelList.innerHTML = "";
    for (const m of res.models) {
      const opt = document.createElement("option");
      opt.value = m;
      el.modelList.appendChild(opt);
    }
    showConnStatus(`${res.models.length} models available -- click the model field to pick one.`, true);
  } catch (err) {
    showConnStatus("Bridge error: " + err, false);
  } finally {
    el.loadModelsBtn.disabled = false;
    el.loadModelsBtn.textContent = "Load models";
  }
}

async function testConnection() {
  try {
    await window.pywebview.api.save_settings(
      el.providerSelect.value,
      el.modelInput.value.trim(),
      el.apiKeyInput.value.trim(),
      el.baseUrlInput.value.trim()
    );
    const res = await window.pywebview.api.test_connection();
    if (!res.ok) { showConnStatus(res.error, false); return; }
    showConnStatus(res.warning ? `${res.message}  ${res.warning}` : res.message,
                   res.warning ? "warn" : "ok");
  } catch (err) {
    showConnStatus("Bridge error: " + err, false);
  }
}

async function openSettings() {
  try {
    const s = await window.pywebview.api.get_settings();
    settingsSnapshot = s;
    el.providerSelect.value = s.provider;
    el.modelInput.value = s.model || "";
    el.baseUrlInput.value = s.base_url || "";
    el.keyState.textContent = s.has_key ? "(key saved)" : "(no key set)";
    el.apiKeyInput.value = "";
    el.connStatus.className = "conn-status hidden";
    refreshSettingsFields();
    el.settingsModal.classList.remove("hidden");
  } catch (err) {
    toast("Could not open settings: " + err, "error", 5000);
  }
}

function collectUiSettings() {
  return {
    default_mode: el.defaultModeSelect.value,
    default_temperature: parseFloat(el.tempSlider.value),
    default_length: el.lengthSelect.value,
    auto_copy: el.autoCopyCheck.checked,
    font_size: parseInt(el.fontSizeInput.value, 10) || 14,
    history_limit: parseInt(el.historyLimitInput.value, 10) || 50,
  };
}

function applyUiSettings(ui) {
  el.tempSlider.value = ui.default_temperature;
  el.tempValue.textContent = ui.default_temperature;
  el.lengthSelect.value = ui.default_length;
  el.extraInput.value = "";  // per-session; not persisted
  el.autoCopyCheck.checked = !!ui.auto_copy;
  el.fontSizeInput.value = ui.font_size;
  el.historyLimitInput.value = ui.history_limit;
  document.documentElement.style.setProperty("--io-font-size", ui.font_size + "px");
  // default mode: select the matching mode button if current mode is untouched
  const btn = document.querySelector(`.mode-btn[data-mode="${ui.default_mode}"]`);
  if (btn && !localStorage.getItem("hp_mode_set")) {
    btn.click();
  }
}

async function saveSettings() {
  const res = await window.pywebview.api.save_settings(
    el.providerSelect.value,
    el.modelInput.value.trim(),
    el.apiKeyInput.value.trim(),
    el.baseUrlInput.value.trim(),
    collectUiSettings()
  );
  el.settingsModal.classList.add("hidden");
  applyFontSize();
  if (res.warning) toast(res.warning, "error", 6000);
  else toast("Settings saved.");
}

function applyFontSize() {
  const size = parseInt(el.fontSizeInput.value, 10) || 14;
  document.documentElement.style.setProperty("--io-font-size", size + "px");
}

/* ---------------------------------------------------------- theme */

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("hp_theme", theme);
}

function initTheme() {
  setTheme(localStorage.getItem("hp_theme") || "dark");
}

/* ---------------------------------------------------------- wiring */

function updateStats() {
  const t = el.inputText.value;
  el.inputStats.textContent = `${words(t)} words · ${t.length} chars`;
}

function bind() {
  el.humanizeBtn.addEventListener("click", runHumanize);
  el.inputText.addEventListener("input", updateStats);

  document.querySelectorAll(".mode-row .mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-row .mode-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentMode = btn.dataset.mode;
      localStorage.setItem("hp_mode_set", "1");
    });
  });

  el.copyBtn.addEventListener("click", async () => {
    const res = await window.pywebview.api.copy_to_clipboard(currentOutput);
    res.ok ? toast("Copied to clipboard.") : toast(res.error, "error");
  });

  el.saveBtn.addEventListener("click", saveResult);

  el.viewTextBtn.addEventListener("click", () => showView("text"));
  el.viewDiffBtn.addEventListener("click", () => showView("diff"));
  el.tempSlider.addEventListener("input", () => {
    el.tempValue.textContent = el.tempSlider.value;
  });

  el.toInputBtn.addEventListener("click", () => {
    el.inputText.value = currentOutput;
    updateStats();
    toast("Output moved to input. Run again to deepen the pass.");
  });

  el.uploadBtn.addEventListener("click", handleUpload);
  el.clearBtn.addEventListener("click", () => {
    el.inputText.value = "";
    updateStats();
  });

  el.historyBtn.addEventListener("click", () => {
    el.historyPanel.classList.toggle("hidden");
    if (!el.historyPanel.classList.contains("hidden")) loadHistory();
  });

  $("settingsBtn").addEventListener("click", openSettings);
  $("closeSettingsBtn").addEventListener("click", () =>
    el.settingsModal.classList.add("hidden"));
  $("saveSettingsBtn").addEventListener("click", saveSettings);
  $("loadModelsBtn").addEventListener("click", loadModels);
  $("testConnBtn").addEventListener("click", testConnection);
  el.providerSelect.addEventListener("change", () => {
    refreshSettingsFields();
    restoreProviderFields();
    el.connStatus.className = "conn-status hidden";
    el.modelList.innerHTML = "";
  });

  $("themeBtn").addEventListener("click", () => {
    setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });

  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey && e.key.toLowerCase() === "h") {
      e.preventDefault();
      el.historyPanel.classList.toggle("hidden");
      if (!el.historyPanel.classList.contains("hidden")) loadHistory();
    }
    if (e.ctrlKey && e.key === "Enter") runHumanize();
    if (e.key === "Escape") {
      el.settingsModal.classList.add("hidden");
      el.historyPanel.classList.add("hidden");
    }
  });

  $("clearHistoryBtn").addEventListener("click", async () => {
    await window.pywebview.api.clear_history();
    loadHistory();
    toast("History cleared.");
  });

  $("closeHistoryBtn").addEventListener("click", () =>
    el.historyPanel.classList.add("hidden"));
}

/* ---------------------------------------------------------- boot */

(async function boot() {
  initTheme();
  bind();
  updateStats();
  await openPywebview();
  try {
    const ui = await window.pywebview.api.get_ui_settings();
    applyUiSettings(ui);
    localStorage.removeItem("hp_mode_set");
  } catch (err) { /* defaults are fine */ }
  loadHistory();
})();
