"use strict";
const GUI_HEADER = {"X-Orbit-Gui": "1"};
let labPage = location.pathname === "/lab";
const $ = id => document.getElementById(id);
const els = Object.fromEntries(Object.entries({conn:"conn-badge",model:"model-badge",tools:"tools-toggle",think:"reasoning-effort",reset:"reset-btn",stop:"stop-btn",transcript:"transcript",hint:"empty-hint",phase:"status-phase",progress:"status-progress",rate:"status-rate",context:"status-context",tokens:"status-tokens",prompt:"prompt",send:"send-btn",panel:"side-panel",panelContent:"panel-content",backdrop:"panel-backdrop",compactWrap:"compact-wrap",compactBtn:"compact-btn",compactMenu:"compact-menu"}).map(([k,v]) => [k,$(v)]));
let localBusy = false, remoteBusy = false, connected = false, switching = false, generating = false, canDisconnect = false, disconnecting = false;
let contextCapacity = 0, currentModelId = null, currentAccelerator = "cpu", statusPoll = null, lastFocus = null;
let nearBottom = true, historyPending = true, conversationEpoch = 0;
let committedMessages=[], metricsSession=null, metricsWorkdir="";
let reasoningRequired=false, backendThinking=false, effortSupported=false, settingsSaving=false, settingsEpoch=0, confirmedSettings=null;
let uploads=[], uploading=false, panelEpoch=0, recentEpoch=0, recentStamp=null;
let toolChoices = {};
const LAB_MODEL = "inkling2-mini-ud-iq1-s";
const labReady = () => connected && canDisconnect;
const labSteeringReady = () => labReady() && currentModelId === LAB_MODEL && currentAccelerator === "cpu";
const labResults = new Map();
const labFiles = new Map();
const labVariants = new Map();
let labCustomDraft = "";
let labCustomExpected = "";
let labPaperPlanePrompt = "";
const labCanCompareCustom = () => Boolean(labPaperPlanePrompt && labCustomDraft.trim() === labPaperPlanePrompt);
let labGoal = "";
let labComparison = null;
let repaintLab = null;
let labMonitor = null;
let labSelection = null;
let currentSteering = null;
const busy = () => localBusy || remoteBusy || switching || settingsSaving || uploading;
const toolEnabled = name => ["on","terminal"].includes(els.tools.value) ||
  (els.tools.value === "custom" && confirmedSettings?.selected_tools?.includes(name));
const documentTools = () => toolEnabled("read_file");
const searchTools = () => toolEnabled("web_search");
const esc = value => String(value ?? "").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#39;");
async function api(path, body) {
  const res = await fetch(path, {method:body === undefined ? "GET":"POST",headers:{...GUI_HEADER,...(body === undefined ? {}:{"Content-Type":"application/json"})},body:body === undefined ? undefined:JSON.stringify(body)});
  const data = await res.json();
  if (!res.ok || data.ok === false) throw new Error(data.error || data.reason || `Request failed (${res.status})`);
  return data;
}
async function uploadLocalFile(path, file) {
  if (!file.size) throw new Error("Choose a nonempty file.");
  const response = await fetch(path, {
    method: "POST",
    headers: {...GUI_HEADER, "Content-Type": "application/octet-stream", "X-Orbit-Filename": encodeURIComponent(file.name)},
    body: file,
  });
  const {attachment, error} = await response.json();
  if (!response.ok) throw new Error(error || `Upload failed (${response.status}).`);
  return attachment;
}
function notice(message) {$("notice").textContent = message; $("notice").classList.toggle("hidden",!message);}
function syncControls() {
  const locked = busy();
  els.send.disabled = !connected || locked || !els.prompt.value.trim() || (uploads.length > 0 && !documentTools());
  $("disconnect-btn").disabled = locked || !canDisconnect;
  els.send.classList.toggle("hidden",generating);
  els.stop.classList.toggle("hidden",!generating);
  for (const el of [els.reset,els.tools,els.compactBtn,$("configure-tools")]) el.disabled = locked;
  for (const [enabled, ids] of [[documentTools(), ["attach-btn", "document-action"]],
      [searchTools(), ["web-btn", "research-action"]]]) {
    for (const id of ids) {
      $(id).hidden = !enabled;
      $(id).disabled = locked || !enabled;
    }
  }
  $("configure-tools").hidden = els.tools.value !== "custom";
  els.tools.querySelector('[value="custom"]').disabled = !Object.keys(toolChoices).length;
  els.think.disabled=locked || els.tools.value === "script";
  els.panelContent.querySelectorAll(".model-accelerator,[data-action-lock],.session-open,.session-delete,.session-actions button")
    .forEach(el => el.disabled = locked || el.dataset.unavailable === "true");
  for (const id of ["session-save","session-export"]) {
    const button=$(id);
    if(button)button.disabled=locked || !committedMessages.length;
  }
  els.panelContent.querySelectorAll(".model-row").forEach(syncModelRow);
  const customLabPrompt = $("lab-variant")?.value === "custom";
  const baselineOnly = customLabPrompt && !labCanCompareCustom();
  if ($("lab-run")) $("lab-run").disabled = locked || !labReady() ||
    (customLabPrompt && !$("lab-prompt").value.trim());
  if ($("lab-build")) $("lab-build").disabled = locked || !labSteeringReady() || customLabPrompt;
  if ($("lab-evaluate")) {
    $("lab-evaluate").hidden = baselineOnly;
    $("lab-evaluate").disabled = locked || !labSteeringReady() || baselineOnly ||
      !(customLabPrompt ? labCustomExpected : labGoal).trim();
    $("lab-run").classList.toggle("primary", baselineOnly);
  }
  if ($("lab-paper-plane")) $("lab-paper-plane").hidden = !customLabPrompt || !labPaperPlanePrompt || !baselineOnly;
  if ($("lab-load")) {
    const model = $("lab-model");
    if (!model.dataset.touched && !model.value && [...model.options].some(option => option.value === currentModelId)) {
      model.value = currentModelId;
    }
    $("lab-load").disabled = locked || $("lab-load").dataset.unavailable === "true" ||
      !model.value || (labReady() && currentModelId === model.value && currentAccelerator === "cpu");
  }
  for (const id of ["lab-experiment","lab-variant","lab-prompt","lab-model"]) {
    if ($(id)) $(id).disabled = locked;
  }
  if ($("lab-goal")) $("lab-goal").disabled = locked;
  if ($("lab-requirement")) $("lab-requirement").hidden = labReady();
  if ($("lab-run")) $("lab-run").textContent = currentSteering && !customLabPrompt ? "Run steered sample" : "Run baseline";
  if ($("lab-custom-help")) $("lab-custom-help").hidden = !customLabPrompt;
  if ($("lab-active-scale")) $("lab-active-scale").textContent =
    labReady() ? (currentSteering ? `Active scale ${currentSteering.scale}` : "Steering off") : "";
  if ($("lab-comparison")) {
    const comparison = $("lab-comparison");
    comparison.hidden = comparison.dataset.present !== "true" || !labSteeringReady();
    $("lab-run").hidden = !comparison.hidden;
    $("lab-manual-results").hidden = !comparison.hidden;
    $("lab-save-area").hidden = comparison.hidden;
  }
  document.querySelectorAll(".recent-chat,.attachment-remove").forEach(el => el.disabled = locked);
  $("attachment-help")?.classList.toggle("hidden",!uploads.length || documentTools());
  if (!locked) els.phase.textContent = connected ? "Ready":"No model loaded";
}
function refreshStatus() {
  if (!statusPoll) statusPoll = readStatus().finally(() => { statusPoll = null; });
  return statusPoll;
}
async function readStatus() {
  const statusSettingsEpoch=settingsEpoch;
  try {
    const data = await api("/api/status");
    toolChoices = data.tool_choices || {};
    connected = data.connected;
    canDisconnect = Boolean(data.can_disconnect);
    remoteBusy = data.busy;
    currentModelId = data.model_id;
    const activeDevice = data.acceleration?.active;
    currentAccelerator = ["cpu", "intel-gpu"].includes(activeDevice) ? activeDevice : "";
    reasoningRequired=Boolean(data.reasoning_required);backendThinking=Boolean(data.settings.think);
    const levels=Array.isArray(data.reasoning_effort_levels) ? data.reasoning_effort_levels.filter(value=>typeof value === "string") : [];
    effortSupported=levels.length>0;
    els.tools.querySelector('[value="script"]').disabled=!data.script_workspace_supported;
    const terminalOption=els.tools.querySelector('[value="terminal"]');
    if (terminalOption) terminalOption.disabled=terminalOption.hidden=!data.terminal_scope_supported;
    const options=effortSupported ? levels : ["none","high"];
    if (els.think.dataset.levels !== options.join(",")) {
      els.think.replaceChildren(...options.map(value=>{const option=document.createElement("option");option.value=value;option.textContent=effortSupported ? (value === "xhigh" ? "XHigh" : value.charAt(0).toUpperCase()+value.slice(1)) : value === "none" ? "Off" : "On";return option;}));
      els.think.dataset.levels=options.join(",");
    }
    metricsWorkdir=data.workdir || "";
    if (!localBusy) metricsSession=data.session?.name || null;
    els.conn.textContent = switching ? (disconnecting ? "Unloading model…":"Loading model…"):connected ? "Connected":data.model_unloaded ? "Disconnected":"Server offline";
    els.conn.className = `badge ${connected && !switching ? "on":"off"}`;
    const device = data.acceleration?.active === 'intel-gpu' ? 'Intel GPU' : data.acceleration?.active === 'cpu' ? 'CPU' : null;
    const direction = data.directional_steering;
    currentSteering = direction || null;
    const steering = direction ? `Steering ${direction.scale > 0 ? "+" : ""}${direction.scale}` : null;
    els.model.textContent = [data.model, device, steering].filter(Boolean).join(" · ");
    els.model.title = [data.acceleration?.device, direction ? `Directional steering (${direction.component})` : null].filter(Boolean).join(" · ");

    els.model.classList.toggle("hidden",!data.model);
    $("welcome-model").classList.toggle("hidden",connected);
    $("workspace").textContent = data.workdir || "Local workspace";
    $("workspace").title = data.workdir || "";
    contextCapacity = Number.isSafeInteger(data.context_length) && data.context_length > 0 ? data.context_length : 0;
    updateContext(data.context_used);
    const t = data.cumulative_tokens || {};
    els.tokens.textContent = t.prompt || t.completion ? `${(t.prompt || 0).toLocaleString()} in · ${(t.completion || 0).toLocaleString()} out · ${(t.cached || 0).toLocaleString()} cached`:"";
    els.tokens.title = "Cumulative input, output and reused input tokens across model calls in this conversation";
    if (!localBusy && !settingsSaving && statusSettingsEpoch === settingsEpoch) reflectSettings(data.settings);
    $("reasoning-note").classList.toggle("hidden",!reasoningRequired);
    $("reasoning-toggle-label").textContent=effortSupported ? "Reasoning effort" : "Reasoning";
    els.think.parentElement.title = data.reasoning_required ? "Higher effort can take longer. None requests minimum effort; this model still reasons internally.":"Request model reasoning before the answer";
    els.think.title=els.think.parentElement.title;
    if (remoteBusy && !localBusy && !switching) {
      historyPending = true;
      els.phase.textContent = "Orbit is busy in another tab";
    }
    if (!labPage && historyPending && !localBusy && !remoteBusy && !switching) {
      const epoch = conversationEpoch;
      try {
        const history = await api("/api/history");
        if (!localBusy && !switching && epoch === conversationEpoch) {
          renderHistory(history.messages,history.session);
          historyPending = false;
        }
      } catch { /* Retry the committed history on the next idle poll. */ }
    }
    const stamp=JSON.stringify([data.workdir,data.session?.name,data.session?.message_count]);
    if (stamp !== recentStamp && !busy()) {
      recentStamp=stamp;
      void refreshRecent();
    }
  } catch {
    connected = false;canDisconnect = false;
    els.conn.textContent = "Interface offline";
    els.conn.className = "badge off";
  } finally {syncControls();}
}
function reflectSettings(settings) {
  confirmedSettings={...settings};backendThinking=Boolean(settings.think);
  els.tools.value=settings.tools;
  els.think.value=effortSupported ? settings.reasoning_effort || (backendThinking ? "high":"none") : (backendThinking ? "high":"none");
}
async function pushSettings(changes={}) {
  if (busy()) return false;
  settingsEpoch++;settingsSaving=true;syncControls();
  try {
    const script=els.tools.value === "script";
    const settings={...confirmedSettings,tools:els.tools.value,think:!script && !effortSupported && els.think.value!=="none",
      reasoning_effort:script ? "none" : effortSupported ? els.think.value : null, ...changes};
    const saved=await api("/api/settings",settings);
    if(saved.settings)reflectSettings(saved.settings);
    notice("");
    return true;
  }
  catch (error) {
    if(confirmedSettings)reflectSettings(confirmedSettings);
    const feedback=$("settings-feedback");
    if(feedback) feedback.textContent=error.message;
    else notice(error.message);
    return false;
  }
  finally {settingsSaving=false;await refreshStatus();syncControls();}
}
function updateContext(used) {
  if (!Number.isSafeInteger(used) || used < 0 || !contextCapacity) {els.context.textContent="";els.compactWrap.classList.add("hidden");return;}
  const pct = Math.min(100,Math.round(used/contextCapacity*100));
  els.context.innerHTML = `<span>Context ${used.toLocaleString()} / ${contextCapacity.toLocaleString()}</span><span class="ctx-bar"><span class="ctx-fill ${pct>90?"danger":pct>75?"warn":""}" style="width:${pct}%"></span></span>`;
  els.compactWrap.classList.toggle("hidden",used === 0);
}
function openPanel(title,html) {
  if (els.panel.classList.contains("hidden")) lastFocus = document.activeElement;
  $("panel-title").textContent = title;
  els.panel.setAttribute("aria-label",title);
  els.panel.classList.toggle("lab-panel",title==="LAB");
  els.panelContent.innerHTML = html;
  els.panel.classList.remove("hidden");
  if (labPage) {
    $("panel-close").textContent = title === "LAB" ? "Back to chat" : "Back to LAB";
    $("panel-close").removeAttribute("aria-label");
    els.panel.scrollTop = 0;
    els.panel.focus({preventScroll:true});
    return;
  }
  els.backdrop.classList.remove("hidden");
  $("workspace-shell").inert = true;$("sidebar").inert = true;
  $("panel-close").focus();
}
function closePanel() {
  if (labPage) {
    if ($("panel-title").textContent === "LAB") navigateWorkspace("/");
    else void showLab();
    return;
  }
  panelEpoch++;
  els.panel.classList.add("hidden");els.backdrop.classList.add("hidden");
  $("workspace-shell").inert = false;$("sidebar").inert = false;
  lastFocus?.focus();
}
function panelError(title,error) {openPanel(title,`<p class="error-text" role="alert">${esc(error.message)}</p>`);}
const modelOptions = (values = {}) => ({
  threads: values?.threads ?? null,
  threads_batch: values?.threads_batch ?? null,
  repack: values?.repack || null,
  direction_file: values?.direction_file || null,
  direction_scale: values?.direction_file ? (values.direction_scale ?? -0.5) : null,
});
function savedModelConfig(id) {
  try { return JSON.parse(localStorage.getItem(`orbit-model-config:${id}`)) || {}; }
  catch { return {}; }
}
function storeModelConfig(id, config) {
  try { localStorage.setItem(`orbit-model-config:${id}`, JSON.stringify(config)); }
  catch { /* The loaded configuration remains available from the server. */ }
}
function readModelOptions(row) {
  if (row.querySelector(".model-accelerator").value !== "cpu") return modelOptions();
  const form = row.querySelector(".model-config");
  const number = name => form.elements[name]?.value ? form.elements[name].valueAsNumber : null;
  return modelOptions({
    threads: number("threads"),
    threads_batch: number("threads_batch"),
    repack: form.elements.repack.value,
    direction_file: form.elements.direction_file?.value.trim(),
    direction_scale: number("direction_scale"),
  });
}
function syncModelRow(row) {
  const select = row.querySelector(".model-accelerator");
  const button = row.querySelector(".model-select");
  const toggle = row.querySelector(".model-config-toggle");
  const form = row.querySelector(".model-config");
  const data = button.dataset;
  const cpu = select.value === "cpu";
  const ready = cpu ? data.cpuReady === "true" : data.gpuReady === "true";
  const current = data.active === "true" && select.value === data.activeDevice;
  const changed = JSON.stringify(readModelOptions(row)) !== data.activeOptions;
  const selectable = data.available === "true" && data.canSwitch === "true";
  button.disabled = busy() || !selectable || !ready;
  toggle.disabled = busy() || !selectable;
  form.querySelector("fieldset").disabled = busy() || !selectable || !cpu;
  form.querySelector("fieldset").hidden = !cpu;
  form.querySelector(".model-gpu-note").hidden = cpu;
  if (form.elements.direction_scale) {
    form.elements.direction_scale.disabled = !form.elements.direction_file.value.trim();
  }
  button.textContent = data.local !== "true" ? "Not downloaded" : data.available !== "true" ? "Unsupported"
    : !ready ? "Backend unavailable" : current ? (changed ? "Apply settings" : "New chat") : "Load model";
}
function bindFilter(input, container, selector, empty) {
  input.oninput=()=>{
    const query=input.value.trim().toLowerCase();
    for (const row of container.querySelectorAll(selector)) row.hidden=!row.dataset.search.includes(query);
    for (const section of container.querySelectorAll(".model-group")) section.hidden=!section.querySelector(selector+":not([hidden])");
    empty.hidden=Boolean(container.querySelector(selector+":not([hidden])"));
  };
}
async function showModels(directionPath, directionScale = -0.5) {
  const epoch=++panelEpoch;
  openPanel("Models","<p class='dim'>Reading the local model store…</p>");
  try {
    const data = await api("/api/models");
    if (epoch!==panelEpoch) return;
    const renderModel = (m, index) => {
      const current = Boolean(currentModelId && m.model_id === currentModelId);
      const usable = m.available && m.verified;
      const key = m.model_id || m.path || m.model;
      const configured = savedModelConfig(key);
      const source = current && currentAccelerator === "cpu" ? data.launch_options : configured.options;
      const values = modelOptions(m.model_id === LAB_MODEL && typeof directionPath === "string" ?
        {...source, direction_file:directionPath, direction_scale:directionScale} : source);
      const selectedDevice = current ? currentAccelerator : configured.accelerator;
      const configId = `model-config-${index}`;
      const maxThreads = Number.isSafeInteger(data.max_threads) ? data.max_threads : 6;
      const defaults = m.cpu_defaults || {};
      const defaultCount = (count) => Number.isSafeInteger(count) ? `Default (${count})` : "Default";
      const defaultRepack = {on: "On", off: "Off", auto: "Auto"}[defaults.repack];
      return `<div class="model-row" data-search="${esc(m.model.toLowerCase())}">
        <div class="model-heading">
          <div class="model-name">${esc(m.model)}<div><span class="tag ${m.verified ? "" : "warn"}">${m.verified ? "Verified profile" : "Unsupported profile"}</span>${current ? '<span class="tag">Active</span>' : ""}</div></div>
          <button type="button" class="model-config-toggle" aria-expanded="false" aria-controls="${configId}" aria-label="Configure ${esc(m.model)}">Configure</button>
        </div>
        <div class="model-config-wrap" id="${configId}" hidden>
          <form class="model-config">
            <fieldset>
              <div class="model-config-grid">
                <label>Threads <input type="number" name="threads" min="1" max="${maxThreads}" step="1" placeholder="${defaultCount(defaults.threads)}" value="${esc(values.threads)}"></label>
                <label>Batch threads <input type="number" name="threads_batch" min="1" max="${maxThreads}" step="1" placeholder="${defaultCount(defaults.threads_batch)}" value="${esc(values.threads_batch)}"></label>
                <label class="model-config-wide">CPU weight repacking
                  <select name="repack">${[["", defaultRepack ? `Default (${defaultRepack})` : "Default"], ["auto", "Auto"], ["off", "Off"], ["on", "On"]].map(([value, label]) => `<option value="${value}" ${(values.repack || "") === value ? "selected" : ""}>${label}</option>`).join("")}</select>
                </label>
                ${m.steering_supported ? `<div class="model-config-wide">
                  <label for="${configId}-direction">Direction file</label>
                  <div class="model-direction-input">
                    <input type="text" id="${configId}-direction" name="direction_file" placeholder="Path to a .direction file" value="${esc(values.direction_file)}" maxlength="4096" spellcheck="false">
                    <button type="button" class="model-direction-choose">Choose file</button>
                  </div>
                  <input type="file" class="model-direction-picker" accept=".direction,application/octet-stream" hidden>
                </div>
                <label class="model-config-wide">Steering scale
                  <input type="number" name="direction_scale" min="-2" max="2" step="any" placeholder="-0.5" value="${esc(values.direction_scale)}">
                  <small>Enter a scale from −2 to 2. Zero turns steering off.</small>
                </label>` : ""}
              </div>
            </fieldset>
            <p class="dim model-gpu-note" hidden>Intel GPU uses its own startup profile.</p>
          </form>
        </div>
        <div class="model-actions">
          <select class="model-accelerator" aria-label="Device for ${esc(m.model)}" data-unavailable="${!usable || !data.can_switch}">
            <option value="cpu">CPU (default)</option>
            <option value="intel-gpu" ${m.intel_gpu_ready ? "" : "disabled"} ${m.intel_gpu_ready && selectedDevice === "intel-gpu" ? "selected" : ""}>Intel GPU (experimental)</option>
          </select>
          <button class="model-select" data-key="${esc(key)}" data-active="${current}" data-active-device="${currentAccelerator}" data-active-options="${esc(JSON.stringify(modelOptions(current ? data.launch_options : {})))}" data-cpu-ready="${m.backend_ready}" data-gpu-ready="${m.intel_gpu_ready}" data-available="${usable}" data-local="${m.available}" data-can-switch="${data.can_switch}" data-id="${esc(m.model_id)}" data-path="${esc(m.path)}" disabled>Load model</button>
        </div>
      </div>`;
    };
    const ready=m=>m.available && m.verified;
    const group=(title,rows)=>rows.length ? `<section class="model-group"><h3>${title}</h3>${rows.map(m => renderModel(m, data.models.indexOf(m))).join("")}</section>` : "";
    openPanel("Models",`<label class="sr-only" for="model-search">Find a model</label><input class="panel-search" id="model-search" type="search" placeholder="Find a model…"><p class="dim">Loading a model or applying startup settings starts a new chat.</p>${!data.can_switch?'<p class="notice-banner">Model selection is controlled by the external server.</p>':""}<p id="model-load-error" class="error-text" role="alert" hidden></p><div id="model-list">${group("Available & verified",data.models.filter(ready))}${group("Other models",data.models.filter(m=>!ready(m)))}</div><p id="model-empty" class="panel-empty" ${data.models.length?"hidden":""}>No matching models.</p>`);
    bindFilter($("model-search"),$("model-list"),".model-row",$("model-empty"));
    els.panelContent.querySelectorAll(".model-row").forEach(row => {
      const select = row.querySelector(".model-accelerator");
      const form = row.querySelector(".model-config");
      const wrap = row.querySelector(".model-config-wrap");
      const toggle = row.querySelector(".model-config-toggle");
      const button = row.querySelector(".model-select");
      const picker = form.querySelector(".model-direction-picker");
      if (picker) {
        form.querySelector(".model-direction-choose").onclick = () => picker.click();
        picker.onchange = async () => {
          const file = picker.files[0];
          picker.value = "";
          if (!file || busy()) return;
          const feedback = $("model-load-error");
          feedback.hidden = true;
          uploading = true;
          syncControls();
          try {
            const uploaded = await uploadLocalFile("/api/model-directions", file);
            if (epoch === panelEpoch) form.elements.direction_file.value = uploaded.path;
          } catch (error) {
            if (epoch === panelEpoch) {
              feedback.textContent = error.message;
              feedback.hidden = false;
            }
          } finally {
            uploading = false;
            syncControls();
          }
        };
      }
      select.onchange = () => syncModelRow(row);
      form.oninput = () => syncModelRow(row);
      const expand = expanded => {
        wrap.hidden = !expanded;
        toggle.setAttribute("aria-expanded", String(expanded));
      };
      toggle.onclick = () => expand(wrap.hidden);
      if (button.dataset.id === LAB_MODEL && typeof directionPath === "string") expand(true);
      form.onsubmit = event => {
        event.preventDefault();
        button.click();
      };
      button.onclick = async () => {
        if (busy()) return;
        const accelerator = select.value;
        if (accelerator === "cpu" && !form.checkValidity()) {
          expand(true);
          form.reportValidity();
          return;
        }
        const options = readModelOptions(row);
        const reuse = button.textContent === "New chat";
        $("model-load-error").hidden = true;
        switching = true;
        syncControls();
        notice(reuse ? "Starting a new chat with the loaded model…" : "Loading the selected model. This may take a few minutes…");
        button.textContent = "Loading…";
        try {
          const active = await api("/api/model", {
            model_id: button.dataset.id || null,
            path: button.dataset.path || null,
            accelerator,
            launch_options: options,
          });
          storeModelConfig(button.dataset.key, {
            accelerator,
            options: accelerator === "cpu" ? active.launch_options || options : savedModelConfig(button.dataset.key).options,
          });
          clearTranscript();
          if (epoch === panelEpoch) closePanel();
          notice("");
        } catch (error) {
          notice(error.message);
          if (epoch === panelEpoch) {
            $("model-load-error").textContent = error.message;
            $("model-load-error").hidden = false;
          }
        } finally {
          switching = false;
          remoteBusy = false;
          await refreshStatus();
        }
      };
    });
    syncControls();
  } catch(error) {if(epoch===panelEpoch)panelError("Models",error);}
}

async function showLab() {
  const epoch = ++panelEpoch;
  openPanel("LAB","<p class='dim'>Reading experiments…</p>");
  try {
    const [data, registry] = await Promise.all([api("/api/lab"), api("/api/models")]);
    if (epoch !== panelEpoch) return;
    labPaperPlanePrompt = typeof data.paper_plane_prompt === "string" ? data.paper_plane_prompt : "";
    const experiments = new Map(data.experiments.map(item => [item.id,item]));
    labSelection = experiments.has(labSelection) ? labSelection : experiments.keys().next().value;
    const models = new Map(registry.models.filter(model => model.selectable && model.model_id)
      .map(model => [model.model_id, model.model]));
    openPanel("LAB",`<div class="lab-controls">
        <label>Model<select id="lab-model"><option value="">Choose a local model</option>${[...models].map(([id, title]) =>
          `<option value="${esc(id)}">${esc(title)}</option>`).join("")}</select></label>
        <button id="lab-load" data-unavailable="${!registry.can_switch}">Load on CPU</button>
        <button id="lab-models" data-action-lock>Models</button>
      </div>
      <p id="lab-requirement" class="notice-banner">Load a verified model to run a baseline.</p>
      <div class="lab-controls">
        <label>Experiment<select id="lab-experiment">${data.experiments.map(item =>
          `<option value="${esc(item.id)}">${esc(item.title)}</option>`).join("")}</select></label>
        <label>Prompt variant<select id="lab-variant"></select></label>
      </div>
      <p id="lab-active-scale" class="dim"></p>
      <div class="lab-fields">
        <div>
          <h3><label for="lab-prompt">Test prompt</label></h3>
          <textarea id="lab-prompt" class="lab-prompt" rows="4" maxlength="2000" aria-describedby="lab-custom-help"></textarea>
          <p id="lab-custom-help" class="dim" hidden>Select Run baseline to run this prompt with steering off. Orbit restores the previous settings after the run.</p>
          <button type="button" id="lab-paper-plane" data-action-lock hidden>Use paper-plane example</button>
        </div>
        <div>
          <h3><label for="lab-goal">Expected result</label></h3>
          <textarea id="lab-goal" class="lab-prompt" rows="4" maxlength="800" aria-describedby="lab-goal-help" placeholder="Describe what the answer should do"></textarea>
          <p id="lab-goal-help" class="dim">Choose a guided prompt on Inkling IQ1_S (CPU) to compare steering scales against this result.</p>
        </div>
      </div>
      <div class="lab-controls">
        <button id="lab-evaluate" class="primary">Evaluate scales</button>
        <button id="lab-run">Run baseline</button>
      </div>
      <p id="lab-feedback" role="status" aria-live="polite"></p>
      <div id="lab-monitor" class="lab-monitor"></div>
      <div id="lab-comparison" hidden></div>
      <div id="lab-manual-results">
        <p id="lab-match" class="notice-banner" hidden>Startup settings changed between runs. Match them in Models to compare steering alone.</p>
        <div id="lab-results" class="lab-results">
          <section><h3>Response without steering</h3><p id="lab-baseline-expected" class="dim" hidden></p><div id="lab-baseline"></div></section>
          <section id="lab-active-result"><h3>Response with steering</h3><div id="lab-steered"></div></section>
        </div>
      </div>
      <div id="lab-save-area" hidden></div>
      <div id="lab-file" class="lab-file" hidden></div>
      <details class="lab-manual-options"><summary>Manual direction tools</summary>
        <button id="lab-build">Build and save preset direction</button>
      </details>`);
    const select = $("lab-experiment");
    const variant = $("lab-variant");
    const prompt = $("lab-prompt");
    const goal = $("lab-goal");
    const model = $("lab-model");
    labMonitor = new OrbitLabMonitor($("lab-monitor"), api);
    void labMonitor.poll();
    goal.value = labGoal;
    if (models.has(currentModelId)) model.value = currentModelId;
    model.onchange = () => { model.dataset.touched = "true"; syncControls(); };
    const renderResult = (id, result) => {
      const node = $(id);
      node.replaceChildren();
      if (!result) {
        node.textContent = "No run yet.";
        return;
      }
      const meta = document.createElement("p");
      meta.className = "dim";
      const digest = result.steering?.direction_sha256;
      const scale = result.steering ? `Scale ${result.steering.scale} (${result.steering.component}${digest ? `, ${digest.slice(0,8)}` : ""})` : "Scale 0";
      if (digest) meta.title = `Direction SHA-256 ${digest}`;
      meta.textContent = `${scale} · ${result.prompt_tokens ?? "—"} in · ${result.completion_tokens ?? "—"} out · ${result.elapsed}s · Finish: ${result.finish_reason || "unknown"}`;
      const answer = document.createElement("pre");
      answer.textContent = result.answer || (result.finish_reason === "length"
        ? "The token limit was reached before a visible answer." : "No visible answer was generated.");
      node.append(meta, answer);
    };
    const render = (updatePrompt = true) => {
      select.value = labSelection;
      const experiment = experiments.get(labSelection);
      const selected = labVariants.get(labSelection) ?? 0;
      const custom = selected === "custom";
      variant.replaceChildren(...experiment.samples.map((item, index) => {
        const option = document.createElement("option");
        option.value = String(index);
        option.textContent = item.title;
        return option;
      }));
      variant.add(new Option("Custom prompt","custom"));
      variant.value = String(selected);
      const saved = labResults.get(resultKey(labSelection, selected)) || {};
      const result = custom && saved.draft !== labCustomDraft ? {} : saved;
      const comparison = matchingComparison();
      const bank = comparison?.saved || (custom ? null : labFiles.get(labSelection));
      const direction = bank?.direction;
      if (updatePrompt) prompt.value = custom ? labCustomDraft : experiment.samples[selected].prompt;
      const expected = custom ? labCustomExpected : labGoal;
      if (goal.value !== expected) goal.value = expected;
      $("lab-goal-help").textContent = custom && !labCanCompareCustom()
        ? "Optional note shown with your baseline. Use the paper-plane example to compare steering scales in Custom prompt."
        : custom ? "Describe the outcome to check with the puppet-show steering direction." :
          "Describe the outcome Inkling should check when comparing steering scales.";
      const expectedNote = $("lab-baseline-expected");
      expectedNote.hidden = !custom || !result.baseline || !expected.trim();
      expectedNote.textContent = expectedNote.hidden ? "" : `Expected result — ${expected.trim()}`;
      $("lab-active-result").hidden = custom;
      $("lab-results").classList.toggle("baseline-only", custom);
      renderResult("lab-baseline",result.baseline);
      renderResult("lab-steered",result.active);
      $("lab-match").hidden = !(result.baseline && result.active &&
        JSON.stringify(result.baseline.configuration) !== JSON.stringify(result.active.configuration));
      const file = $("lab-file");
      file.replaceChildren();
      file.hidden = !direction;
      labMonitor.setSelectedBank(comparison?.result.inspection || bank?.inspection);
      if (direction) {
        const path = document.createElement("code");
        path.textContent = direction.path;
        const use = document.createElement("button");
        use.textContent = "Open in Models";
        use.onclick = () => { if (!busy()) void showModels(direction.path, bank.scale ?? experiment.scale); };
        use.dataset.actionLock = "";
        file.append(path,use);
      }
      renderComparison();
      syncControls();
    };
    const resultKey = (experiment, selected) => `${currentModelId}:${currentAccelerator}:${selected === "custom" ? selected : `${experiment}:${selected}`}`;
    const matchingComparison = () => labComparison && labComparison.experiment === labSelection &&
      labComparison.variant === (labVariants.get(labSelection) ?? 0) &&
      (labComparison.variant === "custom"
        ? labComparison.prompt === labCustomDraft.trim() && labComparison.goal === labCustomExpected.trim()
        : labComparison.goal === labGoal.trim()) ? labComparison : null;
    const renderComparison = () => {
      const container = $("lab-comparison");
      const saveArea = $("lab-save-area");
      container.replaceChildren();
      saveArea.replaceChildren();
      const comparison = matchingComparison();
      container.dataset.present = String(Boolean(comparison));
      if (!comparison) return;
      const {trials, verdicts, recommendation} = comparison.result;
      const summary = document.createElement("p");
      summary.className = "notice-banner";
      summary.textContent = recommendation ? `Suggested scale ${recommendation.scale}. This is the smallest tested change that met your expected result.` :
        verdicts[0] === true ? "The baseline already meets your expected result." :
        verdicts.includes(null) ? "The comparison was inconclusive. Check the answers or make the expected result more specific." :
        "None of the tested scales met your expected result.";
      container.append(summary);
      const results = document.createElement("div");
      results.className = "lab-results";
      const selected = recommendation ? trials.findIndex(trial => trial.steering?.scale === recommendation.scale) : 1;
      const other = selected === 1 ? 2 : 1;
      const makeAnswer = (index, label) => {
        const section = document.createElement("section");
        const title = document.createElement("h3");
        title.textContent = label;
        const rating = document.createElement("p");
        rating.className = "dim";
        const verdict = verdicts[index];
        rating.textContent = verdict === null ? "Inconclusive" : verdict ? "Goal met" : "Goal unmet";
        const answer = document.createElement("div");
        answer.id = `lab-trial-${index}`;
        section.append(title, rating, answer);
        return section;
      };
      results.append(makeAnswer(0, "Response without steering"), makeAnswer(selected, "Response with steering"));
      const extra = document.createElement("details");
      extra.className = "lab-extra-trial lab-results baseline-only";
      const extraTitle = document.createElement("summary");
      extraTitle.textContent = "Other tested scale";
      extra.append(extraTitle,makeAnswer(other,"Response with steering"));
      container.append(results,extra);
      trials.forEach((trial, index) => renderResult(`lab-trial-${index}`, trial));
      if (recommendation && !comparison.saved) {
        const save = document.createElement("button");
        save.textContent = "Save direction";
        save.dataset.actionLock = "";
        save.onclick = async () => {
          if (busy()) return;
          await labAction("Saving the direction…", async () => {
            const bank = await api("/api/lab/save", {draft:recommendation.draft});
            if (comparison.variant !== "custom") labFiles.set(comparison.experiment, bank);
            comparison.saved = bank;
            return "Direction saved.";
          });
        };
        save.className = "primary";
        saveArea.append(save);
      }
    };
    select.onchange = () => { labSelection = select.value; $("lab-feedback").textContent=""; render(); };
    variant.onchange = () => {
      labVariants.set(labSelection, variant.value === "custom" ? "custom" : Number(variant.value));
      $("lab-feedback").textContent = "";
      render();
      if (variant.value === "custom") prompt.focus();
    };
    prompt.oninput = () => {
      labCustomDraft = prompt.value;
      labResults.delete(resultKey(labSelection, "custom"));
      $("lab-feedback").textContent = "";
      if (variant.value !== "custom") {
        labVariants.set(labSelection, "custom");
      }
      render(false);
    };
    $("lab-paper-plane").onclick = () => {
      if (busy() || !labPaperPlanePrompt) return;
      prompt.value = labPaperPlanePrompt;
      prompt.oninput();
      goal.focus();
    };
    goal.oninput = () => {
      if (variant.value === "custom") labCustomExpected = goal.value;
      else labGoal = goal.value;
      $("lab-feedback").textContent = "";
      render(false);
    };
    $("lab-models").onclick = () => { if (!busy()) void showModels(); };
    const labAction = async (message, action) => {
      const feedback = $("lab-feedback");
      localBusy = true;
      syncControls();
      feedback.textContent = message;
      try {
        const done = await action();
        // A poll started during a temporary LAB launch may hold stale status.
        if (statusPoll) await statusPoll;
        await refreshStatus();
        if (epoch === panelEpoch) {
          feedback.textContent = done;
          render();
        } else if ($("lab-feedback") && repaintLab) {
          repaintLab();
          $("lab-feedback").textContent = done;
        }
      } catch (error) {
        if (epoch === panelEpoch) feedback.textContent = error.message;
      } finally {
        localBusy = false;
        remoteBusy = false;
        await refreshStatus();
        syncControls();
      }
    };
    const run = async build => {
      if (busy() || !labReady()) return;
      const experiment = labSelection;
      const selected = labVariants.get(experiment) ?? 0;
      const custom = selected === "custom";
      if (custom && (build || !labCustomDraft.trim())) return;
      const payload = {experiment,variant:selected,...(custom ? {prompt:labCustomDraft} : {})};
      const key = resultKey(experiment, selected);
      const message = build ? "Capturing FFN activations and reconnecting the model…" :
        custom && currentSteering ? "Pausing steering for this baseline and restoring it afterward…" : "Running the sample…";
      await labAction(message, async () => {
        const result = await api(build ? "/api/lab/build" : "/api/lab/run", payload);
        if (build) labFiles.set(experiment,result);
        else if (!custom || payload.prompt === labCustomDraft) {
          const entry = labResults.get(key) || {};
          if (custom) entry.draft = payload.prompt;
          entry[result.steering ? "active" : "baseline"] = result;
          labResults.set(key,entry);
        }
        return build ? "FFN direction saved." : "Sample recorded.";
      });
    };
    $("lab-load").onclick = () => {
      if (busy()) return;
      void labAction("Loading the selected model. This starts a new chat…", async () => {
        await api("/api/model", {model_id:model.value, accelerator:"cpu"});
        clearTranscript();
        return "Model loaded.";
      });
    };
    $("lab-evaluate").onclick = () => {
      if (busy() || !labSteeringReady()) return;
      const experiment = labSelection;
      const selected = labVariants.get(experiment) ?? 0;
      const custom = selected === "custom";
      const expected = (custom ? labCustomExpected : labGoal).trim();
      if ((custom && !labCanCompareCustom()) || !expected) return;
      const typedPrompt = custom ? labCustomDraft.trim() : null;
      labComparison = null;
      render(false);
      void labAction("Testing three scales and comparing answers. This may take several minutes…", async () => {
        const result = await api("/api/lab/evaluate", {experiment, variant:selected, expected_result:expected,
          ...(custom ? {prompt:typedPrompt} : {})});
        labComparison = {experiment, variant:selected, goal:expected, prompt:typedPrompt, result};
        return "Comparison finished.";
      });
    };
    $("lab-run").onclick = () => void run(false);
    $("lab-build").onclick = () => void run(true);
    repaintLab = render;
    render();
  } catch (error) {
    if (epoch === panelEpoch) panelError("LAB",error);
  }
}
async function loadSession(file) {
  const epoch=panelEpoch;
  return sessionAction(async()=>{
    const data=await api("/api/session/load",{file});
    setUploads([]);renderHistory(data.messages,data.session);
    if (epoch===panelEpoch && !els.panel.classList.contains("hidden")) closePanel();
  });
}
async function refreshRecent() {
  const epoch=++recentEpoch;
  try {
    const {sessions}=await api("/api/sessions");
    if (epoch!==recentEpoch) return;
    const buttons=sessions.slice(0,6).map(session=>{
      const button=document.createElement("button");
      button.className="recent-chat";
      button.textContent=button.title=session.first_prompt || "Untitled conversation";
      if (session.file===metricsSession) button.setAttribute("aria-current","true");
      button.onclick=()=>loadSession(session.file);
      return button;
    });
    $("recent-list").replaceChildren(...buttons);
    $("recent").classList.toggle("hidden",!buttons.length);
    syncControls();
  } catch { /* Conversation history remains available from its own panel. */ }
}
function exportConversation() {
  if (!committedMessages.length) return;
  const title=$("conversation-title").textContent.replace(/\s+/g," ").trim();
  const markdown=[`# ${title}`,...committedMessages.map(message=>
    `## ${message.role==="user"?"You":"Orbit"}\n\n${message.content}`)].join("\n\n")+"\n";
  const url=URL.createObjectURL(new Blob([markdown],{type:"text/markdown;charset=utf-8"}));
  const link=document.createElement("a");
  link.href=url;link.download="orbit-conversation.md";link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function showSessions() {
  const epoch=++panelEpoch;
  openPanel("Conversations","<p class='dim'>Reading saved conversations…</p>");
  try {
    const data=await api("/api/sessions");
    if(epoch!==panelEpoch)return;
    const row=s=>`<div class="session-row" data-search="${esc((s.first_prompt || "Untitled conversation").toLowerCase())}"><div class="session-main"><div class="session-title" title="${esc(s.first_prompt)}">${esc(s.first_prompt || "Untitled conversation")}</div><div class="dim">${esc(new Date(s.updated_at).toLocaleString("en-GB"))}</div></div><div class="session-row-actions"><button class="session-open" data-file="${esc(s.file)}">Open</button><button class="session-delete danger" data-file="${esc(s.file)}" aria-label="Delete conversation: ${esc(s.first_prompt || "Untitled conversation")}">Delete</button></div></div>`;
    openPanel("Conversations",`<label class="sr-only" for="session-search">Find a conversation</label><input id="session-search" class="panel-search" type="search" placeholder="Find a conversation…"><div class="session-actions"><button id="session-export" data-unavailable="${!committedMessages.length}"><svg class="icon" aria-hidden="true"><use href="#i-download"/></svg> Export current</button><button id="session-save" data-unavailable="${!committedMessages.length}">Save current</button><button id="session-clear" class="danger" data-unavailable="${!data.sessions.length}">Delete all saved</button></div><div id="session-list">${data.sessions.map(row).join("")}</div><p id="session-empty" class="panel-empty" ${data.sessions.length?"hidden":""}>${data.sessions.length?"No matching conversations.":"No saved conversations yet."}</p>`);
    bindFilter($("session-search"),$("session-list"),".session-row",$("session-empty"));
    syncControls();
    $("session-export").onclick=exportConversation;
    $("session-save").onclick=()=>sessionAction(async()=>{
      await api("/api/session/save",{});
      if(epoch===panelEpoch)$("session-save").textContent="Saved";
      void refreshRecent();
    });
    $("session-clear").onclick=()=>{
      if(busy() || !confirm("Delete all saved conversations for this workspace? This cannot be undone."))return;
      void sessionAction(async()=>{
        await api("/api/session/clear-all",{});
        forgetAnswerMetrics();setUploads([]);clearTranscript();
        void refreshRecent();if(epoch===panelEpoch)await showSessions();
      });
    };
    els.panelContent.querySelectorAll(".session-delete").forEach(button=>{
      button.onclick=()=>{
        if(busy() || !confirm("Delete this saved conversation? This cannot be undone."))return;
        void sessionAction(async()=>{
          const data=await api("/api/session/delete",{file:button.dataset.file});
          if(data.current_cleared){forgetAnswerMetrics();setUploads([]);clearTranscript();}
          void refreshRecent();if(epoch===panelEpoch)await showSessions();
        });
      };
    });
    els.panelContent.querySelectorAll(".session-open").forEach(button=>{
      button.onclick=()=>loadSession(button.dataset.file);
    });
  } catch(error) {if(epoch===panelEpoch)panelError("Conversations",error);}
}
async function sessionAction(action) {
  if(busy())return;
  const epoch=panelEpoch;
  localBusy=true;
  conversationEpoch++;
  syncControls();
  els.phase.textContent="Updating conversation…";
  try {await action();}
  catch(error) {
    notice(error.message);
    if(epoch===panelEpoch && !els.panel.classList.contains("hidden"))panelError("Conversations",error);
  } finally {localBusy=false;await refreshStatus();syncControls();}
}
const presets={
  default:{max_tokens:2048,temperature:0},
  short:{max_tokens:512,temperature:0},
  creative:{max_tokens:2048,temperature:0.8},
};
function setTheme(theme) {
  document.documentElement.dataset.theme=theme;
  try {localStorage.setItem("orbit.theme",theme);} catch {}
}
function getTheme() {
  try {const saved=localStorage.getItem("orbit.theme");if(["system","light","dark"].includes(saved))return saved;} catch {}
  return "system";
}
function showSettings() {
  panelEpoch++;
  openPanel("Settings",`
    <section class="settings-section">
      <h3>Response settings</h3>
      <form id="settings-form">
        <label for="preset">Preset</label>
        <select id="preset">
          <option value="custom">Custom</option><option value="default">Default</option>
          <option value="short">Short answers</option><option value="creative">Creative</option>
        </select>
        <label for="temperature">Temperature</label>
        <input id="temperature" type="number" min="0" max="2" step="any" required>
        <label for="reply-budget">Output token limit</label>
        <input id="reply-budget" type="number" min="16" max="8192" step="1" required>
        <p class="dim">The token limit includes reasoning. Orbit checks the model’s context before generating.</p>
        <button class="primary" type="submit" data-action-lock>Apply settings</button>
        <p id="settings-feedback" role="status"></p>
      </form>
    </section>
    <section class="settings-section">
      <h3>Appearance</h3>
      <label for="theme">Theme</label>
      <select id="theme"><option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option></select>
    </section>`);
  const settings=confirmedSettings || presets.default;
  $("temperature").value=settings.temperature ?? 0;
  $("reply-budget").value=settings.max_tokens ?? 2048;
  const updatePreset=()=>{
    const match=Object.entries(presets).find(([,preset])=>preset.temperature===$("temperature").valueAsNumber &&
      preset.max_tokens===$("reply-budget").valueAsNumber);
    $("preset").value=match ? match[0] : "custom";
  };
  updatePreset();
  $("preset").onchange=()=>{
    const selected=presets[$("preset").value];
    if(selected){$("temperature").value=selected.temperature;$("reply-budget").value=selected.max_tokens;}
  };
  $("temperature").oninput=updatePreset;$("reply-budget").oninput=updatePreset;
  $("theme").value=getTheme();$("theme").onchange=event=>setTheme(event.target.value);
  $("settings-form").onsubmit=async event=>{
    event.preventDefault();
    const feedback=$("settings-feedback");
    if(await pushSettings({temperature:$("temperature").valueAsNumber,max_tokens:$("reply-budget").valueAsNumber})) {
      feedback.textContent="Settings applied.";
    }
  };
  syncControls();
}
function showToolSelection() {
  if (busy() || !Object.keys(toolChoices).length) return;
  const saved = confirmedSettings?.selected_tools || [];
  const selected = new Set(saved.length ? saved : Object.keys(toolChoices));
  const choices = Object.entries(toolChoices).map(([id,label]) => `
    <label class="tool-choice">
      <input type="checkbox" name="tool" data-action-lock value="${esc(id)}"${selected.has(id) ? " checked" : ""}>
      <span>${esc(label)}${id === "exec_shell_full_command" ? '<small>Run shell commands with file and network access.</small>' : ""}</span>
    </label>`).join("");
  openPanel("Choose tools", `
    <form id="tool-selection-form" class="tool-selection">
      <fieldset class="tool-choice-list">
        <legend class="sr-only">Enabled tools</legend>
        ${choices}
      </fieldset>
      <button class="primary" type="submit" data-action-lock>Use selected tools</button>
      <p id="settings-feedback" role="status"></p>
    </form>`);
  const form = $("tool-selection-form");
  form.onsubmit = async event => {
    event.preventDefault();
    const selectedTools = [...new FormData(event.currentTarget).getAll("tool")];
    if (!selectedTools.length) {
      $("settings-feedback").textContent = "Select at least one tool or choose Off.";
      return;
    }
    if (await pushSettings({tools:"custom", selected_tools:selectedTools}) &&
        $("tool-selection-form") === form) closePanel();
  };
  syncControls();
}
function setUploads(files) {
  uploads=files;
  const tray=$("attachments");
  tray.replaceChildren();
  for (const file of files) {
    const item=addNode("attachment",tray);
    item.title=file.path;
    const name=document.createElement("span");
    name.textContent=file.name;
    const button=document.createElement("button");
    button.className="attachment-remove";
    button.type="button";button.textContent="×";
    button.setAttribute("aria-label",`Remove ${file.name} from draft`);
    button.onclick=()=>setUploads(uploads.filter(item=>item.path!==file.path));
    item.append(name,button);
  }
  if (files.length) {
    const hint=addNode("attachment-help",tray);
    hint.id="attachment-help";
    hint.textContent="Enable Read workspace files to use the attached files.";
  }
  tray.classList.toggle("hidden",!files.length);
  syncControls();
}
async function attachFiles(files) {
  if (busy() || !documentTools() || !files.length) return;
  uploading=true;syncControls();
  const failures=[];
  try {
    const remaining=8-uploads.length;
    if (files.length>remaining) failures.push("Attach up to eight files per message.");
    for (const file of Array.from(files).slice(0,remaining)) {
      try {
        const attachment = await uploadLocalFile("/api/attachments", file);
        setUploads([...uploads,attachment]);
      } catch (error) {failures.push(`${file.name}: ${error.message}`);}
    }
  } finally {uploading=false;syncControls();}
  notice(failures.join(" "));
  els.prompt.focus();
}
function draftResearch() {
  if (busy() || !searchTools()) return;
  const existing=els.prompt.value.trim();
  const starter="Search the web for";
  if(existing.toLowerCase()===starter.toLowerCase()) els.prompt.value=starter+" ";
  else if(!existing.toLowerCase().startsWith(starter.toLowerCase()+" ")) {
    els.prompt.value=existing ? `${starter} ${existing} and cite the sources you read.` : starter+" ";
  }
  autoGrow();els.prompt.focus();
}
function addNode(cls,parent=els.transcript) {const node=document.createElement("div");node.className=cls;parent.appendChild(node);return node;}
function scrollDown(force=false) {if(force || nearBottom)els.transcript.scrollTop=els.transcript.scrollHeight;}
function clearTranscript() {
  resetInferenceProgress();
  $("topbar").appendChild($("inference-progress"));
  conversationEpoch++;
  committedMessages=[];
  els.transcript.querySelectorAll(".msg,.turn,.tool-event").forEach(node=>node.remove());
  els.hint.classList.remove("hidden");$("conversation-title").textContent="New chat";
}
function titleFrom(text) {$("conversation-title").textContent=text.length>52 ? text.slice(0,52)+"…":text;}
const attachmentHeader = "\n\nAttached workspace files (relative paths):\n";
function addUserMessage(text) {
  const bubble = addNode("msg user");
  const split = text.lastIndexOf(attachmentHeader);
  const paths = split < 0 ? [] : text.slice(split + attachmentHeader.length).split("\n");
  const valid = paths.length && paths.every(line => /^- attachments\/file-[a-z0-9_]+\/[^/\r\n]+$/i.test(line));
  bubble.textContent = valid ? text.slice(0, split) : text;
  if (valid) {
    const files = addNode("message-files", bubble);
    for (const line of paths) {
      const path = line.slice(2);
      const name = path.split("/").pop();
      const button = document.createElement("button");
      button.type = "button";
      button.className = "message-file";
      button.textContent = name;
      button.title = path;
      button.setAttribute("aria-label", `Copy path for ${name}`);
      button.onclick = async () => {
        try {
          await navigator.clipboard.writeText(path);
          notice("Workspace path copied.");
        } catch {
          notice(path);
        }
      };
      files.appendChild(button);
    }
  }
  if (!els.hint.classList.contains("hidden")) titleFrom(valid ? text.slice(0, split) : text);
}
function renderSearchResults(turn, results) {
  if (!Array.isArray(results) || !results.length) return;
  let panel = turn.querySelector(".web-search-results");
  const list = panel?.querySelector("ul") || document.createElement("ul");
  const seen = new Set(Array.from(list.querySelectorAll("a"),link=>link.href));
  for (const result of results) {
    if (seen.size === 8) break;
    if (typeof result?.url !== "string" || typeof result.title !== "string") continue;
    let url;
    try { url = new URL(result.url); } catch { continue; }
    if (!["http:","https:"].includes(url.protocol) || url.username || url.password || seen.has(url.href)) continue;
    const item = document.createElement("li"), link = document.createElement("a"), site=document.createElement("span");
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = result.title;
    site.className="source-host";site.textContent=url.hostname;
    item.append(link,site);
    list.appendChild(item);
    seen.add(url.href);
  }
  if (!list.children.length) return;
  if (!panel) {
    panel = document.createElement("details");
    panel.className = "web-search-results tool-event";
    panel.open = true;
    const heading = document.createElement("summary");
    heading.textContent = "Web search results";
    panel.appendChild(heading);
    turn.appendChild(panel);
  }
  if(!list.parentElement)panel.appendChild(list);
}
function renderToolEvent(turn, event) {
  let log=turn.querySelector(".tool-log");
  if(!log) {
    log=document.createElement("details");
    log.className="tool-log";
    const summary=document.createElement("summary");
    summary.textContent="Tool activity";
    log.appendChild(summary);turn.appendChild(log);
  }
  addNode("tool-event",log).textContent=event.text;
}
function renderHistory(messages,session) {
  clearTranscript();
  if (session) metricsSession=session.name || null;
  for(const message of messages) {
    if(message.role === "user") addUserMessage(message.content);
    else {const turn=addNode("turn");const bubble=addNode("msg model",turn);bubble.innerHTML=window.renderMarkdown(message.content, message.metrics?.source_links);renderSearchResults(turn,message.metrics?.search_results);addCopy(turn,message.content,message.metrics ? formatAnswerMetrics(message.metrics) : restoredAnswerMetrics(message.content) || "Metrics unavailable for this earlier answer");}
    committedMessages.push({role:message.role,content:message.content});
    els.hint.classList.add("hidden");
  }
  scrollDown(true);
}
function addThought(text,turn) {
  let block=turn.querySelector(".thought");
  if(!block) {
    block=document.createElement("div");block.className="thought";
    block.innerHTML='<button class="thought-toggle" aria-expanded="false">Model reasoning</button><div class="thought-body"></div>';
    turn.insertBefore(block,turn.firstChild);
    block.querySelector("button").onclick=()=>{const open=block.querySelector(".thought-body").classList.toggle("open");block.querySelector("button").setAttribute("aria-expanded",String(open));};
  }
  block.querySelector(".thought-body").textContent+=text;
  scrollDown();
}
const answerMetricsKey="orbit.answerMetrics.v1";
function readAnswerMetrics() {
  try {const records=JSON.parse(localStorage.getItem(answerMetricsKey)||"[]");return Array.isArray(records)?records:[];} catch {return [];}
}
function forgetAnswerMetrics() {
  try {localStorage.setItem(answerMetricsKey,JSON.stringify(readAnswerMetrics().filter(r=>{
    try {return JSON.parse(r.key)[0]!==metricsWorkdir;} catch {return false;}
  })));} catch { /* Storage is optional. */ }
}
function metricsIdentity(messages,session) {
  return JSON.stringify([metricsWorkdir,session,messages.filter(m=>m.role === "user").length]);
}
function restoredAnswerMetrics(content) {
  if (!metricsSession) return "";
  const key=metricsIdentity(committedMessages,metricsSession);
  const user=committedMessages.findLast(m=>m.role === "user")?.content || "";
  const found=readAnswerMetrics().find(r=>r?.key===key && r.content===content && r.user===user);
  return typeof found?.summary === "string" ? found.summary : "";
}
function rememberAnswerMetrics(messages,session,content,summary) {
  if (!session || content.length>64000) return;
  try {
    const key=metricsIdentity(messages,session);
    const records=readAnswerMetrics().filter(r=>r?.key!==key);
    records.push({key,content,user:messages.findLast(m=>m.role === "user")?.content || "",summary});
    while (records.length>200 || JSON.stringify(records).length>1000000) records.shift();
    localStorage.setItem(answerMetricsKey,JSON.stringify(records));
  } catch { /* Browser storage may be unavailable; live metrics still display. */ }
}
function formatAnswerMetrics(event) {
  const u=event.usage || {},parts=[];
  if (Number.isFinite(u.prompt_tokens)) parts.push(`${u.prompt_tokens.toLocaleString()} in`);
  if (Number.isFinite(u.completion_tokens)) parts.push(`${u.completion_tokens.toLocaleString()} out`);
  if (Number.isFinite(u.generation_tokens_per_second)) parts.push(`${u.generation_tokens_per_second.toFixed(1)} tok/s`);
  if (Number.isFinite(u.cached_tokens)) parts.push(`${u.cached_tokens.toLocaleString()} cached`);
  if (Number.isFinite(event.elapsed)) parts.push(`${event.elapsed}s`);
  if (event.finish_reason === "length") parts.push("Output limit reached");
  return parts.join(" · ");
}
function addCopy(turn,content,metrics="") {
  const row=addNode("metrics-row",turn);const summary=document.createElement("span");summary.textContent=metrics;row.appendChild(summary);
  const copyIcon='<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/></svg>';
  const copiedIcon='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 4 4L19 6"/></svg>';
  const button=document.createElement("button");button.className="copy-btn";
  const showCopied=copied=>{button.innerHTML=copied?copiedIcon:copyIcon;button.title=copied?"Copied":"Copy answer";button.setAttribute("aria-label",copied?"Answer copied":"Copy answer to clipboard");};
  showCopied(false);row.appendChild(button);
  button.disabled = !content.trim();
  let copiedTimer;
  button.onclick=async()=>{try{await navigator.clipboard.writeText(content);clearTimeout(copiedTimer);showCopied(true);copiedTimer=setTimeout(()=>showCopied(false),1500);}catch{notice("Clipboard unavailable. Select the answer text to copy it.");}};
}
function resetInferenceProgress() {
  $("inference-progress").classList.add("hidden");
  for (const phase of ["prefill", "generation"]) {
    $(`${phase}-progress-row`).classList.add("hidden");
    const bar=$(`${phase}-progress`);bar.max=100;bar.value=0;
    $(`${phase}-progress-detail`).textContent="";
  }
  els.progress.textContent="";els.rate.textContent="";
}
function showInferenceProgress(p) {
  const phase=p.phase === "decode" ? "generation" : p.phase;
  if (phase !== "prefill" && phase !== "generation") return;
  $("inference-progress").classList.remove("hidden");
  $(`${phase}-progress-row`).classList.remove("hidden");
  const current=Number.isFinite(p.current) ? Math.max(0,p.current) : 0;
  const total=Number.isFinite(p.total) && p.total > 0 ? p.total : null;
  const other=phase === "prefill" ? "generation" : "prefill";
  $(`${other}-progress-row`).classList.add("hidden");
  if (total !== null && current >= total) {
    $(`${phase}-progress-row`).classList.add("hidden");
    $("inference-progress").classList.add("hidden");
    return;
  }
  const bar=$(`${phase}-progress`);
  if (total !== null) {bar.max=total;bar.value=Math.min(current,total);}
  else bar.removeAttribute("value");
  const count=total !== null ? `${current.toLocaleString()} / ${total.toLocaleString()}` : current.toLocaleString();
  const percent=total !== null ? `${Math.min(100,Math.floor(current/total*100))}%` : "";
  const cached=phase === "prefill" && p.cached_tokens > 0 ? ` · ${p.cached_tokens.toLocaleString()} cached` : "";
  $(`${phase}-progress-detail`).textContent=`${count} tokens${percent ? ` · ${percent}` : ""}${cached}`;
  els.phase.textContent=phaseLabel(phase);
  els.progress.textContent=total !== null ? `${current} / ${total}` : `${current} tokens`;
  els.rate.textContent=p.tokens_per_second ? `${p.tokens_per_second.toFixed(1)} tok/s` : "";
}
function autoGrow() {els.prompt.style.height="auto";els.prompt.style.height=Math.min(els.prompt.scrollHeight,innerHeight*.24)+"px";syncControls();}
function scriptApprovalCard(turn, event) {
  const card=addNode("script-approval",turn);
  const heading=document.createElement("strong");heading.textContent="Review script before running";
  const target=document.createElement("div");target.textContent=`${event.interpreter} · ${event.path}`;
  const digest=document.createElement("code");digest.textContent=`SHA-256 ${event.sha256}`;
  const script=document.createElement("pre");script.textContent=event.content;
  const controls=document.createElement("div");controls.className="script-approval-actions";
  const message=document.createElement("span");message.setAttribute("role","status");
  for(const [label,approve] of [["Run verified script",true],["Decline",false]]) {
    const button=document.createElement("button");button.type="button";button.textContent=label;
    button.addEventListener("click",async()=>{
      for(const action of controls.querySelectorAll("button"))action.disabled=true;
      try {await api("/api/script-decision",{id:event.id,sha256:event.sha256,approve});}
      catch(error) {
        message.textContent=error.message;
        for(const action of controls.querySelectorAll("button"))action.disabled=false;
      }
    });
    controls.append(button);
  }
  card.append(heading,target,digest,script,controls,message);
  els.phase.textContent="Waiting for script approval…";
  return card;
}
async function send() {
  const draft=els.prompt.value.trim();
  if(!draft || busy() || !connected || (uploads.length && !documentTools()))return;
  const attachments=uploads;
  const text=attachments.length ? draft + attachmentHeader + attachments.map(file=>`- ${file.path}`).join("\n") : draft;
  conversationEpoch++;
  resetInferenceProgress();
  addUserMessage(text);
  els.hint.classList.add("hidden");notice("");
  els.prompt.value="";generating=true;localBusy=true;setUploads([]);autoGrow();scrollDown(true);els.phase.textContent="Thinking…";
  const turn=addNode("turn"),bubble=addNode("msg model",turn);bubble.innerHTML='<span class="cursor"></span>';
  turn.insertBefore($("inference-progress"),bubble);
  const turnHistory=[...committedMessages,{role:"user",content:text}];
  const turnUsage={prompt_tokens:0,completion_tokens:0,cached_tokens:0};
  let streamed="",terminal=false,accepted=false,savedSession=null,sawUsage=false,scriptApproval=null;
  try {
    const res=await fetch("/api/chat",{method:"POST",headers:{...GUI_HEADER,"Content-Type":"application/json"},body:JSON.stringify({prompt:text})});
    if(!res.ok || !res.body){const data=await res.json().catch(()=>({}));throw new Error(data.error || `Request failed (${res.status})`);}
    const reader=res.body.getReader(),decoder=new TextDecoder();let buffer="";
    for(;;) {
      const {value,done}=await reader.read();if(done)break;
      buffer+=decoder.decode(value,{stream:true});let sep;
      while((sep=buffer.indexOf("\n\n"))>=0) {
        const frame=buffer.slice(0,sep);buffer=buffer.slice(sep+2);
        if(!frame.startsWith("data: "))continue;
        const event=JSON.parse(frame.slice(6));
        switch(event.type) {
          case "delta":streamed+=event.text;bubble.innerHTML=window.renderMarkdown(streamed)+'<span class="cursor"></span>';break;
          case "reasoning":addThought(event.text,turn);break;
          case "phase":resetInferenceProgress();els.phase.textContent=phaseLabel(event.phase);break;
          case "progress":showInferenceProgress(event.progress);break;
          case "script_approval":scriptApproval?.remove();scriptApproval=scriptApprovalCard(turn,event);break;
          case "script_approval_closed":scriptApproval?.remove();scriptApproval=null;break;
          case "tool_call":case "tool_result":{
            if (event.search_results?.length) {
              renderSearchResults(turn,event.search_results);
            } else {
              renderToolEvent(turn,event);
            }
            break;
          }
          case "step":{
            resetInferenceProgress();
            for (const key of Object.keys(turnUsage)) if (Number.isFinite(event.step?.[key])) {turnUsage[key]+=event.step[key];sawUsage=true;}
            break;
          }
          case "saved":savedSession=event.session?.name || null;break;
          case "done":{
            terminal=true;accepted=true;
            if(event.reasoning && !turn.querySelector(".thought"))addThought(event.reasoning,turn);
            if (event.content?.trim()) {
              bubble.innerHTML=window.renderMarkdown(event.content, event.source_links);
            } else {
              bubble.className="msg notice";
              bubble.textContent=event.finish_reason === "length"
                ? "The model reached its output limit before producing an answer. Any tool results are shown above."
                : "Orbit returned no visible answer. Any tool results are shown above.";
            }
            const metrics=formatAnswerMetrics({...event,usage:sawUsage?{...event.usage,...turnUsage}:event.usage});
            addCopy(turn,event.content || "",metrics);
            if (event.content?.trim()) {
              rememberAnswerMetrics(turnHistory,savedSession || metricsSession,event.content,metrics);
              committedMessages=[...turnHistory,{role:"assistant",content:event.content}];
            }
            if(event.finish_reason === "length")notice("The response reached its output limit. Ask Orbit to continue if needed.");
            break;
          }
          case "aborted":terminal=true;bubble.textContent="Response stopped. This turn was not saved to the conversation.";bubble.className="msg notice";break;
          case "notice":terminal=true;bubble.textContent=event.text;bubble.className="msg notice";break;
          case "error":terminal=true;bubble.textContent=event.message;bubble.className="msg error";break;
        }
        scrollDown();
      }
    }
    if(!terminal)throw new Error("Connection interrupted before the response completed. Refresh to restore the saved conversation.");
  } catch(error) {bubble.textContent=error.message;bubble.className="msg error";}
  finally {
    scriptApproval?.remove();generating=false;localBusy=false;remoteBusy=false;resetInferenceProgress();
    if(!accepted && attachments.length && !els.prompt.value) {els.prompt.value=draft;setUploads(attachments);autoGrow();}
    await refreshStatus();syncControls();scrollDown();els.prompt.focus();
  }
}
function phaseLabel(phase) {return ({route_kind:"Choosing an action…",route:"Choosing an action…",prefill:"Reading context…",decode:"Writing…",generation:"Writing…",chat:"Thinking…",tool_call:"Preparing a tool…",script_execution:"Running verified script…",final_from_tool:"Preparing the answer…",chat_final:"Preparing the answer…",analysis:"Analysing…"})[phase] || "Working…";}
async function compact(type) {
  if(busy())return;
  els.compactMenu.classList.add("hidden");els.compactBtn.setAttribute("aria-expanded","false");localBusy=true;syncControls();els.phase.textContent="Compacting context…";
  try{const data=await api("/api/compact",{type});notice(`Context compacted: ${(data.saved_tokens || 0).toLocaleString()} tokens freed.`);const history=await api("/api/history");renderHistory(history.messages,history.session);}
  catch(error){notice(error.message);}finally{localBusy=false;await refreshStatus();}
}
els.send.onclick=send;
els.prompt.oninput=autoGrow;
els.prompt.onkeydown=event=>{if(event.key === "Enter" && !event.shiftKey && !event.isComposing){event.preventDefault();send();}};
els.tools.onchange=()=>{
  if (els.tools.value === "custom") {
    els.tools.value = confirmedSettings?.tools || "on";
    showToolSelection();
  } else {
    void pushSettings();
  }
};
$("configure-tools").onclick=showToolSelection;
els.think.onchange=()=>pushSettings();
$("disconnect-btn").onclick=async()=>{
  if (busy() || !canDisconnect) return;
  switching=true;disconnecting=true;syncControls();notice("Unloading the model…");
  try {
    await api("/api/disconnect",{});
    connected=false;canDisconnect=false;
    notice("Model unloaded. Memory released. Choose a model from Models to reconnect.");
  } catch (error) {notice(error.message);}
  finally {switching=false;disconnecting=false;await refreshStatus();syncControls();}
};
$("models-btn").onclick=showModels;$("sessions-btn").onclick=showSessions;
$("lab-btn").onclick=event=>{
  if(event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  navigateWorkspace("/lab");
};
$("header-model").onclick=showModels;$("welcome-model").onclick=showModels;$("settings-btn").onclick=showSettings;
$("research-action").onclick=$("web-btn").onclick=draftResearch;
$("document-action").onclick=$("attach-btn").onclick=()=>{
  if (!busy() && documentTools()) $("file-input").click();
};
$("file-input").onchange=event=>{void attachFiles(Array.from(event.target.files));event.target.value="";};
const composerCard=document.querySelector(".composer-card");
composerCard.ondragover=event=>{
  if(!event.dataTransfer.types.includes("Files"))return;
  event.preventDefault();
  const available = !busy() && documentTools();
  event.dataTransfer.dropEffect=available?"copy":"none";
  composerCard.classList.toggle("drop-target",available);
};
composerCard.ondragleave=event=>{if(!composerCard.contains(event.relatedTarget))composerCard.classList.remove("drop-target");};
composerCard.ondrop=event=>{
  if(!event.dataTransfer.types.includes("Files"))return;
  event.preventDefault();composerCard.classList.remove("drop-target");void attachFiles(event.dataTransfer.files);
};
$("panel-close").onclick=closePanel;els.backdrop.onclick=closePanel;
els.reset.onclick = () => sessionAction(async () => {
  await api("/api/session/new", {});
  setUploads([]);clearTranscript(); notice(""); els.prompt.focus();
});
els.stop.onclick=async()=>{if(!generating)return;els.phase.textContent="Stopping…";try{await api("/api/abort",{});}catch(error){notice(error.message);}};
els.compactBtn.onclick=()=>{if(!busy())els.compactBtn.setAttribute("aria-expanded",String(!els.compactMenu.classList.toggle("hidden")));};
$("compact-tools").onclick=()=>compact("tools");$("compact-memory").onclick=()=>compact("memory");
els.transcript.onscroll=()=>{nearBottom=els.transcript.scrollHeight-els.transcript.scrollTop-els.transcript.clientHeight<100;};
document.querySelectorAll("[data-prompt]").forEach(button=>button.onclick=()=>{els.prompt.value=button.dataset.prompt;autoGrow();els.prompt.focus();});
document.addEventListener("keydown",event=>{
  if(labPage || els.panel.classList.contains("hidden"))return;
  if(event.key === "Escape"){closePanel();return;}
  if(event.key === "Tab") {
    const items=Array.from(els.panel.querySelectorAll("button:not(:disabled),a[href],input:not(:disabled),textarea:not(:disabled),select:not(:disabled)")).filter(el=>el.getClientRects().length);
    if(!items.length)return;
    if(event.shiftKey && document.activeElement === items[0]){event.preventDefault();items.at(-1).focus();}
    else if(!event.shiftKey && document.activeElement === items.at(-1)){event.preventDefault();items[0].focus();}
  }
});
function showWorkspaceRoute() {
  labPage = location.pathname === "/lab";
  document.body.classList.toggle("lab-page", labPage);
  document.title = labPage ? "Orbit · LAB" : "Orbit · Workspace";
  const skip = document.querySelector(".skip-link");
  skip.href = labPage ? "#panel-content" : "#prompt";
  skip.textContent = labPage ? "Skip to LAB" : "Skip to message";
  els.panel.setAttribute("role", labPage ? "main" : "dialog");
  if (labPage) {
    els.panel.removeAttribute("aria-modal");
    $("panel-title").setAttribute("aria-level", "1");
    void showLab();
  } else {
    els.panel.setAttribute("aria-modal", "true");
    $("panel-title").removeAttribute("aria-level");
    $("panel-close").textContent = "×";
    $("panel-close").setAttribute("aria-label", "Close panel");
    closePanel();
  }
}
function navigateWorkspace(path) {
  history.pushState(null, "", path);
  showWorkspaceRoute();
  void refreshStatus();
}
window.addEventListener("popstate", () => { if (labPage !== (location.pathname === "/lab")) showWorkspaceRoute(); });
async function init(){
  setTheme(getTheme());
  if (labPage) showWorkspaceRoute();
  await refreshStatus();syncControls();
  setInterval(() => { if(labPage && labMonitor?.root.isConnected) void labMonitor.poll(); }, 1200);
}
init();setInterval(refreshStatus,5000);
