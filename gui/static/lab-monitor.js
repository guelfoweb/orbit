"use strict";

const LAB_STEPS = [
  ["extract", "Extract direction"], ["baseline", "Baseline"], ["trial1", "First scale"],
  ["trial2", "Second scale"], ["review", "Judge answers"], ["restore", "Restore model"],
];

class OrbitLabMonitor {
  constructor(root, api) {
    this.root = root;
    this.api = api;
    this.trace = null;
    this.liveBank = null;
    this.selectedBank = null;
    this.visibleBank = null;
    this.stage = null;
    root.innerHTML = `
      <section class="lab-run-card" aria-label="Live run">
        <div class="lab-card-heading"><h3>Live run</h3><span data-lab="elapsed" class="dim"></span></div>
        <ol class="lab-timeline" data-lab="steps"></ol>
        <p data-lab="activity" class="lab-activity" role="status">Ready to start an experiment.</p>
        <progress data-lab="progress" aria-label="Current phase progress" hidden></progress>
        <p data-lab="count" class="dim" hidden></p>
      </section>
      <section class="lab-run-card" aria-label="Direction map">
        <div class="lab-card-heading"><h3>Direction map</h3><span data-lab="shape" class="dim"></span></div>
        <p data-lab="empty" class="dim">The layer map appears when direction extraction finishes.</p>
        <div data-lab="map" hidden>
          <div class="lab-stages" data-lab="stages" aria-label="Stages in execution order"></div>
          <div class="lab-map-details">
            <div class="lab-projection">
              <h4 data-lab="stage-title"></h4>
              <label class="lab-follow"><input data-lab="follow" type="checkbox" checked> Follow the active scale</label>
              <label class="lab-scale">Preview scale <input data-lab="scale" type="range" min="-2" max="2" step="0.05" value="0"><output data-lab="scale-value"></output></label>
              <p data-lab="scale-source" class="dim"></p>
              <p data-lab="projection" class="lab-projection-value"></p>
              <p class="dim">At 100% the directional component is unchanged. At 0% it is removed. Negative values reverse it.</p>
            </div>
            <div class="lab-hidden-chart">
              <table>
                <thead><tr><th scope="col">Hidden index</th><th scope="col">Bank coefficient</th><th scope="col">Change per unit projection</th></tr></thead>
                <tbody data-lab="coefficients"></tbody>
              </table>
              <p class="dim">The eight strongest coefficients of this stage. Orbit multiplies the indicated change by each token’s projection onto the direction.</p>
            </div>
          </div>
        </div>
      </section>`;
    this.nodes = Object.fromEntries([...root.querySelectorAll("[data-lab]")].map(node => [node.dataset.lab, node]));
    this.nodes.scale.oninput = () => {
      this.nodes.follow.checked = false;
      this.renderStage();
    };
    this.nodes.follow.onchange = () => this.renderStage();
    this.renderTimeline();
  }

  async poll() {
    if (this.polling) return;
    this.polling = true;
    try {
      const {trace} = await this.api(`/api/lab/progress?bank=${encodeURIComponent(this.bankId || "")}`);
      if (!this.root.isConnected) return;
      if (trace?.id !== this.trace?.id) {
        this.liveBank = null;
        this.bankId = null;
      }
      this.trace = trace;
      if (trace?.inspection) {
        this.liveBank = trace.inspection;
        this.bankId = trace.id;
      }
      this.renderTimeline();
      this.renderBank();
    } catch {
      this.nodes.activity.textContent = "Waiting for Orbit to reconnect…";
    } finally {
      this.polling = false;
    }
  }

  setSelectedBank(bank) {
    this.selectedBank = bank;
    this.renderBank();
  }

  renderTimeline() {
    const {steps, activity, count, elapsed, progress} = this.nodes;
    const trace = this.trace;
    const step = trace?.step ?? "idle";
    if (this.lastStep !== step) {
      this.lastStep = step;
      const active = LAB_STEPS.findIndex(([id]) => id === step);
      steps.replaceChildren(...LAB_STEPS.map(([id, title], index) => {
        const item = document.createElement("li");
        item.textContent = title;
        if (id === step) item.setAttribute("aria-current", "step");
        if (step === "done" || index < active) item.dataset.completed = "true";
        return item;
      }));
    }
    elapsed.textContent = trace ? `${trace.elapsed.toFixed(1)} s elapsed` : "";
    const label = step === "done" ? "Comparison complete" : step === "failed" ? "Comparison stopped" :
      trace?.activity === "connecting" ? "Loading model configuration" : trace?.activity === "normalizing" ? "Finishing direction extraction" :
      trace?.activity === "capturing" ? "Reading paired examples" : step === "extract" ? "Loading extractor" :
      trace?.progress?.phase === "prefill" ? "Reading context" : trace?.progress?.phase === "generation" ? "Generating tokens" :
      trace ? "Waiting for model output" : "Ready to start an experiment.";
    if (activity.textContent !== label) activity.textContent = label;
    const measured = trace?.progress;
    const running = Boolean(trace && !["done", "failed"].includes(trace.step));
    progress.hidden = !running;
    count.hidden = !measured?.total;
    if (measured?.total > 0) {
      progress.max = measured.total;
      progress.value = measured.current;
      const unit = measured.phase === "pairs" ? "pairs" : "tokens";
      const rate = measured.tokens_per_second > 0 ? ` · ${measured.tokens_per_second.toFixed(1)} tok/s` : "";
      count.textContent = `${measured.current.toLocaleString()} / ${measured.total.toLocaleString()} ${unit}${rate}`;
    } else {
      progress.removeAttribute("value");
    }
  }

  renderBank() {
    const inFlight = this.trace && !["done", "failed"].includes(this.trace.step);
    const bank = inFlight ? this.liveBank : this.selectedBank || this.liveBank;
    const {empty, map, shape, stages} = this.nodes;
    empty.hidden = Boolean(bank);
    map.hidden = !bank;
    shape.textContent = bank ? `${bank.stages.length} stages · ${bank.hidden_width.toLocaleString()} hidden dimensions` : "";
    if (!bank) {
      this.visibleBank = null;
      return;
    }
    if (this.visibleBank !== bank) {
      if (this.visibleBank?.sha256 !== bank.sha256 && this.nodes.follow.checked) this.nodes.scale.value = "0";
      this.visibleBank = bank;
      const order = bank.execution_order?.length ? bank.execution_order : bank.stages;
      this.stages = new Map(bank.stages.map(stage => [stage.index, {...stage}]));
      this.stage = order.some(item => item.index === this.stage) ? this.stage : order[0].index;
      stages.replaceChildren(...order.map(item => {
        const stage = this.stages.get(item.index);
        Object.assign(stage, item);
        const button = document.createElement("button");
        button.type = "button";
        button.dataset.stage = String(item.index);
        if (item.pass) button.dataset.loopPass = String(item.pass);
        const number = document.createElement("strong");
        number.textContent = String(item.index);
        const layer = document.createElement("small");
        layer.textContent = item.layer === undefined ? "Stage" : `Layer ${item.layer}`;
        button.append(number, layer);
        button.setAttribute("aria-label", this.stageLabel(stage));
        button.title = this.stageLabel(stage);
        button.onclick = () => { this.stage = item.index; this.renderStage(); };
        return button;
      }));
    }
    this.renderStage();
  }

  stageLabel(stage) {
    const layer = stage.layer === undefined ? "" : ` · Layer ${stage.layer}`;
    const pass = stage.pass ? ` · Pass ${stage.pass}` : "";
    return `Stage ${stage.index}${layer}${pass}`;
  }

  renderStage() {
    const stage = this.stages?.get(this.stage);
    if (!stage) return;
    const {follow, scale, projection, coefficients, stages} = this.nodes;
    const sameBank = this.visibleBank?.sha256 === this.liveBank?.sha256;
    const liveScale = sameBank && this.trace?.activity === "running" ? this.trace.scale : null;
    const suggested = sameBank && this.trace?.step === "done" ? this.trace.suggested_scale : null;
    let scaleSource = "Manual preview";
    if (follow.checked && Number.isFinite(liveScale)) {
      scale.value = liveScale;
      scaleSource = "Following the scale used by the current step";
    } else if (follow.checked && Number.isFinite(suggested)) {
      scale.value = suggested;
      scaleSource = "Previewing the suggested scale";
    }
    if (this.nodes["scale-source"].textContent !== scaleSource) this.nodes["scale-source"].textContent = scaleSource;
    const selected = Number(scale.value);
    if (this.lastStage === stage && this.lastScale === selected) return;
    this.lastStage = stage;
    this.lastScale = selected;
    const multiplier = Math.round((1 - selected) * 100);
    this.nodes["scale-value"].value = selected.toFixed(2);
    this.nodes["stage-title"].textContent = this.stageLabel(stage);
    projection.textContent = `${multiplier}% of the original projection`;
    stages.querySelectorAll("button").forEach(button => button.setAttribute("aria-pressed", String(Number(button.dataset.stage) === stage.index)));
    const peak = Math.abs(stage.top[0]?.coefficient || 1);
    coefficients.replaceChildren(...stage.top.map(({hidden, coefficient}) => {
      const row = document.createElement("tr");
      const index = document.createElement("th");
      index.scope = "row";
      index.textContent = String(hidden);
      const original = document.createElement("td");
      original.textContent = coefficient.toFixed(6);
      const changed = document.createElement("td");
      const delta = -selected * coefficient;
      const value = document.createElement("span");
      value.textContent = delta.toFixed(6);
      const track = document.createElement("div");
      track.className = "lab-coefficient-track";
      track.setAttribute("aria-hidden", "true");
      const bar = document.createElement("span");
      bar.dataset.sign = delta < 0 ? "negative" : "positive";
      bar.style.width = `${Math.abs(delta) / (4 * peak) * 100}%`;
      track.append(bar);
      changed.append(value, track);
      row.append(index, original, changed);
      return row;
    }));
  }
}
