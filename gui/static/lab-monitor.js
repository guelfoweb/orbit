"use strict";

const formatLabScale = scale => {
  const magnitude = Number(Math.abs(scale).toPrecision(9));
  return scale < 0 ? `−${magnitude}` : scale > 0 ? `+${magnitude}` : "0";
};

class OrbitLabMonitor {
  constructor(root, api) {
    this.root = root;
    this.api = api;
    this.trace = null;
    this.liveBank = null;
    this.sample = null;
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
        <p data-lab="empty" class="dim">Select Evaluate scales to extract a direction. The map appears when extraction finishes.</p>
        <div data-lab="map" hidden>
          <div class="lab-measurement-key" data-lab="measurement-key" hidden>
            <p data-lab="measurement-status" class="dim"></p>
            <p class="dim"><span class="lab-before-key">Before</span><span class="lab-after-key">After</span> Signal along the direction. Each bar starts at zero.</p>
            <p data-lab="measurement-range" class="dim"></p>
          </div>
          <div class="lab-stages" data-lab="stages" aria-label="Stages in execution order"></div>
          <section class="lab-activation-details lab-activation-history" data-lab="activation-history" hidden aria-label="Activation history"></section>
          <section class="lab-activation-details" data-lab="activation-details" hidden aria-label="Measured activations">
            <h4>Measured activations <span data-lab="measured-stage"></span></h4>
            <div class="lab-hidden-chart">
              <table>
                <thead><tr><th scope="col">Measurement</th><th scope="col">Before steering</th><th scope="col">After steering</th></tr></thead>
                <tbody data-lab="measured-values"></tbody>
              </table>
            </div>
          </section>
          <div class="lab-map-details">
            <div class="lab-projection">
              <h4 data-lab="stage-title"></h4>
              <label class="lab-follow"><input data-lab="follow" type="checkbox" checked> Follow the active scale</label>
              <label class="lab-scale">Preview scale <input data-lab="scale" type="range" min="-2" max="2" step="any" value="0"><output data-lab="scale-value"></output></label>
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
    this.historyChart = new OrbitActivationHistory(this.nodes["activation-history"]);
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
      const query = new URLSearchParams({bank: this.bankId || "", sample: this.sample?.id || ""});
      if (this.stage !== null) {
        query.set("stage", String(this.stage));
        if (this.history?.stage === this.stage) {
          query.set("run", this.history.run);
          query.set("cursor", String(this.history.end));
        }
      }
      const {trace} = await this.api(`/api/lab/progress?${query}`);
      if (!this.root.isConnected) return;
      if (trace?.id !== this.trace?.id) {
        this.liveBank = null;
        this.bankId = null;
        this.sample = null;
        this.history = null;
      }
      this.trace = trace;
      if (trace?.inspection) {
        this.liveBank = trace.inspection;
        this.bankId = trace.id;
      }
      if (trace?.activations) this.sample = trace.activations;
      const delta = trace?.history;
      if (delta && delta.stage === this.stage) {
        const kept = this.history;
        const append = kept?.stage === delta.stage && kept.run === trace.id && kept.end === delta.start;
        if (!append || kept.oldest !== delta.oldest || delta.samples.length) {
          const previous = append ? kept.samples.slice(delta.oldest - kept.oldest) : [];
          this.history = {run: trace.id, stage: delta.stage, end: delta.end, oldest: delta.oldest,
                          samples: [...previous, ...delta.samples]};
        }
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
    if (this.lastStep !== step || this.lastRun !== trace?.id) {
      this.lastStep = step;
      this.lastRun = trace?.id;
      const phases = trace ? [
        ["extract", "Extract direction"], ["baseline", "Baseline"],
        ...trace.scales.map((scale, index) => [`trial${index + 1}`, `Scale ${formatLabScale(scale)}`]),
        ["review", "Judge answers"], ["restore", "Restore model"],
      ] : [];
      const active = phases.findIndex(([id]) => id === step);
      steps.replaceChildren(...phases.map(([id, title], index) => {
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
        const measurements = document.createElement("span");
        measurements.className = "lab-stage-activations";
        measurements.setAttribute("aria-hidden", "true");
        measurements.hidden = true;
        button.append(number, layer, measurements);
        button.setAttribute("aria-label", this.stageLabel(stage));
        button.title = this.stageLabel(stage);
        button.onclick = () => {
          this.stage = item.index;
          this.renderStage();
          this.renderMeasurements();
          void this.poll();
        };
        stage.measurements = measurements;
        return button;
      }));
    }
    this.renderStage();
    this.renderMeasurements();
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
    this.nodes["scale-value"].value = formatLabScale(selected);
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

  renderMeasurements() {
    const sample = this.visibleBank?.sha256 === this.liveBank?.sha256 ? this.sample : null;
    const history = sample && this.history?.stage === this.stage ? this.history : null;
    this.historyChart.update(history, history ? this.stageLabel(this.stages.get(this.stage)) : "");
    this.nodes["measurement-key"].hidden = !sample;
    this.nodes["activation-details"].hidden = !sample;
    if (this.drawnSample !== sample || this.drawnBank !== this.visibleBank) {
      this.drawnSample = sample;
      this.drawnBank = this.visibleBank;
      const peak = sample ? Math.max(...sample.stages.map(([before, after]) => Math.max(Math.abs(before), Math.abs(after)))) || 1 : 1;
      this.nodes["measurement-range"].textContent = sample ? `Chart range for this sample: ±${peak.toPrecision(4)}` : "";
      for (const [index, stage] of this.stages) {
        stage.measurements.hidden = !sample;
        stage.measurements.replaceChildren();
        if (!sample) continue;
        for (const [kind, value] of [["before", sample.stages[index][0]], ["after", sample.stages[index][1]]]) {
          const track = document.createElement("span");
          track.className = "lab-stage-track";
          const bar = document.createElement("span");
          bar.dataset.series = kind;
          bar.dataset.sign = value < 0 ? "negative" : "positive";
          bar.style.width = `${Math.abs(value) / peak * 50}%`;
          track.append(bar);
          stage.measurements.append(track);
        }
      }
    }
    if (!sample) return;
    const live = this.trace?.activity === "running" && this.trace.step === sample.step;
    const status = `${live ? "Live sample" : "Last sample"} · token ${sample.token} · scale ${sample.scale}`;
    if (this.nodes["measurement-status"].textContent !== status) this.nodes["measurement-status"].textContent = status;
    const row = sample.stages[this.stage];
    if (this.measuredStage === row) return;
    this.measuredStage = row;
    this.nodes["measured-stage"].textContent = `· ${this.stageLabel(this.stages.get(this.stage))}`;
    const values = [["Directional projection", row[0], row[1]], ["Activation RMS", row[2], row[3]]];
    for (let offset = 4; offset < row.length; offset += 3) {
      values.push([`Hidden ${row[offset]}`, row[offset + 1], row[offset + 2]]);
    }
    this.nodes["measured-values"].replaceChildren(...values.map(([label, before, after]) => {
      const line = document.createElement("tr");
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = label;
      const left = document.createElement("td");
      left.textContent = before.toPrecision(6);
      const right = document.createElement("td");
      right.textContent = after.toPrecision(6);
      line.append(name, left, right);
      return line;
    }));
  }
}
