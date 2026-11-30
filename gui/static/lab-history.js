"use strict";

class OrbitActivationHistory {
  constructor(root) {
    this.root = root;
    root.innerHTML = `
      <h4>Activation history <span data-history="stage"></span></h4>
      <div class="lab-controls">
        <label>Trial <select data-history="trial"></select></label>
        <label>Measurement <select data-history="metric"></select></label>
      </div>
      <p class="dim"><span class="lab-before-key">Before</span><span class="lab-after-key">After</span> One measured point every eight generated tokens.</p>
      <canvas data-history="chart" width="920" height="238" aria-hidden="true"></canvas>
      <label class="lab-history-cursor">Inspect sample <input data-history="cursor" type="range" min="0" max="0" value="0"></label>
      <p class="lab-history-reading" data-history="reading"></p>`;
    this.nodes = Object.fromEntries([...root.querySelectorAll("[data-history]")].map(node => [node.dataset.history, node]));
    this.nodes.trial.onchange = () => { this.token = null; this.render(); };
    this.nodes.metric.onchange = () => this.render();
    this.nodes.cursor.oninput = () => {
      this.token = this.points[Number(this.nodes.cursor.value)].token;
      this.draw();
    };
    this.nodes.chart.onclick = event => {
      if (!this.points?.length) return;
      const bounds = this.nodes.chart.getBoundingClientRect();
      const click = (event.clientX - bounds.left) * this.nodes.chart.width / bounds.width;
      const closest = this.points.reduce((best, point) =>
        Math.abs(this.position(point.token) - click) < Math.abs(this.position(best.token) - click) ? point : best);
      this.token = closest.token;
      this.draw();
    };
  }

  update(history, stageLabel) {
    this.root.hidden = !history?.samples.length;
    if (this.root.hidden || this.history === history) return;
    if (this.history?.stage !== history.stage || this.history?.run !== history.run) this.token = null;
    this.history = history;
    this.nodes.stage.textContent = `· ${stageLabel}`;
    const trials = new Map(history.samples.map(item => [item.step, item.scale]));
    const trialKey = JSON.stringify([...trials]);
    if (this.trialKey !== trialKey) {
      this.trialKey = trialKey;
      const selected = this.nodes.trial.value;
      this.nodes.trial.replaceChildren(new Option("Latest trial", ""), ...[...trials].map(([step, scale], index) =>
        new Option(`Trial ${index + 1} · scale ${scale}`, step)));
      this.nodes.trial.value = trials.has(selected) ? selected : "";
    }
    const hidden = history.samples[0].values.filter((_, index) => index >= 4 && (index - 4) % 3 === 0);
    const hiddenKey = hidden.join(",");
    if (this.hiddenKey !== hiddenKey) {
      this.hiddenKey = hiddenKey;
      const metric = this.nodes.metric.value;
      this.nodes.metric.replaceChildren(new Option("Directional projection", "0"), new Option("Activation RMS", "2"),
        ...hidden.map((index, i) => new Option(`Hidden ${index}`, String(5 + i * 3))));
      this.nodes.metric.value = [...this.nodes.metric.options].some(option => option.value === metric) ? metric : "0";
    }
    this.render();
  }

  render() {
    const samples = this.history.samples;
    const step = this.nodes.trial.value || samples.at(-1).step;
    const index = Number(this.nodes.metric.value);
    const points = samples.filter(item => item.step === step).map(item => ({
      token: item.token, scale: item.scale, before: item.values[index], after: item.values[index + 1],
    }));
    if (step !== this.step) this.token = null;
    this.step = step;
    this.points = points;
    this.nodes.cursor.max = String(points.length - 1);
    this.nodes.cursor.disabled = points.length < 2;
    this.draw();
  }

  draw() {
    const points = this.points;
    const canvas = this.nodes.chart;
    const selected = points.findIndex(point => point.token === this.token);
    const index = selected < 0 ? points.length - 1 : selected;
    const point = points[index];
    const show = value => value === 0 ? "0" : Number(value.toPrecision(5)).toString();
    const reading = `Token ${point.token} · scale ${point.scale} · Before ${show(point.before)} · After ${show(point.after)}`;
    this.nodes.cursor.value = String(index);
    this.nodes.cursor.setAttribute("aria-valuetext", reading);
    this.nodes.reading.textContent = reading;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const style = getComputedStyle(this.root);
    const left = 73, right = canvas.width - 22, top = 19, bottom = canvas.height - 41;
    const first = points[0].token, last = points.at(-1).token;
    const values = points.flatMap(item => [item.before, item.after]);
    const low = Math.min(0, ...values), high = Math.max(0, ...values);
    const minimum = low === high ? -1 : low, maximum = low === high ? 1 : high;
    const x = token => first === last ? (left + right) / 2 : left + (token - first) / (last - first) * (right - left);
    const y = value => bottom - (value - minimum) / (maximum - minimum) * (bottom - top);
    this.position = x;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = "12px system-ui";
    ctx.fillStyle = style.getPropertyValue("--dim");
    ctx.strokeStyle = style.getPropertyValue("--line");
    ctx.textAlign = "right";
    for (let tick = 0; tick <= 4; tick++) {
      const value = minimum + (maximum - minimum) * tick / 4;
      ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
      ctx.fillText(show(value), left - 7, y(value) + 4);
    }
    ctx.textAlign = "center";
    const ticks = new Set([0, ...[1, 2, 3].map(i => Math.round(i * (points.length - 1) / 4)), points.length - 1]);
    for (const i of ticks) ctx.fillText(String(points[i].token), x(points[i].token), bottom + 17);
    ctx.fillText("Generated token", (left + right) / 2, canvas.height - 6);
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(x(point.token), top); ctx.lineTo(x(point.token), bottom); ctx.stroke();
    ctx.setLineDash([]);
    for (const [key, color] of [["before", style.getPropertyValue("--focus")], ["after", "#d28438"]]) {
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (const [i, sample] of points.entries()) {
        if (i === 0) ctx.moveTo(x(sample.token), y(sample[key]));
        else ctx.lineTo(x(sample.token), y(sample[key]));
      }
      ctx.stroke();
      ctx.beginPath();
      for (const sample of points) {
        const px = x(sample.token), py = y(sample[key]), radius = sample === point ? 4 : 2;
        ctx.moveTo(px + radius, py);
        ctx.arc(px, py, radius, 0, Math.PI * 2);
      }
      ctx.fill();
    }
  }
}
