/* Qwen4 routes are local to a layer. The native process owns the counters and profile. */
class OrbitExperts {
  constructor(root, api, showModels) {
    this.root = root;
    this.api = api;
    this.path = "/api/lab/experts";
    this.el = key => root.querySelector("#ex-" + key);
    this.selected = new Set();
    this.sequence = 0;
    this.phase = "all";
    this.layer = -1;
    this.mount(showModels);
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(this.el("viewport"));
    this.poll();
  }

  mount(showModels) {
    const el = this.el;
    this.root.innerHTML = `
      <div class="ex-line ex-model"><strong id="ex-model">Connecting to the model…</strong>
        <span id="ex-status" role="status">Waiting</span><span class="ex-space"></span>
        <label><input id="ex-track" type="checkbox" disabled> Track chat &amp; CLI</label>
        <button id="ex-models">Models</button></div>
      <p class="dim" id="ex-offline">Checking CPU routing support…</p>
      <div id="ex-body" hidden>
        <div class="ex-line ex-mode" id="ex-mode-panel" hidden>
          <label for="ex-mode">Memory mode</label>
          <select id="ex-mode">
            <option value="optimized">Orbit optimized</option>
            <option value="adaptive">Adaptive</option>
            <option value="custom">Custom</option>
          </select>
          <span class="dim ex-grow" id="ex-mode-help" role="status"></span>
          <button type="button" class="ex-primary" id="ex-switch">Apply mode</button>
        </div>
        <form id="ex-form" class="ex-line">
          <label class="ex-grow">Test prompt <span class="dim">· separate run, tools off</span>
            <input id="ex-prompt" maxlength="8000" required placeholder="Ask a question to trace expert routing"></label>
          <label>Token limit<input type="number" id="ex-limit" min="1" max="2048" required value="128"></label>
          <button class="ex-primary" id="ex-run">Run &amp; trace</button>
          <button id="ex-stop" type="button" hidden>Stop</button>
        </form>
        <p id="ex-error" role="alert"></p>
        <div class="ex-card">
          <div class="ex-line"><h3>Expert activity</h3><span class="dim" id="ex-progress"></span>
            <div class="ex-space"></div><div class="ex-tabs" role="group" aria-label="Inference phase">
            <button data-phase="all" aria-pressed="true">All</button>
            <button data-phase="prefill" aria-pressed="false">Prefill</button>
            <button data-phase="decode" aria-pressed="false">Generation</button></div></div>
          <div class="ex-grid">
            <div class="ex-map">
              <div id="ex-viewport"><canvas id="ex-map" aria-label="Expert heatmap. Use the layer and expert fields below for keyboard selection."></canvas></div>
              <div class="ex-line ex-key"><span>0%</span><i></i><span>100% of tokens</span>
                <span><b class="ex-dot"></b> Latest</span><span><b class="ex-pin"></b> Selected</span></div>
              <div id="ex-detail" class="dim">Click a cell to select a layer and expert.</div>
            </div>
            <div class="ex-ranking">
              <div class="ex-line"><h3>Most used</h3><select id="ex-layer" aria-label="Filter ranking by layer"></select></div>
              <div class="ex-columns"><span>Layer / Expert</span><span>Hits</span></div>
              <div id="ex-rank"></div>
            </div>
          </div>
          <div id="ex-recap"></div>
          <details id="ex-answer" hidden><summary>Test response</summary><div></div></details>
        </div>
        <div class="ex-card" id="ex-memory">
          <button id="ex-manage" aria-controls="ex-edit" aria-expanded="false">
            <strong>Expert memory</strong><span id="ex-active" class="dim"></span><span class="ex-space"></span>
            <span id="ex-manage-text">Manage</span><span class="ex-chevron" aria-hidden="true">⌄</span>
          </button>
          <div id="ex-edit" hidden>
            <p id="ex-preset-help" class="dim" hidden>Switch to Custom to edit individual experts. Your previous manual selection is kept separately.</p>
            <div id="ex-custom">
            <p class="dim">Choose the most used experts from this trace, or click cells on the map. Save to pin the selection now and at the next CPU startup.</p>
            <div class="ex-line ex-controls">
              <label>Pinned (MiB)<input id="ex-budget" type="number" min="1" max="512" value="256"></label>
              <label id="ex-cache-label">Dynamic cache<select id="ex-cache"></select></label>
              <label id="ex-warm-label" hidden title="Save usage scores after each completed request. Preload frequent experts within the dynamic cache budget on the next CPU startup.">
                <input type="checkbox" id="ex-warm"> Warm start
              </label>
              <button id="ex-suggest" title="Use recent completed traces. This only previews the selection.">Use history</button>
              <button id="ex-best" title="Replace the selection with the most used experts that fit the budget">Select most used</button>
              <button id="ex-none">Deselect all</button><button id="ex-reset">Undo edits</button>
            </div>
            <p class="dim" id="ex-evaluation" role="status"></p>
            <div class="ex-line ex-save"><strong id="ex-selected"></strong><span id="ex-coverage"></span>
              <span class="ex-space"></span>
              <button id="ex-clear">Remove profile</button><button id="ex-apply" class="ex-primary">Save &amp; apply</button>
            </div>
            <details id="ex-pairs"><summary>View or edit individual experts</summary>
              <div class="ex-line ex-controls">
                <label>Layer<input id="ex-row" type="number" min="0" value="0"></label>
                <label>Expert<input id="ex-col" type="number" min="0" value="0"></label>
                <button id="ex-add">Add or remove</button>
              </div><div id="ex-list"></div>
              <button id="ex-forget">Clear trace history</button>
            </details>
            </div>
            <p class="dim" id="ex-cache-info"></p>
            <p class="dim">Pinned experts stay in RAM. Warm start preloads frequent experts into the dynamic cache at startup. Linux can reclaim cached pages. The rest of the model and context need additional RAM.</p>
          </div>
          <p id="ex-warning"></p>
        </div>
      </div>`;
    el("models").onclick = () => showModels();
    el("mode").onchange = () => this.selection(false);
    el("switch").onclick = async () => {
      const mode=el("mode").value;
      await this.change("/profile", {action:"mode", mode, artifact_set_sha256:this.data.artifact_set_sha256});
      if (!this.closed && mode==="custom" && this.data?.residency?.profile_mode===mode && el("edit").hidden)
        el("manage").click();
    };
    el("manage").onclick = () => {
      el("edit").hidden = !el("edit").hidden;
      el("manage").setAttribute("aria-expanded", !el("edit").hidden);
      el("manage-text").textContent = el("edit").hidden ? "Manage" : "Close";
    };
    el("form").onsubmit = event => {
      event.preventDefault();
      if (el("prompt").value.trim()) this.run();
    };
    el("stop").onclick = () => this.api("/api/abort", {}).catch(e => this.error(e));
    el("track").onchange = () => this.change("", {enabled:el("track").checked});
    el("layer").onchange = () => {this.layer = Number(el("layer").value); this.rank(); this.draw();};
    for (const button of this.root.querySelectorAll("[data-phase]")) {
      button.onclick = () => {
        this.phase = button.dataset.phase;
        this.dismissPreview();
        for (const node of button.parentNode.children) node.setAttribute("aria-pressed",node===button);
        this.render();
      };
    }
    el("map").onpointermove = event => this.inspect(event);
    el("map").onclick = event => this.inspect(event,true);
    el("budget").oninput = () => {this.dismissPreview();this.selection();};
    el("cache").onchange = () => this.selection(false);
    el("add").onclick = () => this.toggle(Number(el("row").value),Number(el("col").value));
    el("best").onclick = () => {this.dismissPreview();this.choose();};
    el("suggest").onclick = () => this.suggest();
    el("forget").onclick = () => {
      if (confirm("Clear the running model's trace history? The current map and saved profile will stay available."))
        this.change("/profile",{action:"forget",artifact_set_sha256:this.data.artifact_set_sha256});
    };
    el("reset").onclick = () => this.reset();
    el("none").onclick = () => {this.dismissPreview();this.selected.clear(); this.selection();};
    el("apply").onclick = () => this.change("/profile", {
      version:1, action:"apply", artifact_set_sha256:this.data.artifact_set_sha256,run_id:this.data.run_id,
      budget_mib:Number(el("budget").value), pairs:this.pairs(),
      ...(this.data.residency.dynamic ? {dynamic_mib:Number(el("cache").value)} : {}),
      ...(this.data.residency.warm_start ? {warm_start:el("cache").value!=="0" && el("warm").checked} : {})
    });
    el("clear").onclick = () => {
      if (confirm("Remove the saved selection for this model and unlock its experts?"))
        this.change("/profile",{action:"clear",artifact_set_sha256:this.data.artifact_set_sha256});
    };
  }

  destroy() {
    this.closed = true;
    clearTimeout(this.timer);
    this.resize.disconnect();
  }

  error(e) { this.el("error").textContent = e ? e.message : ""; }

  async poll() {
    clearTimeout(this.timer);
    const seq = ++this.sequence;
    try {
      const data = await this.api(this.path);
      if (this.closed || seq !== this.sequence) return;
      this.accept(data);
    } catch (e) {
      if (!this.closed && seq === this.sequence) this.accept({available:false});
    }
    if (!this.closed && seq === this.sequence)
      this.timer = setTimeout(()=>this.poll(), this.running || this.testing ? 500 : 1600);
  }

  async change(suffix, payload) {
    if (this.saving || this.testing) return;
    this.savingProfile = suffix==="/profile";
    this.saving = true;
    this.error();
    this.controls();
    try {
      const data = await this.api(this.path+suffix,payload);
      if (!this.closed) this.accept(data,true);
    } catch (e) { this.error(e); }
    finally {
      this.saving = this.savingProfile = false;
      if (!this.closed) this.poll();
    }
  }

  async run() {
    if (this.testing || this.saving || this.running) return;
    this.testing = true;
    this.error();
    this.el("answer").hidden = true;
    this.controls();
    this.poll();
    try {
      const result = await this.api(this.path+"/run",{prompt:this.el("prompt").value, max_tokens:Number(this.el("limit").value)});
      if (this.closed) return;
      const answer = this.el("answer");
      answer.querySelector("div").textContent = result.answer || "No visible answer.";
      answer.querySelector("summary").textContent = "Test response · "+result.completion_tokens+" tokens · "+result.finish_reason;
      answer.hidden = false;
    } catch (e) { this.error(e); }
    finally {
      this.testing = false;
      if (!this.closed) this.poll();
    }
  }

  accept(data, force=false) {
    const el = this.el;
    el("offline").hidden = !!data.available;
    el("body").hidden = !data.available;
    if (!data.available) {
      el("model").textContent = "Expert routing";
      el("status").textContent = "Unavailable";
      el("offline").textContent = "Connect the Qwen4 CPU server with the Orbit expert observer to use this tab.";
      el("track").disabled = true;
      this.data = null;
      return;
    }
    const previous = this.data;
    const fresh = previous?.artifact_set_sha256 !== data.artifact_set_sha256;
    const profile = JSON.stringify([data.residency?.profile_mode,data.residency?.profile_modes,data.residency?.pairs,data.residency?.budget_mib,data.residency?.dynamic_options_mib,
      data.residency?.dynamic?.budget_mib,data.residency?.warm_start?.enabled,data.residency?.origin]);
    if (previous?.run_id !== data.run_id || previous?.history_size !== data.history_size) this.dismissPreview();
    this.data = data;
    this.running = data.status === "running";
    if (fresh) {
      el("model").textContent = data.model+" · CPU";
      el("row").max = data.layers-1;
      el("col").max = data.experts-1;
      el("layer").replaceChildren(new Option("All layers","-1"));
      for(let i=0;i<data.layers;i++) el("layer").add(new Option("Layer "+i,i));
      this.layer = -1;
      el("answer").hidden = true;
      this.hover = null;
    }
    if (previous?.run_id && previous.run_id !== data.run_id && !this.testing) el("answer").hidden = true;
    if (!this.testing) el("track").checked = data.enabled;
    el("status").textContent = ({idle:"Ready",running:"Live",complete:"Recap",cancelled:"Stopped",error:"Partial"})[data.status] || "Waiting";
    el("status").classList.toggle("live",this.running);
    if (fresh || profile !== this.profile || (force && this.savingProfile)) {
      if (fresh) { this.rows=[]; this.sorted=[]; this.total=0; }
      this.profile = profile;
      this.reset();
    }
    if (fresh || force || this.running || previous?.run_id !== data.run_id || previous.status !== data.status)
      this.render();
    this.controls();
  }

  controls() {
    const el=this.el, busy=this.running || this.testing || this.saving;
    el("track").disabled = el("run").disabled = !!busy;
    el("run").hidden = !!this.testing;
    el("stop").hidden = !this.testing;
    el("clear").hidden = !this.data?.residency?.pairs?.length && !this.data?.residency?.warning;
    el("clear").disabled = !!busy || (!this.data?.residency?.pairs?.length && !this.data?.residency?.warning);
    this.selection(false);
  }

  render() {
    const d = this.data, el=this.el;
    const phases = this.phase==="all" ? ["prefill","decode"] : [this.phase];
    this.rows = []; this.sorted = []; this.total = 0;
    const active = new Set();
    for(let l=0;l<d.layers;l++) {
      const counts = Array(d.experts).fill(0);
      let last = [];
      for(const phase of phases) {
        const row = d[phase]?.[l];
        if (!row) continue;
        let sum = 0;
        for(let e=0;e<d.experts;e++) {counts[e] += row[e]; sum+=row[e];}
        if (sum) last = row.slice(d.experts);
      }
      const sum = counts.reduce((x,y)=>x+y,0);
      const tokens = sum/d.k;
      this.total += sum;
      this.rows.push({counts,tokens,last});
      counts.forEach((hits,e)=>{
        if(hits) this.sorted.push({l,e,hits,tokens,rate:hits/tokens});
      });
      last.forEach(e=>active.add(l*d.experts+e));
    }
    this.latest=active;
    this.sorted.sort((a,b)=>b.hits-a.hits || a.l-b.l || a.e-b.e);
    el("progress").textContent = d.layers+" layers × "+d.experts+" experts · "+d.k+" per token"+(d.elapsed ? " · "+d.elapsed.toFixed(1)+" s" : "");
    const best = this.sorted[0];
    el("recap").textContent = !best ? (this.running ? "Waiting for this phase…" :
      "Run a test or enable tracking for the next chat or CLI inference.") :
      this.total.toLocaleString("en")+" selections · "+this.sorted.length.toLocaleString("en")+" distinct pairs · Most used  L"+best.l+" / E"+best.e+
      "  ·  "+best.hits+" of "+best.tokens+" tokens in this layer"+(d.rejected ? " · "+d.rejected+" rejected samples" : "");
    this.rank();
    this.selection();
  }

  rank() {
    const box=this.el("rank");
    const rows=(this.layer<0 ? this.sorted : this.sorted.filter(r=>r.l===this.layer)).slice(0,8);
    box.replaceChildren();
    if (!rows.length) box.textContent="No selections in this phase yet.";
    for(const r of rows) {
      const button=document.createElement("button");
      button.type="button";
      button.dataset.key=r.l*this.data.experts+r.e;
      button.title="Toggle L"+r.l+" / E"+r.e+" · "+r.hits+" of "+r.tokens+" tokens";
      button.innerHTML=`<span>L${r.l} <b>E${r.e}</b></span><i><em style="width:${100*r.rate}%"></em></i><span>${r.hits}</span>`;
      button.onclick=()=>this.toggle(r.l,r.e);
      button.setAttribute("aria-pressed",this.selected.has(Number(button.dataset.key)));
      box.append(button);
    }
  }

  draw() {
    const d=this.data;
    if(!d || !this.rows || this.rows.length!==d.layers) return;
    const canvas=this.el("map"), viewport=this.el("viewport");
    const w=Math.max(viewport.clientWidth,d.experts+38), h=318, scale=window.devicePixelRatio || 1;
    canvas.width=w*scale; canvas.height=h*scale;
    canvas.style.width=w+"px"; canvas.style.height=h+"px";
    const ctx=canvas.getContext("2d");
    ctx.scale(scale,scale);
    const css=getComputedStyle(canvas);
    const dim=css.getPropertyValue("--dim"), dark=css.colorScheme==="dark";
    const x=34,y=23,dx=(w-x-3)/d.experts,dy=(h-y-4)/d.layers;
    this.geo={x,y,dx,dy};
    ctx.font="11px system-ui"; ctx.textBaseline="middle";
    ctx.fillStyle=dim; ctx.fillText("L / E",0,10);
    for(let e=0;e<d.experts;e+=(dx<1.6 ? 64 : 32)) ctx.fillText(e,x+dx*e,10);
    ctx.textAlign="right"; ctx.fillText(d.experts-1,w-3,10);
    const palette=dark ? ["#233530","#336b5d","#308370","#3caa89","#75d6ac","#aeffcd"] :
                         ["#e6ece9","#bfdfd1","#86cbb0","#47ab88","#217b63","#0a473c"];
    for(const [l,row] of this.rows.entries()) {
      if(l%5===0 || l===d.layers-1) {ctx.fillStyle=dim;ctx.fillText(l,x-8,y+dy*(l+.5));}
      const top=Math.round(y+dy*l), bottom=Math.round(y+dy*(l+1));
      for(let e=0;e<d.experts;e++) {
        const left=Math.round(x+dx*e), right=Math.round(x+dx*(e+1));
        const key=l*d.experts+e;
        const level=row.counts[e] ? Math.ceil(Math.sqrt(row.counts[e]/row.tokens)*5) : 0;
        ctx.fillStyle=this.latest.has(key) ? (dark ? "#ffd188":"#c26a10") : palette[level];
        ctx.fillRect(left,top,right-left-(dx>=4?1:0),bottom-top-1);
        if(this.selected.has(key)) {
          ctx.fillStyle=dark?"#afbaff":"#4d45c3";
          ctx.fillRect(left,top,right-left,2);
        }
      }
      if(this.layer===l) {
        ctx.strokeStyle=dim;
        ctx.strokeRect(x-1,top-.5,w-x-1,bottom-top);
      }
    }
    if(this.hover) this.detail(...this.hover);
  }

  detail(l,e) {
    const row=this.rows[l];
    this.el("detail").textContent="Layer "+l+" · Expert "+e+" · "+row.counts[e]+" of "+row.tokens+" tokens"+
      (row.tokens ? " ("+(100*row.counts[e]/row.tokens).toFixed(1)+"%)" : "")+
      (this.selected.has(l*this.data.experts+e) ? " · Selected" : " · Click to select");
  }

  inspect(event,select=false) {
    if(!this.geo) return;
    const {x,y,dx,dy}=this.geo;
    // Match the rounded pixel boundaries used to draw each cell.
    const l=Math.floor((Math.floor(event.offsetY)-y+.5)/dy);
    const e=Math.floor((Math.floor(event.offsetX)-x+.5)/dx);
    if (l<0 || e<0 || l>=this.data.layers || e>=this.data.experts) return;
    this.hover=[l,e]; this.detail(l,e);
    if(select) this.toggle(l,e);
  }

  toggle(l,e) {
    if (this.data?.residency?.profile_mode && this.data.residency.profile_mode !== "custom") {
      if (this.el("edit").hidden) this.el("manage").click();
      this.el("mode").focus();
      return;
    }
    if (![l,e].every(Number.isInteger) || l<0 || e<0 || l>=this.data.layers || e>=this.data.experts) return;
    this.dismissPreview();
    this.el("row").value=l; this.el("col").value=e;
    this.hover=[l,e];
    if (this.el("edit").hidden && !this.el("manage").disabled) this.el("manage").click();
    const key=l*this.data.experts+e;
    if (this.selected.has(key)) this.selected.delete(key);
    else this.selected.add(key);
    this.selection();
  }

  pairs() {
    const n=this.data.experts;
    return [...this.selected].sort((a,b)=>a-b).map(k=>[Math.floor(k/n),k%n]);
  }

  reset() {
    this.dismissPreview();
    const d=this.data, r=d.residency;
    this.el("mode").value=r?.profile_mode || "custom";
    this.selected=new Set((r?.pairs || []).map(([l,e])=>l*d.experts+e));
    this.el("budget").value=r?.pairs?.length?r.budget_mib:256;
    const sizes=r?.dynamic_options_mib ?? [0, 2048, 4096];
    this.el("cache").replaceChildren(...sizes.map(mib =>
      new Option(mib ? (mib/1024)+" GiB" : "Off", String(mib))));
    this.el("cache").value=String(r?.dynamic?.budget_mib || 0);
    this.el("warm").checked=!!r?.warm_start?.enabled;
    this.selection();
  }

  // The backend verifies the exact union. Round each weight outwards here
  // so automatic selection never overspends through partial GGUF pages.
  cost(l,e) {
    const r=this.data.residency, page=r.page_size;
    return r.layout[l].reduce((sum,[offset,stride])=>sum+page*Math.ceil(((offset+e*stride)%page+stride)/page),0);
  }

  dismissPreview() {
    this.el("evaluation").textContent="";
  }

  async suggest() {
    if (this.saving || this.testing || this.running) return;
    const d=this.data, el=this.el, budget=Number(el("budget").value), phase=this.phase;
    this.saving=true;
    this.error();
    this.controls();
    try {
      const result=await this.api(this.path+"/profile",{action:"suggest",phase,budget_mib:budget,
        artifact_set_sha256:d.artifact_set_sha256,run_id:d.run_id});
      if (this.closed || !this.data || this.data.run_id!==result.run_id ||
          this.data.artifact_set_sha256!==result.artifact_set_sha256 ||
          phase!==this.phase || budget!==Number(el("budget").value)) return;
      const s=result.suggestion;
      this.selected=new Set(s.pairs.map(([l,e])=>l*d.experts+e));
      el("evaluation").textContent=s.checks
        ? "Tested on "+s.checks+" later runs · "+(100*s.coverage).toFixed(2)+"% of hits vs "+
          (100*s.last_only).toFixed(2)+"% using the previous run alone. "+
          s.used+" of "+s.predicted+" proposed pairs were used at least once."
        : "Selection based on two traces. Run another test to check how well it predicts a new request.";
      this.selection();
    } catch (e) { this.error(e); }
    finally { this.saving=false; if (!this.closed) this.controls(); }
  }

  choose() {
    let left=Number(this.el("budget").value)*1048576;
    this.selected.clear();
    for (const {l,e} of this.sorted) {
      const bytes=this.cost(l,e);
      if(bytes<=left) {
        this.selected.add(l*this.data.experts+e);
        left-=bytes;
      }
    }
    this.selection();
  }

  selection(redraw=true) {
    const d=this.data, r=d?.residency, el=this.el;
    if (!d) return;
    if(redraw) this.draw();
    el("manage").disabled=!r?.available;
    el("edit").hidden=!r?.available || el("manage").getAttribute("aria-expanded")!=="true";
    el("warning").textContent=r?.warning || "";
    if (!r?.available) return;
    const busy=this.running || this.saving || this.testing;
    const mode=r.profile_mode || "custom";
    const choices=r.profile_modes || ["custom"];
    el("mode-panel").hidden=choices.length<2;
    el("mode").disabled=!!busy;
    el("custom").hidden=mode!=="custom";
    el("preset-help").hidden=mode==="custom";
    const next=el("mode").value;
    el("mode-help").textContent=({
      optimized:"Use Orbit’s starting selection on every load. No personal ranking is saved.",
      adaptive:"Start with Orbit’s selection and learn from completed requests on this device.",
      custom:"Choose individual experts and memory limits in Expert memory."
    })[next];
    el("switch").disabled=!!busy || next===mode;
    el("switch").textContent=this.savingProfile ? "Applying…" : next===mode ? "Active" : "Apply mode";
    const cache=r.dynamic;
    el("cache-label").hidden=!cache;
    el("cache").disabled=!!busy || !cache;
    const warm=r.warm_start;
    el("warm-label").hidden=!warm || !cache || el("cache").value==="0";
    el("warm").disabled=!!busy || el("warm-label").hidden;
    el("cache-info").hidden=!cache?.budget_mib;
    if (cache?.budget_mib) {
      el("cache-info").textContent=cache.resident_bytes === undefined
        ? "Dynamic cache is empty. It fills as you use the model."
        : "Dynamic cache · "+(cache.resident_bytes/1073741824).toFixed(2)+
          " / "+cache.budget_mib/1024+" GiB · "+cache.pairs+" layer–expert pairs";
      if (warm?.enabled) {
        const status = ["Warm start", warm.saved_pairs+" saved for next load"];
        if (warm.restored_pairs) status.push(warm.restored_pairs+" restored in "+(warm.elapsed_ms/1000).toFixed(2)+" s");
        if (warm.first_reused !== undefined) status.push(warm.first_reused+" used on first model call");
        if (warm.skipped) status.push("Preload skipped due to memory limits");
        el("cache-info").append(document.createElement("br"), status.join(" · "));
      }
    }
    const budget=Number(el("budget").value);
    const valid=Number.isInteger(budget) && budget>=1 && budget<=r.max_mib;
    const pairs=this.pairs();
    const mib=n=>(n/1048576).toFixed(1)+" MiB";
    let hits=0, bytes=0;
    for(const [l,e] of pairs) {
      hits+=this.rows?.[l]?.counts[e] || 0;
      bytes+=this.cost(l,e);
    }
    const matched=r.pairs.map(([l,e])=>this.rows?.[l]?.counts[e] || 0);
    const used=matched.filter(Boolean).length;
    const label=({optimized:"Orbit optimized",adaptive:"Adaptive",custom:"Custom"})[mode];
    el("active").textContent=label+" · "+(r.pairs.length ? r.pairs.length+" pinned · "+mib(r.locked_bytes)+
      (cache?.budget_mib ? " · "+cache.budget_mib/1024+" GiB dynamic" : " · "+r.origin)+
      (warm?.enabled ? " · Warm start" : "")+
      (this.total ? " · "+used+" used ("+(matched.reduce((a,b)=>a+b,0)*100/this.total).toFixed(1)+"% of hits)" : "")
      : "No pinned experts");
    el("suggest").textContent="Use history ("+(d.history_size||0)+")";
    el("suggest").disabled=!valid || !!busy || !(d.history_size>=2);
    el("suggest").title=d.history_size>=2?"Preview experts selected from up to 16 recent runs":"Complete two traces to use history";
    el("forget").disabled=!!busy || !d.history_size;
    el("selected").textContent=pairs.length+" selected · ≤ "+mib(bytes);
    el("selected").classList.toggle("ex-over",!valid || bytes>budget*1048576);
    if(!valid) el("selected").textContent="Enter a budget from 1 to "+r.max_mib+" MiB.";
    else if(bytes>budget*1048576) el("selected").textContent+=" · Over budget";
    el("coverage").textContent=this.total ? (100*hits/this.total).toFixed(1)+"% of selections" : "";
    el("best").disabled=!this.total || !valid || !!busy || d.status!=="complete" || !!d.rejected;
    el("apply").disabled=!!busy || !valid || !pairs.length || pairs.length>1024 || bytes>budget*1048576;
    if (redraw) {
      for (const button of el("rank").children) button.setAttribute("aria-pressed",this.selected.has(Number(button.dataset.key)));
      el("list").textContent=pairs.map(([l,e])=>"L"+l+":E"+e).join("  ") || "None";
    }
  }
}
