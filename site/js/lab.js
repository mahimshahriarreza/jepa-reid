/* =====================================================================================
   Ablation Lab: the model as a diagram of switches. Every combination of switches either
   is a run we really trained (scores jump to that run, on the full MARS test set) or is
   marked "not trained" with the closest real runs offered. Nothing is estimated.
   ===================================================================================== */
window.LabPage = (() => {
  const icon = (id) => `<svg class="ic"><use href="#i-${id}"/></svg>`;
  const pct = (x) => (x * 100).toFixed(1);

  // the label run (525 people) with the best validation mAP: what the protocol would pick
  const best525 = (meta) => {
    const c = meta.runs.filter((r) => r.kind === "label" && !r.train_all && r.val).sort((a, b) => b.val.val_mAP - a.val.val_mAP);
    return c.length ? c[0].name : "tiny_tricks_lejepa";
  };

  // ------------------------------------------------------------------ the two diagrams
  const MODELS = {
    ours: {
      tab: "Ours · Temporal LeJEPA",
      stages: [
        { id: "data", n: 1, title: "Pretraining data", sub: "unlabelled · no names", ic: "camera", c: "var(--pink)",
          opts: [{ k: "data", vals: [["mars", "MARS only"], ["web_v1", "+ web cut-outs v1"], ["web_v2", "+ web cut-outs v2"],
                                       ["lup", "+ LUPerson (½ of each step)"], ["lup34", "+ LUPerson (⅓ of each step)"]] }] },
        { id: "pre", n: 2, title: "Pretraining task", sub: "how it learns without labels", ic: "eye", c: "var(--mint)",
          opts: [{ k: "objective", vals: [["none", "None · random start"], ["lejepa", "Single frame · 2 big + 4 small crops agree"],
                                            ["temporal", "Temporal · 4 past frames → 4 future"],
                                            ["temporal_parts", "Temporal + body parts · also predict 4 body bands"]] }] },
        { id: "enc", n: 3, title: "Encoder", sub: "ViT-Tiny · 12 layers · 5.5M parameters", ic: "layers", c: "var(--blue)", opts: [] },
        { id: "lab", n: 4, title: "Training with labels", sub: "ID loss + triplet loss", ic: "tag", c: "var(--yellow)",
          opts: [{ k: "labels", vals: [[1, "On"], [0, "Off · no labels at all"]] },
                 { k: "tricks", label: "Extras", vals: [[1, "Erasing + camera adversary"], [0, "Plain"]] },
                 { k: "P", label: "People per step", vals: [[32, "32"], [64, "64"]] },
                 { k: "all", label: "Training people", vals: [[0, "525"], [1, "625 (all)"]] }] },
        { id: "test", n: 5, title: "Test time", sub: "same model, different use", ic: "search", c: "var(--red)",
          opts: [{ k: "f", label: "Frames averaged", vals: [[1, "1"], [4, "4"], [32, "32"]] },
                 { k: "m", label: "Mirrored copy", vals: [[0, "Off"], [1, "On"]] },
                 { k: "c", label: "Camera normalisation", vals: [[0, "Off"], [1, "On"]] },
                 { k: "r", label: "Re-ranking", vals: [[0, "Off"], [1, "On"]] }] },
      ],
      start: { data: "web_v2", objective: "temporal_parts", labels: 1, tricks: 1, P: 32, all: 0, f: 32, m: 1, c: 0, r: 0 },
      presets: (meta) => [["★ Final model (625 people)", "tiny_sup_e7_parts_all", { f: 32, m: 1, c: 0, r: 1 }],
                      ["Before body parts (625 people)", "tiny_sup_web_v2_p32_all", { f: 32, m: 1, c: 0, r: 1 }],
                      ["Best on 525 people", best525(meta), { f: 32, m: 1, c: 0, r: 0 }],
                      // these two are ideas, not single runs: they stay ticked while the idea holds
                      ["Random start", "tiny_tricks_scratch", { f: 32, m: 1, c: 0, r: 0 }, (s) => !!s.labels && s.objective === "none"],
                      ["No labels at all", "mars_temporal_tiny_web_v2", { f: 32, m: 0, c: 1, r: 0 }, (s) => !s.labels]],
      dataKey: (r) => (r.data === "lup" ? (r.web_max_frac && r.web_max_frac < 0.4 ? "lup34" : "lup") : r.data),
      match(s, runs) {
        const want = (r) => r.objective === s.objective && (s.objective === "none" || this.dataKey(r) === s.data);
        if (!s.labels) return runs.find((r) => r.kind === "pretrain" && want(r));
        return runs.find((r) => r.kind === "label" && want(r) && r.erase === !!s.tricks && r.cam_adv === !!s.tricks &&
                                r.P === s.P && r.train_all === !!s.all);
      },
      stateOf(r) {
        return r.kind === "pretrain" ? { labels: 0, objective: r.objective, data: this.dataKey(r) }
          : { labels: 1, objective: r.objective, data: r.objective === "none" ? undefined : this.dataKey(r),
              tricks: r.erase && r.cam_adv ? 1 : 0, P: r.P, all: r.train_all ? 1 : 0 };
      },
      key: (s) => `f${s.f}_m${s.m}_c${s.c}_r${s.r}`,
      boardKey: "f32_m1_c0_r0", boardNote: "32 frames + mirror, no re-ranking",
      disabled(s, k) {
        if (k === "data") return s.objective === "none";
        if (["tricks", "P", "all"].includes(k)) return !s.labels;
        if (k === "r") return !s.labels;
        return false;
      },
      describe(s) {
        const pre = s.objective === "none" ? "a random start"
          : `${{ temporal: "temporal", temporal_parts: "temporal + body-part", lejepa: "single-frame" }[s.objective]} pretraining on ${{ mars: "MARS only", web_v1: "MARS + web cut-outs v1",
              web_v2: "MARS + web cut-outs v2", lup: "MARS + web cut-outs + LUPerson", lup34: "MARS + web cut-outs + LUPerson (⅓)" }[s.data]}`;
        return s.labels ? `Labels (${s.all ? 625 : 525} people, ${s.P} per step, ${s.tricks ? "with extras" : "plain"}) on top of ${pre}.`
          : `No labels at all: just ${pre}.`;
      },
    },
    vjepa: {
      tab: "V-JEPA 2.1",
      stages: [
        { id: "meta", n: 1, title: "Pretrained by Meta", sub: "V-JEPA 2.1 · millions of videos, no labels", ic: "layers", c: "var(--blue)",
          opts: [{ k: "size", label: "Model size", vals: [["base", "ViT-B · 87M"], ["large", "ViT-L · 300M"]] },
                 { k: "pretrain", label: "Our extra pretraining", vals: [["none", "None · as released"], ["cut_v1", "+ cut-outs v1"], ["cut_v2", "+ cut-outs v2"]] }] },
        { id: "ft", n: 2, title: "Fine-tuning with labels", sub: "ID loss + triplet loss + small head", ic: "tag", c: "var(--yellow)",
          opts: [{ k: "blocks", label: "Layers trained (ViT-B has 12, ViT-L 24)", vals: [[4, "Last 4"], [8, "Last 8"], [12, "All 12"]] },
                 { k: "hr", label: "Image size", vals: [[0, "128×64"], [1, "256×128"]] },
                 { k: "cam", label: "Camera loss", vals: [[0, "Off"], [1, "On"]] },
                 { k: "P", label: "People per step", vals: [[8, "8"], [32, "32"]] },
                 { k: "all", label: "Training people", vals: [[0, "525"], [1, "625 (all)"]] },
                 { k: "extra", label: "Extra labelled data", vals: [[0, "None"], [1, "+ iLIDS-VID"]] }] },
        { id: "test", n: 3, title: "Test time", sub: "same model, different use", ic: "search", c: "var(--red)",
          opts: [{ k: "clips", label: "Clips", vals: [["c1", "1 clip"], ["c2m", "2 clips + mirror"]] },
                 { k: "r", label: "Re-ranking", vals: [[0, "Off"], [1, "On"]] }] },
      ],
      start: { size: "base", pretrain: "none", blocks: 8, hr: 1, cam: 1, P: 32, all: 0, extra: 0, clips: "c2m", r: 0 },
      presets: (meta) => [["★ Final model (625 people)", meta.vjepa_best, { clips: "c2m", r: 1 }],
                          ["ViT-B, same recipe", "vjepa_ft8_hr_cam_p32_all", { clips: "c2m", r: 1 }],
                          ["Best on 525 people", "vjepa_ft8_hr_cam_p32", { clips: "c2m", r: 0 }],
                          ["Starting point", "vjepa_ft4", { clips: "c1", r: 0 }]],
      match(s, runs) {
        return runs.find((r) => r.pretrain === s.pretrain && r.blocks === s.blocks && r.hr === !!s.hr && r.cam_adv === !!s.cam &&
                                r.P === s.P && r.train_all === !!s.all && !!r.extra === !!s.extra && !r.jepa_weight && !r.seed &&
                                r.size === (s.size || "base"));
      },
      stateOf: (r) => ({ size: r.size, pretrain: r.pretrain, blocks: r.blocks, hr: r.hr ? 1 : 0, cam: r.cam_adv ? 1 : 0, P: r.P,
                         all: r.train_all ? 1 : 0, extra: r.extra ? 1 : 0 }),
      key: (s) => `${s.clips}_r${s.r}`,
      boardKey: "c1_r0", boardNote: "1 clip, no re-ranking",
      disabled: () => false,
      describe: (s) => `V-JEPA ${s.size === "large" ? "ViT-L" : "ViT-B"} fine-tuned: last ${s.blocks} layers at ${s.hr ? "256×128" : "128×64"}, ${s.P} people per step, ` +
        `camera loss ${s.cam ? "on" : "off"}, ${s.all ? 625 : 525} people${s.extra ? " + iLIDS-VID" : ""}` +
        `${s.pretrain !== "none" ? `, after our ${s.pretrain === "cut_v1" ? "cut-out v1" : "cut-out v2"} pretraining` : ""}.`,
    },
  };

  // ------------------------------------------------------------------ state
  const st = { model: "ours", ours: { ...MODELS.ours.start }, vjepa: { ...MODELS.vjepa.start }, last: null, qi: null };
  let meta, metrics, els;
  const tops = {};

  function runsOf(m) { return m === "ours" ? meta.runs : meta.vjepa_runs || []; }
  function current() {
    const M = MODELS[st.model], s = st[st.model], run = M.match(s, runsOf(st.model));
    if (!run) return { M, s, run: null };
    const keys = meta.settings[run.name] || [];
    let key = M.key(s);
    const ok = keys.includes(key);
    return { M, s, run, key, ok, res: ok ? metrics[run.name][key] : null };
  }

  // ------------------------------------------------------------------ html
  function render() {
    return `
    <div class="page-head">
      <span class="eyebrow"><span class="dot" style="--c:var(--red)"></span>ABLATION LAB · EVERY SWITCH IS A REAL RUN</span>
      <h1>Break the <mark data-tag="TARGET · ${window.META ? window.META.runs.length + (window.META.vjepa_runs || []).length + " RUNS" : "RUNS"}">model.</mark></h1>
      <p>Flip a switch and the scores jump to the run we actually trained that way, scored on the full MARS test set.
        Switches that would lead to a combination we never trained are greyed out. Nothing is estimated.</p>
    </div>
    <div class="lab-tabs seg seg-lg" id="l-tabs">
      <button data-m="ours">${MODELS.ours.tab}</button><button data-m="vjepa">${MODELS.vjepa.tab}</button>
    </div>
    <div class="presets" id="l-presets"></div>
    <div class="lab-grid">
      <div class="lab-left"><div class="diagram" id="l-diagram"></div><div id="l-live"></div></div>
      <aside class="lab-side">
        <div class="card score" id="l-score"></div>
        <div class="card strip-card">
          <div class="res-head"><span class="label">One person, this run</span>
            <button class="btn btn-sm" id="l-another">${icon("shuffle")}Another</button></div>
          <div class="mini" id="l-mini"></div>
        </div>
        <div class="card board">
          <div class="label" id="l-board-title">All runs</div>
          <div id="l-board"></div>
        </div>
      </aside>
    </div>`;
  }

  // the state after clicking value v of switch k (same rules as the click handler)
  function apply(s, k, v) {
    const n = { ...s, [k]: v };
    if (st.model === "ours") {
      if (k === "objective" && v !== "none" && !n.data) n.data = "mars";
      if (k === "c" && n.c) n.r = 0;
      if (k === "labels" && !n.labels) n.r = 0;
      if (k === "r" && n.r) n.c = 0;
    } else if (k === "size" && !MODELS.vjepa.match(n, runsOf("vjepa"))) {
      // ViT-L was trained once, with the final recipe: switching size jumps to that run
      const r = runsOf("vjepa").find((x) => x.size === v && x.blocks > 0 && !x.seed && !x.jepa_weight);
      if (r) return { ...n, ...MODELS.vjepa.stateOf(r) };
    }
    return n;
  }
  // is there something real to show after that click? (a trained run, and the test setting computed for it)
  function available(M, s, k, v) {
    const n = apply(s, k, v), run = M.match(n, runsOf(st.model));
    return !!run && (meta.settings[run.name] || []).includes(M.key(n));
  }
  // for a greyed-out switch: what else would have to change, taken from the closest run that has this value
  function hint(M, s, k, v) {
    const labels = {};
    M.stages.forEach((stg) => stg.opts.forEach((o) => { labels[o.k] = { name: o.label || stg.title, vals: Object.fromEntries(o.vals.map(([x, l]) => [String(x), l])) }; }));
    let best = null;
    for (const r of runsOf(st.model)) {
      const rs = M.stateOf(r);
      if (rs[k] !== v) continue;
      const diff = Object.keys(rs).filter((x) => x !== k && rs[x] !== undefined && rs[x] !== s[x]);
      if (!best || diff.length < best.diff.length) best = { rs, diff };
    }
    if (!best) return "Never trained";
    if (!best.diff.length) return "Not computed for this run";
    return "Only trained with: " + best.diff.map((x) => `${labels[x] ? labels[x].name : x} → ${labels[x] ? labels[x].vals[String(best.rs[x])] : best.rs[x]}`).join(", ");
  }

  function stageHTML(M, stg, s) {
    const opts = stg.opts.map((o) => {
      const dis = M.disabled(s, o.k);
      const btns = o.vals.map(([v, label]) => {
        const on = s[o.k] === v;
        const ok = on || available(M, s, o.k, v);
        const tip = ok ? "" : (stg.id === "test" ? "Not computed for this run" : hint(M, s, o.k, v));
        return `<button class="opt ${on ? "on" : ""} ${ok ? "" : "grey"}" data-k="${o.k}" data-v="${v}"
          ${dis || !ok ? "disabled" : ""} ${tip ? `title="${tip.replace(/"/g, "&quot;")}"` : ""}>${label}</button>`;
      }).join("");
      return `<div class="opt-row ${dis ? "dis" : ""}">${o.label ? `<span class="label">${o.label}</span>` : ""}<div class="opts">${btns}</div></div>`;
    }).join("");
    return `<div class="card stage" style="--c:${stg.c}" data-stage="${stg.id}">
      <div class="stage-head"><span class="sq">${icon(stg.ic)}</span>
        <div><div class="label">STEP ${stg.n}</div><div class="stage-title">${stg.title}</div><div class="stage-sub">${stg.sub}</div></div></div>
      ${opts}
      ${stg.id !== "test" && stg.opts.length ? `<div class="grey-note">Greyed out = never trained with the other switches as they are. Hover to see what to change.</div>` : ""}
    </div>`;
  }

  function drawDiagram() {
    const M = MODELS[st.model], s = st[st.model];
    els.diagram.innerHTML = M.stages.map((stg, i) => (i ? `<div class="flow">${icon("arrow")}</div>` : "") + stageHTML(M, stg, s)).join("");
    // fade switched-off stages
    if (st.model === "ours") {
      els.diagram.querySelector('[data-stage="data"]').classList.toggle("off", s.objective === "none");
      els.diagram.querySelector('[data-stage="lab"]').classList.toggle("off", !s.labels);
    }
  }

  function delta(now, before) {
    if (before == null || now == null) return "";
    const d = (now - before) * 100;
    if (Math.abs(d) < 0.05) return `<span class="delta">±0.0</span>`;
    return `<span class="delta ${d > 0 ? "up" : "down"}">${d > 0 ? "+" : "−"}${Math.abs(d).toFixed(1)}</span>`;
  }

  function neighbours(M, s) {
    // real runs that differ from the current switches in as few places as possible
    return runsOf(st.model).map((r) => {
      const rs = M.stateOf(r);
      const diff = Object.keys(rs).filter((k) => rs[k] !== undefined && rs[k] !== s[k]).length;
      return { r, diff };
    }).sort((a, b) => a.diff - b.diff).slice(0, 3).map((x) => x.r);
  }

  function drawScore() {
    const c = current();
    const box = els.score;
    if (!c.run) {
      const nb = neighbours(c.M, c.s);
      box.innerHTML = `<div class="nt"><div class="label">This combination</div><div class="nt-big">Not trained.</div>
        <p>We never trained a model with exactly these switches, so there is no honest number to show.</p>
        <div class="label">Closest real runs</div>
        <div class="nt-list">${nb.map((r) => `<button class="btn btn-sm" data-run="${r.name}">${r.name}</button>`).join("")}</div></div>`;
      st.last = null;
      return;
    }
    if (!c.ok) {
      box.innerHTML = `<div class="nt"><div class="label">Test-time setting</div><div class="nt-big">Not computed.</div>
        <p>${c.s.c && c.s.r ? "Re-ranking is computed without camera normalisation." : "Re-ranking was only run for models trained with labels."}</p></div>`;
      return;
    }
    const v = c.run.val ? c.run.val.val_mAP : null;
    const prev = st.last;
    box.innerHTML = `
      <div class="score-top"><span class="label">Test score · ${c.run.name}</span></div>
      <div class="score-row">
        <div><div class="label">Rank-1</div><div class="big"><span class="count" data-count="${pct(c.res.rank1)}" data-dec="1">${prev ? pct(prev.rank1) : "0"}</span>${delta(c.res.rank1, prev && prev.rank1)}</div></div>
        <div><div class="label">mAP</div><div class="big"><span class="count" data-count="${pct(c.res.mAP)}" data-dec="1">${prev ? pct(prev.mAP) : "0"}</span>${delta(c.res.mAP, prev && prev.mAP)}</div></div>
      </div>
      <div class="score-sub">
        <span>Rank-5 <b>${pct(c.res.rank5)}</b></span>
        <span>Validation mAP <b>${v != null ? pct(v) : "—"}</b>${v == null ? " <i>(625-people run: no validation people)</i>" : ""}</span>
      </div>
      <p class="score-desc">${c.M.describe(c.s)}</p>`;
    window.countUp && window.countUp(box);
    st.last = c.res;
  }

  async function drawMini() {
    const c = current(), box = els.mini;
    if (!c.run || !c.ok) { box.innerHTML = `<p class="fine">No ranking for this combination.</p>`; return; }
    const run = c.run.name;
    if (!tops[run]) tops[run] = new Uint16Array(await Data.bytes(`top10/${run}.bin`));
    const Q = meta.query.length;
    if (st.qi == null) st.qi = Math.floor(Math.random() * Q);
    const S = meta.settings[run].indexOf(c.key), off = (S * Q + st.qi) * 11, t = tops[run];
    const q = meta.query[st.qi], p = meta.pid[q];
    const list = Array.from(t.subarray(off, off + 10)), first = t[off + 10];
    box.innerHTML = `<div class="mini-q"><div class="ph" data-t="q"></div><span class="label">LOOKING FOR</span></div>
      <div class="mini-list">${list.map((g, i) => `<div class="mini-r ${meta.pid[g] === p ? "ok" : "bad"}"><div class="ph" data-t="${g}"></div><span>${i + 1}</span></div>`).join("")}</div>
      <div class="mini-foot">${first === 1 ? `<span class="pill pill-mint">FOUND AT RANK 1</span>` : first === 0 ? `<span class="pill">NOT IN GALLERY</span>`
        : `<span class="pill pill-red">FIRST CORRECT AT RANK ${first}</span>`}</div>`;
    const qph = box.querySelector('[data-t="q"]');
    Data.imageURL(`thumbs/${q}.jpg`).then((u) => { qph.innerHTML = `<img src="${u}" alt="">`; });
    box.querySelectorAll(".mini-list .ph").forEach(async (el) => {
      const u = await Data.imageURL(`thumbs/${el.dataset.t}.jpg`);
      el.innerHTML = `<img src="${u}" alt="">`;
    });
  }

  function shortName(r) {
    if (r.kind === "vjepa") {
      return [r.size === "large" ? "ViT-L" : "", `${r.blocks === 12 && r.size !== "large" ? "all 12" : "last " + r.blocks} layers`, r.hr ? "256×128" : "128×64", `P${r.P}`, r.cam_adv ? "cam loss" : "",
        r.pretrain !== "none" ? r.pretrain.replace("cut_", "cut-outs ") : "", r.extra ? "+iLIDS" : "", r.train_all ? "625" : ""].filter(Boolean).join(" · ");
    }
    const obj = { none: "random", lejepa: "single-frame", temporal: "temporal", temporal_parts: "body parts" }[r.objective];
    const data = r.objective === "none" ? "" : { mars: "MARS", web_v1: "web v1", web_v2: "web v2", lup: "LUPerson" }[r.data] +
      (r.data === "lup" && r.web_max_frac && r.web_max_frac < 0.4 ? " ⅓" : "");
    if (r.kind === "pretrain") return [obj, data, "no labels"].filter(Boolean).join(" · ");
    return [obj, data, r.erase ? "" : "plain", r.P !== 32 ? `P${r.P}` : "", r.train_all ? "625" : ""].filter(Boolean).join(" · ");
  }

  function drawBoard() {
    const M = MODELS[st.model], c = current();
    const rows = runsOf(st.model).filter((r) => metrics[r.name] && metrics[r.name][M.boardKey])
      .map((r) => ({ r, v: metrics[r.name][M.boardKey].mAP })).sort((a, b) => b.v - a.v);
    const max = Math.max(...rows.map((x) => x.v), 0.01);
    els.boardTitle.textContent = `All ${rows.length} runs · test mAP · ${M.boardNote}`;
    els.board.innerHTML = rows.map(({ r, v }) => `<button class="bar ${c.run && c.run.name === r.name ? "on" : ""}" data-run="${r.name}">
        <span class="bar-name" title="${r.name}">${shortName(r)}</span><span class="bar-track"><span class="bar-fill" style="width:${(v / max) * 100}%"></span></span>
        <span class="bar-v">${pct(v)}</span></button>`).join("");
  }

  function drawPresets() {
    const list = MODELS[st.model].presets(meta).filter(([, run]) => runsOf(st.model).some((r) => r.name === run));
    const c = current(), M = MODELS[st.model], s = st[st.model];
    els.presets.innerHTML = `<span class="label">Jump to</span>` + list.map(([label, run, test, is], i) => {
      const on = is ? is(s) : !!(c.run && c.run.name === run);
      return `<button class="btn btn-sm preset ${on ? "on" : ""}" data-preset="${i}" aria-pressed="${on}">${on ? "✓ " : ""}${label}</button>`;
    }).join("");
    els.presets.onclick = (e) => {
      const b = e.target.closest("[data-preset]");
      if (!b) return;
      const [, run, test] = list[+b.dataset.preset];
      Object.assign(st[st.model], test);
      jumpTo(run);
    };
  }

  function update() {
    document.querySelectorAll("#l-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.m === st.model));
    drawPresets();
    drawDiagram(); drawScore(); drawBoard(); drawMini(); drawLive();
    view.querySelector("#l-another").hidden = st.model === "ours";     // ours: the button sits on the live card instead
  }

  let liveKey = null;
  function drawLive() {
    const box = els.live;
    if (st.model !== "ours") { box.innerHTML = ""; liveKey = null; return; }
    const c = current(), key = `${c.run ? c.run.name : "-"}:${st.qi}`;
    if (key === liveKey) return;
    liveKey = key;
    box.innerHTML = `<div class="flow"><svg class="ic"><use href="#i-arrow"/></svg></div>` + LiveTool.html();
    LiveTool.show(box, { run: c.run, meta, qi: st.qi });
  }

  function jumpTo(name) {
    const r = runsOf(st.model).find((x) => x.name === name);
    if (!r) return;
    const M = MODELS[st.model], s = st[st.model];
    Object.assign(s, Object.fromEntries(Object.entries(M.stateOf(r)).filter(([, v]) => v !== undefined)));
    const keys = meta.settings[r.name] || [];
    if (!keys.includes(M.key(s))) {           // keep test-time switches valid for this run
      if (st.model === "ours") Object.assign(s, { c: 0, r: 0 });
      else s.clips = keys.some((k) => k.startsWith("c2m")) ? s.clips : "c1";
    }
    update();
  }

  async function mount() {
    liveKey = null;              // a new page: the live card has to be drawn again, even for the same person and run
    meta = window.META;
    const view = document.getElementById("view");
    if (!meta) { view.querySelector("#l-diagram").innerHTML = `<div class="card soon"><h3>No data yet.</h3></div>`; return; }
    metrics = await Data.json("metrics.json");
    els = { diagram: view.querySelector("#l-diagram"), score: view.querySelector("#l-score"), mini: view.querySelector("#l-mini"),
            board: view.querySelector("#l-board"), boardTitle: view.querySelector("#l-board-title"),
            presets: view.querySelector("#l-presets"), live: view.querySelector("#l-live") };
    if (!(meta.vjepa_runs || []).length) view.querySelector('#l-tabs [data-m="vjepa"]').disabled = true;
    try { const s = JSON.parse(localStorage.getItem("search-state") || "{}"); if (s.qi != null) st.qi = s.qi; } catch (e) {}
    if (st.qi == null || st.qi >= meta.query.length) st.qi = Math.floor(Math.random() * meta.query.length);

    view.querySelector("#l-tabs").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-m]");
      if (!b || b.disabled) return;
      st.model = b.dataset.m; st.last = null; update();
    });
    els.diagram.addEventListener("click", (e) => {
      const b = e.target.closest("button.opt");
      if (!b || b.disabled) return;
      const k = b.dataset.k, raw = b.dataset.v;
      st[st.model] = apply(st[st.model], k, /^-?\d+$/.test(raw) ? +raw : raw);
      update();
    });
    view.querySelector(".lab-side").addEventListener("click", (e) => {
      const b = e.target.closest("[data-run]");
      if (b) jumpTo(b.dataset.run);
    });
    const another = () => { st.qi = Math.floor(Math.random() * meta.query.length); drawMini(); drawLive(); };
    view.querySelector("#l-another").addEventListener("click", another);
    els.live.addEventListener("click", (e) => { if (e.target.closest("[data-another]")) another(); });   // the live card's own button
    update();
  }

  return { render, mount };
})();
