/* =====================================================================================
   Search page: one MARS query person -> the 10 closest gallery tracklets on other cameras,
   for our model and for V-JEPA, straight from the exported rankings (no model runs here).
   ===================================================================================== */
window.SearchPage = (() => {
  const icon = (id) => `<svg class="ic"><use href="#i-${id}"/></svg>`;
  const MODELS = {
    ours: { label: "Ours · Temporal LeJEPA", short: "Ours", run: ["tiny_sup_e7_parts_all", "tiny_sup_web_v2_p32_all"], key: (rr) => `f32_m1_c0_r${rr}` },
    vjepa: { label: "V-JEPA 2.1 ViT-L", short: "V-JEPA", run: null, key: (rr) => `c2m_r${rr}` },
  };
  const st = { model: "ours", rerank: 1, qi: null };
  try { Object.assign(st, JSON.parse(localStorage.getItem("search-state") || "{}")); } catch (e) {}
  const save = () => { try { localStorage.setItem("search-state", JSON.stringify({ model: st.model, rerank: st.rerank })); } catch (e) {} };
  const tops = {};          // run -> Uint16Array [S, Q, 11]

  function runFor(m, meta) {
    if (m === "vjepa") return meta.vjepa_best;
    const want = MODELS.ours.run.find((n) => meta.settings[n]);
    return want || meta.runs.filter((r) => r.labels).slice(-1)[0].name;
  }
  function keyFor(m, run, meta) {
    const keys = meta.settings[run] || [];
    let k = MODELS[m].key(st.rerank);
    if (!keys.includes(k)) k = keys.find((x) => x.endsWith(`r${st.rerank}`)) || keys[0];
    return k;
  }
  async function topsOf(run) {
    if (!tops[run]) tops[run] = new Uint16Array(await Data.bytes(`top10/${run}.bin`));
    return tops[run];
  }
  function row(meta, run, key, qi) {
    const S = meta.settings[run].indexOf(key), Q = meta.query.length, off = (S * Q + qi) * 11;
    const t = tops[run].subarray(off, off + 11);
    return { list: Array.from(t.subarray(0, 10)), first: t[10] };
  }

  function render() {
    return `
    <div class="page-head">
      <span class="eyebrow"><span class="dot" style="--c:var(--blue)"></span>SEARCH · MARS TEST SET</span>
      <h1>Who is <mark data-tag="ID ???? · CAM ?">this?</mark></h1>
      <p>Pick a person seen by one camera. The model compares their fingerprint with all
        <b id="s-ngal">9,330</b> gallery tracklets and shows the 10 most alike. Green means it found the same person.</p>
    </div>
    <div class="card controls">
      <div class="ctl">
        <span class="label">Model</span>
        <div class="seg" id="s-model">
          <button data-m="ours">${MODELS.ours.label}</button>
          <button data-m="vjepa">${MODELS.vjepa.label}</button>
        </div>
      </div>
      <div class="ctl">
        <span class="label">Re-ranking</span>
        <button class="switch" id="s-rr" role="switch"><span></span></button>
      </div>
      <div class="ctl ctl-grow">
        <span class="label">Pick</span>
        <div class="row-btns">
          <button class="btn btn-sm btn-ink" id="s-rand">${icon("shuffle")}Random</button>
          <button class="btn btn-sm" id="s-miss">${icon("x")}A mistake</button>
          <button class="icon-btn" id="s-prev" aria-label="Previous">‹</button>
          <button class="icon-btn" id="s-next" aria-label="Next">›</button>
          <span class="qnum">#<input id="s-q" type="number" min="1"><span id="s-qmax"></span></span>
        </div>
      </div>
    </div>

    <div class="search-grid">
      <div class="card query-card">
        <div class="label">The person we look for</div>
        <div class="q-strip" id="s-strip"></div>
        <div class="q-meta"><span class="chip" id="s-pid">PERSON —</span><span class="chip" id="s-cam">CAM —</span></div>
        <div class="verdict" id="s-verdict"></div>
        <div class="compare" id="s-compare"></div>
      </div>
      <div>
        <div class="res-head"><span class="label">Top 10 on other cameras</span><span class="label" id="s-runlabel"></span></div>
        <div class="results" id="s-results"></div>
        <p class="fine">Same person on the <i>same</i> camera is skipped, as in the standard MARS test (that match would be too easy).
          Rankings were computed in advance on the full test set; nothing is sent anywhere.</p>
      </div>
    </div>`;
  }

  async function mount(params) {
    const meta = window.META;
    const $ = (s) => document.querySelector(s);
    if (!meta) { $("#s-results").innerHTML = `<div class="card soon"><h3>No data yet.</h3><p>Unlock the site, or the data has not been exported.</p></div>`; return; }
    const Q = meta.query.length;
    $("#s-ngal").textContent = meta.gallery.length.toLocaleString();
    $("#s-qmax").textContent = ` / ${Q}`;
    if (!meta.vjepa_best || !meta.settings[meta.vjepa_best]) $('#s-model [data-m="vjepa"]').disabled = true;
    if (st.model === "vjepa" && $('#s-model [data-m="vjepa"]').disabled) st.model = "ours";

    const pick = (cond) => {
      const run = runFor(st.model, meta), key = keyFor(st.model, run, meta);
      for (let n = 0; n < 5000; n++) {
        const qi = Math.floor(Math.random() * Q);
        if (!cond || cond(row(meta, run, key, qi))) return qi;
      }
      return Math.floor(Math.random() * Q);
    };

    await Promise.all([topsOf(runFor("ours", meta)), meta.vjepa_best && meta.settings[meta.vjepa_best] ? topsOf(meta.vjepa_best) : null]);
    if (params.has("q")) st.qi = Math.min(Q - 1, Math.max(0, +params.get("q") - 1));
    if (params.has("mistake")) st.qi = pick((r) => r.first !== 1 && r.first !== 0);
    else if (params.has("random") || st.qi === null || st.qi >= Q) st.qi = pick((r) => r.first !== 0);

    async function draw() {
      const run = runFor(st.model, meta), key = keyFor(st.model, run, meta);
      document.querySelectorAll("#s-model button").forEach((b) => b.classList.toggle("on", b.dataset.m === st.model));
      $("#s-rr").setAttribute("aria-checked", st.rerank ? "true" : "false");
      $("#s-q").value = st.qi + 1;
      const t = meta.query[st.qi], p = meta.pid[t], c = meta.cam[t];
      $("#s-pid").textContent = `PERSON ${String(p).padStart(4, "0")}`;
      $("#s-cam").textContent = `CAM ${c}`;
      $("#s-runlabel").textContent = `${MODELS[st.model].short.toUpperCase()} · ${st.rerank ? "RE-RANKED" : "PLAIN"}`;

      const r = row(meta, run, key, st.qi);
      const v = $("#s-verdict");
      if (r.first === 1) v.innerHTML = `<span class="pill pill-mint">${icon("eye")}FOUND AT RANK 1</span>`;
      else if (r.first === 0) v.innerHTML = `<span class="pill">NOT IN THE GALLERY</span>`;
      else v.innerHTML = `<span class="pill pill-red">${icon("x")}FIRST CORRECT AT RANK ${r.first}</span>`;
      const cmp = ["ours", "vjepa"].filter((m) => m === "ours" || !$('#s-model [data-m="vjepa"]').disabled).map((m) => {
        const rn = runFor(m, meta), k = keyFor(m, rn, meta), f = row(meta, rn, k, st.qi).first;
        return `<div class="cmp ${m === st.model ? "on" : ""}"><span class="label">${MODELS[m].short}</span><b>${f === 0 ? "—" : "#" + f}</b></div>`;
      }).join("");
      $("#s-compare").innerHTML = `<div class="label">First correct match</div><div class="cmp-row">${cmp}</div>`;

      // query frames
      const strip = $("#s-strip");
      strip.innerHTML = `<div class="skel" style="aspect-ratio:2/1"></div>`;
      Data.imageURL(`queries/${st.qi}.jpg`).then((u) => { strip.innerHTML = `<img src="${u}" alt="4 frames of the query person">`; });

      // results
      const box = $("#s-results");
      box.innerHTML = r.list.map((g, i) => {
        const same = meta.pid[g] === p;
        return `<div class="res ${same ? "ok" : "bad"}" style="--d:${i * 35}ms">
          <span class="rank">#${i + 1}</span>
          <div class="ph" data-t="${g}"><div class="skel"></div></div>
          <div class="res-meta"><span class="chip">CAM ${meta.cam[g]}</span><span class="mk">${same ? "✓" : "✗"}</span></div>
        </div>`;
      }).join("");
      box.querySelectorAll(".ph").forEach(async (el) => {
        const u = await Data.imageURL(`thumbs/${el.dataset.t}.jpg`);
        el.innerHTML = `<img src="${u}" alt="">`;
      });
    }

    $("#s-model").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-m]");
      if (!b || b.disabled) return;
      st.model = b.dataset.m; save();
      topsOf(runFor(st.model, meta)).then(draw);
    });
    $("#s-rr").addEventListener("click", () => { st.rerank = st.rerank ? 0 : 1; save(); draw(); });
    $("#s-rand").addEventListener("click", () => { st.qi = pick((r) => r.first !== 0); draw(); });
    $("#s-miss").addEventListener("click", () => { st.qi = pick((r) => r.first > 1); draw(); });
    $("#s-prev").addEventListener("click", () => { st.qi = (st.qi - 1 + Q) % Q; draw(); });
    $("#s-next").addEventListener("click", () => { st.qi = (st.qi + 1) % Q; draw(); });
    $("#s-q").addEventListener("change", (e) => { st.qi = Math.min(Q - 1, Math.max(0, (+e.target.value || 1) - 1)); draw(); });
    onKey = (e) => {
      if (/INPUT/.test(e.target.tagName)) return;
      if (e.key === "ArrowRight") $("#s-next").click();
      else if (e.key === "ArrowLeft") $("#s-prev").click();
    };
    document.addEventListener("keydown", onKey);
    await draw();
  }
  let onKey = null;
  function unmount() { if (onKey) document.removeEventListener("keydown", onKey); onKey = null; }

  return { render, mount, unmount };
})();
