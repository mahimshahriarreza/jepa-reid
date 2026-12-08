/* =====================================================================================
   Live tools: our ViT-Tiny runs right here in the browser (ONNX Runtime Web).
   Cover part of the query person (head / torso / legs / paint) and the search re-runs
   against the stored gallery fingerprints; or compute an occlusion heat map: cover each
   small patch in turn and measure how much the match to the true person drops.
   ===================================================================================== */
window.LiveTool = (() => {
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  const FILL = MEAN.map((v) => Math.round(v * 255));          // covering = the average colour (zero after normalising)
  const W = 64, H = 128, NF = 4, SCALE = 2;
  const REGIONS = { head: [0, 0.2], torso: [0.18, 0.58], legs: [0.55, 1] };
  const galleries = {};
  let armed = false, loadedRun = null;          // nothing heavy happens until the visitor presses Start

  function releaseAllBut(keep) {
    for (const name of Object.keys(galleries)) if (name !== keep) delete galleries[name];
  }

  // called by the lab on every change: cheap unless the visitor asked for the live model
  function show(el, ctx) {
    const body = el.querySelector("#live-body");
    const run = ctx.run;
    if (!run || run.kind !== "label") {
      body.innerHTML = `<p class="fine">The live tools work on our <b>label-trained</b> models. Pick one in the diagram (V-JEPA's 87M parameters are too heavy for a browser).</p>`;
      return;
    }
    if (!(ctx.meta.onnx || []).includes(run.name)) { body.innerHTML = `<p class="fine">No browser copy of this run was exported.</p>`; return; }
    if (!armed || loadedRun !== run.name) {
      body.innerHTML = `<div class="live-start">
        <p>${armed ? `The live model is <b>${loadedRun}</b>. Load <b>${run.name}</b> instead?`
                   : "Our model can run right here: cover the head, torso or legs (or paint) and watch the true match's rank change, or see which parts it relies on."}</p>
        <button class="btn btn-yellow" data-start><svg class="ic"><use href="#i-bolt"/></svg>${armed ? "Load this run" : "Start the live model"}</button>
        <span class="label">About 20 MB, downloaded once per run</span></div>`;
      body.querySelector("[data-start]").addEventListener("click", async () => {
        armed = true; loadedRun = run.name;
        body.innerHTML = `<p class="fine">Loading the model…</p>`;
        await new Promise((ok) => setTimeout(ok, 30));          // let the page paint first
        releaseAllBut(run.name);
        mount(el, ctx).catch((e) => { console.error(e); body.innerHTML = `<p class="fine">Could not start the model in this browser.</p>`; });
      });
      return;
    }
    mount(el, ctx).catch((e) => console.error(e));
  }

  // ---- the model lives in a background worker (js/live-worker.js): the page itself never blocks
  let worker = null, wid = 0, workerRun = null, workerEp = null, workerPref = null, busyN = 0;
  let preferCpu = false;
  try { preferCpu = localStorage.getItem("live-cpu") === "1"; } catch (e) {}
  // while the model works, the page's decorative animations pause (less for the browser to juggle)
  const busy = (d) => { busyN = Math.max(0, busyN + d); document.body.classList.toggle("busy", busyN > 0); };
  const pending = new Map();
  function getWorker() {
    if (!worker) {
      worker = new Worker("js/live-worker.js");
      worker.onmessage = (e) => {
        const m = e.data, p = pending.get(m.id);
        if (!p) return;
        pending.delete(m.id);
        m.type === "error" ? p.rej(new Error(m.message)) : p.res(m);
      };
      worker.onerror = (e) => {
        for (const p of pending.values()) p.rej(new Error(e.message || "worker failed"));
        pending.clear(); worker = null; workerRun = null;
      };
    }
    return worker;
  }
  function call(msg, transfer = [], timeoutMs = 120000) {
    busy(+1);
    return new Promise((res, rej) => {
      const id = ++wid;
      const timer = setTimeout(() => { if (pending.has(id)) { pending.delete(id); rej(new Error("took too long")); } }, timeoutMs);
      pending.set(id, { res: (v) => { clearTimeout(timer); res(v); }, rej: (e) => { clearTimeout(timer); rej(e); } });
      getWorker().postMessage({ ...msg, id }, transfer);
    }).finally(() => busy(-1));
  }
  async function session(run) {
    if (workerRun !== run || workerPref !== preferCpu) {
      const t0 = performance.now();
      const buf = (await Data.bytes(`models/${run}.onnx`)).slice(0);     // a copy: the original stays cached
      const r = await call({ type: "load", model: buf, prefer: preferCpu ? "wasm" : "auto" }, [buf]);
      workerRun = run; workerEp = r.ep; workerPref = preferCpu;
      console.info(`[live] ${run} loaded on ${r.ep} in ${Math.round(performance.now() - t0)} ms`);
    }
    return { ep: workerEp, run: (data, n) => call({ type: "run", data: data.buffer, n }, [data.buffer]) };
  }
  async function gallery(run) {
    if (!galleries[run]) galleries[run] = Data.bytes(`gallery/${run}.bin`).then((b) => new Int8Array(b));
    return galleries[run];
  }

  // frames: array of ImageData (64x128) -> Float32 [n,3,128,64] normalised
  function toTensor(frames) {
    const n = frames.length, out = new Float32Array(n * 3 * H * W);
    frames.forEach((img, i) => {
      const d = img.data;
      for (let p = 0; p < H * W; p++)
        for (let c = 0; c < 3; c++) out[((i * 3 + c) * H * W) + p] = (d[p * 4 + c] / 255 - MEAN[c]) / STD[c];
    });
    return out;
  }
  async function embed(sess, frames, chunk = 16) {
    const outs = [];
    for (let i = 0; i < frames.length; i += chunk) {
      const part = frames.slice(i, i + chunk);
      const r = await sess.run(toTensor(part), part.length);
      if (r.ms > 2000) console.info(`[live] ${part.length} frames took ${Math.round(r.ms)} ms`);
      outs.push(new Float32Array(r.data));
    }
    const D = outs[0].length / Math.min(chunk, frames.length);
    const all = new Float32Array(frames.length * D);
    let o = 0;
    for (const a of outs) { all.set(a, o); o += a.length; }
    return { all, D };
  }
  function meanUnit(all, D, from, count) {
    const v = new Float32Array(D);
    for (let i = from; i < from + count; i++) for (let k = 0; k < D; k++) v[k] += all[i * D + k];
    const n = Math.hypot(...v) || 1;
    return v.map((x) => x / n);
  }

  // ------------------------------------------------------------------ UI
  function setCpu(v) {
    preferCpu = v;
    try { localStorage.setItem("live-cpu", v ? "1" : "0"); } catch (e) {}
    if (worker) { worker.terminate(); worker = null; workerRun = null; pending.clear(); busyN = 0; busy(0); }
  }

  function html() {
    return `<div class="card live" id="live">
      <div class="stage-head"><span class="sq" style="--c:var(--mint)"><svg class="ic"><use href="#i-bolt"/></svg></span>
        <div><div class="label">LIVE · RUNS IN YOUR BROWSER</div><div class="stage-title">Cover part of the person</div>
        <div class="stage-sub">Our model re-computes the fingerprint and searches the gallery again.</div></div>
        <button class="btn btn-sm live-another" type="button" data-another><svg class="ic"><use href="#i-shuffle"/></svg>Another person</button></div>
      <div class="live-body" id="live-body"><p class="fine">Loading…</p></div>
    </div>`;
  }

  async function mount(el, { run, meta, qi, onRank }) {
    const body = el.querySelector("#live-body");
    if (!run || !run.labels || run.kind !== "label") { body.innerHTML = `<p class="fine">The live tools work on our <b>label-trained</b> models. Pick one in the diagram (V-JEPA's 87M parameters are too heavy for a browser).</p>`; return; }
    if (!(meta.onnx || []).includes(run.name)) { body.innerHTML = `<p class="fine">No browser copy of this run was exported.</p>`; return; }
    body.innerHTML = `
      <div class="live-grid">
        <div>
          <canvas class="live-canvas" width="${W * NF * SCALE}" height="${H * SCALE}"></canvas>
          <div class="row-btns" style="margin-top:10px">
            <button class="opt" data-r="head">Head</button><button class="opt" data-r="torso">Torso</button>
            <button class="opt" data-r="legs">Legs</button><button class="opt" data-paint>Paint</button>
            <button class="opt" data-clear>Clear</button>
            <button class="btn btn-sm btn-ink" data-heat><svg class="ic"><use href="#i-eye"/></svg>What does it look at?</button>
          </div>
          <div class="live-status label" data-status>Loading the model…</div>
          <button class="linkbtn" data-switch hidden></button>
        </div>
        <div class="live-out" data-out></div>
      </div>`;
    const cv = body.querySelector("canvas"), ctx = cv.getContext("2d", { willReadFrequently: true });
    const status = (t) => (body.querySelector("[data-status]").textContent = t);
    const out = body.querySelector("[data-out]");

    // query frames
    const img = new Image();
    img.src = await Data.imageURL(`queries/${qi}.jpg`);
    await img.decode();
    const src = document.createElement("canvas"); src.width = W * NF; src.height = H;
    const sctx = src.getContext("2d", { willReadFrequently: true });
    sctx.drawImage(img, 0, 0);
    const frame0 = [...Array(NF)].map((_, f) => sctx.getImageData(f * W, 0, W, H));
    const mask = new Uint8Array(W * H);                     // 1 = covered (same on all 4 frames)
    let heat = null, paint = false;

    const masked = (extra) => frame0.map((im) => {
      const d = new ImageData(new Uint8ClampedArray(im.data), W, H);
      for (let p = 0; p < W * H; p++) if (mask[p] || (extra && extra[p])) { d.data[p * 4] = FILL[0]; d.data[p * 4 + 1] = FILL[1]; d.data[p * 4 + 2] = FILL[2]; }
      return d;
    });
    function draw() {
      const fr = masked();
      const tmp = document.createElement("canvas"); tmp.width = W; tmp.height = H;
      const t = tmp.getContext("2d");
      ctx.imageSmoothingEnabled = false;
      fr.forEach((d, f) => { t.putImageData(d, 0, 0); ctx.drawImage(tmp, f * W * SCALE, 0, W * SCALE, H * SCALE); });
      if (heat) {
        const mx = Math.max(...heat.vals, 1e-6), [gr, gc] = heat.grid, ch = H / gr, cw = W / gc;
        for (let f = 0; f < NF; f++) for (let r = 0; r < gr; r++) for (let c = 0; c < gc; c++) {
          const v = Math.max(0, heat.vals[r * gc + c]) / mx;
          ctx.fillStyle = `rgba(232,85,63,${(v * 0.75).toFixed(3)})`;
          ctx.fillRect((f * W + c * cw) * SCALE, r * ch * SCALE, cw * SCALE, ch * SCALE);
        }
      }
    }
    draw();

    let sess, gal;
    try { [sess, gal] = await Promise.all([session(run.name), gallery(run.name)]); }
    catch (e) {
      console.error(e);
      status("Could not load the model: " + e.message);
      if (!preferCpu) {
        const sw = body.querySelector("[data-switch]");
        sw.hidden = false; sw.textContent = "Try the processor instead";
        sw.onclick = () => { setCpu(true); show(el, { run, meta, qi }); };
      }
      return;
    }
    const sw = body.querySelector("[data-switch]");
    sw.hidden = false;
    sw.textContent = sess.ep === "webgpu" ? "Slow or stuck? Use the processor instead" : (preferCpu ? "Try the graphics card instead" : "");
    sw.hidden = !sw.textContent;
    sw.onclick = () => { setCpu(sess.ep === "webgpu"); show(el, { run, meta, qi }); };
    const where = sess.ep === "webgpu" ? "on your graphics card (WebGPU)" : "on the processor (WebAssembly)";
    const D = gal.length / meta.gallery.length, q = meta.query[qi], qp = meta.pid[q], qc = meta.cam[q];

    function search(v) {
      const n = meta.gallery.length, sc = new Float32Array(n);
      for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < D; k++) s += gal[i * D + k] * v[k]; sc[i] = s / 127; }
      const order = [...sc.keys()].filter((i) => !(meta.pid[meta.gallery[i]] === qp && meta.cam[meta.gallery[i]] === qc)).sort((a, b) => sc[b] - sc[a]);
      const first = order.findIndex((i) => meta.pid[meta.gallery[i]] === qp);
      return { top: order.slice(0, 10).map((i) => meta.gallery[i]), first: first < 0 ? 0 : first + 1, firstIdx: first < 0 ? -1 : order[first], sc };
    }

    status("Computing…");
    const e0 = await embed(sess, masked());
    const r0 = search(meanUnit(e0.all, e0.D, 0, NF));
    const target = r0.firstIdx;

    async function rerun() {
      status("Computing…");
      const e = await embed(sess, masked());
      const r = search(meanUnit(e.all, e.D, 0, NF));
      const tag = (f) => (f === 0 ? "—" : "#" + f);
      const covered = mask.some((v) => v);
      const s0 = target >= 0 ? r0.sc[target] : 0, s1 = target >= 0 ? r.sc[target] : 0;
      let note;
      if (r0.first === 0) note = "This person has no clip on another camera, so there is nothing to find. Try another person.";
      else if (!covered) note = "Nothing covered yet. Cover the head, torso or legs, or paint on the picture, and watch the rank and the score.";
      else if (r.first === r0.first) note = `Still found at ${tag(r.first)}: the rest of the person was enough. The match score still dropped by ${Math.max(0, (s0 - s1) * 100).toFixed(0)} points.`;
      else note = r.first > r0.first ? `Covering that pushed the true match from ${tag(r0.first)} down to ${tag(r.first)}.` : `Oddly, covering that helped: ${tag(r0.first)} → ${tag(r.first)}.`;
      out.innerHTML = `
        <div class="label">True match: rank before → after covering</div>
        <div class="live-rank"><span>${tag(r0.first)}</span><svg class="ic"><use href="#i-arrow"/></svg><b class="${r.first === 1 ? "good" : "badc"}">${tag(r.first)}</b></div>
        ${r0.first ? `<div class="live-score label">Match score ${(s0 * 100).toFixed(0)} → ${(s1 * 100).toFixed(0)} <span>(100 = identical)</span></div>` : ""}
        <p class="live-note">${note}</p>
        <div class="mini-list live-list">${r.top.map((g, i) => `<div class="mini-r ${meta.pid[g] === qp ? "ok" : "bad"}"><div class="ph" data-t="${g}"></div><span>${i + 1}</span></div>`).join("")}</div>`;
      out.querySelectorAll(".ph").forEach(async (p) => { p.innerHTML = `<img src="${await Data.imageURL(`thumbs/${p.dataset.t}.jpg`)}" alt="">`; });
      status(`Ready · running ${where}. Cover something else, or paint on the picture.`);
      onRank && onRank(r.first);
    }
    await rerun();

    // controls
    body.querySelectorAll("[data-r]").forEach((b) => b.addEventListener("click", () => {
      const [a, z] = REGIONS[b.dataset.r], on = !b.classList.contains("on");
      b.classList.toggle("on", on);
      for (let y = Math.floor(a * H); y < Math.ceil(z * H); y++) for (let x = 0; x < W; x++) mask[y * W + x] = on ? 1 : 0;
      // keep other selected regions covered
      body.querySelectorAll("[data-r].on").forEach((o) => { const [a2, z2] = REGIONS[o.dataset.r]; for (let y = Math.floor(a2 * H); y < Math.ceil(z2 * H); y++) for (let x = 0; x < W; x++) mask[y * W + x] = 1; });
      heat = null; draw(); rerun();
    }));
    body.querySelector("[data-clear]").addEventListener("click", () => {
      mask.fill(0); heat = null; body.querySelectorAll("[data-r]").forEach((o) => o.classList.remove("on")); draw(); rerun();
    });
    const pb = body.querySelector("[data-paint]");
    pb.addEventListener("click", () => { paint = !paint; pb.classList.toggle("on", paint); cv.classList.toggle("painting", paint); });
    let down = false;
    const brush = (e) => {
      const r = cv.getBoundingClientRect();
      const x = ((e.clientX - r.left) / r.width) * W * NF % W, y = ((e.clientY - r.top) / r.height) * H;
      for (let yy = -6; yy <= 6; yy++) for (let xx = -6; xx <= 6; xx++) {
        const px = Math.round(x + xx), py = Math.round(y + yy);
        if (px >= 0 && px < W && py >= 0 && py < H && xx * xx + yy * yy <= 36) mask[py * W + px] = 1;
      }
      heat = null; draw();
    };
    cv.addEventListener("pointerdown", (e) => { if (!paint) return; down = true; cv.setPointerCapture(e.pointerId); brush(e); });
    cv.addEventListener("pointermove", (e) => { if (paint && down) brush(e); });
    cv.addEventListener("pointerup", () => { if (down) { down = false; rerun(); } });

    body.querySelector("[data-heat]").addEventListener("click", async () => {
      if (target < 0) { status("This person has no match in the gallery."); return; }
      const grid = [8, 4], ch = H / grid[0], cw = W / grid[1], use = [0, 2];     // 2 of the 4 frames keeps it quick
      const tg = new Float32Array(D);
      for (let k = 0; k < D; k++) tg[k] = gal[target * D + k] / 127;
      const sim = (v) => v.reduce((s, x, k) => s + x * tg[k], 0);
      const pick = (fr) => use.map((i) => fr[i]);
      const eb = await embed(sess, pick(masked()));
      const baseSim = sim(meanUnit(eb.all, eb.D, 0, use.length));
      const frames = [];
      for (let r = 0; r < grid[0]; r++) for (let c = 0; c < grid[1]; c++) {
        const extra = new Uint8Array(W * H);
        for (let y = r * ch; y < (r + 1) * ch; y++) for (let x = c * cw; x < (c + 1) * cw; x++) extra[y * W + x] = 1;
        frames.push(...pick(masked(extra)));
      }
      status(`Covering ${grid[0] * grid[1]} patches one by one…`);
      const e = await embed(sess, frames, 16);
      const vals = [];
      for (let i = 0; i < grid[0] * grid[1]; i++) vals.push(baseSim - sim(meanUnit(e.all, e.D, i * use.length, use.length)));
      heat = { grid, vals };
      draw();
      status("Red = covering this patch hurts the match most. That is what the model relies on.");
    });
  }

  return { html, show };
})();
