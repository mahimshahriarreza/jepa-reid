/* =====================================================================================
   App shell: routing, theme, lock screen, keyboard shortcuts, and the pages.
   ===================================================================================== */
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const C = window.CONTENT;
  const view = $("#view");
  const fmt = (n, d = 1) => Number(n).toFixed(d);
  const icon = (id) => `<svg class="ic"><use href="#i-${id}"/></svg>`;

  // ---------------------------------------------------------------- theme
  function setTheme(t) {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("theme", t); } catch (e) {}
    $("#theme-btn use").setAttribute("href", t === "dark" ? "#i-sun" : "#i-moon");
  }
  const toggleTheme = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  $("#theme-btn").addEventListener("click", toggleTheme);
  setTheme(document.documentElement.dataset.theme === "dark" ? "dark" : "light");

  // ---------------------------------------------------------------- small figures (original drawings)
  function figure(shirt, pants, hair = "#171614", skin = "#e8b896") {
    return `<svg viewBox="0 0 40 84" aria-hidden="true">
      <circle cx="20" cy="12" r="7" fill="${skin}" stroke="#171614" stroke-width="2"/>
      <path d="M13 9a7 7 0 0 1 14 0c-3-2-11-2-14 0z" fill="${hair}"/>
      <rect x="10" y="21" width="20" height="26" rx="5" fill="${shirt}" stroke="#171614" stroke-width="2"/>
      <rect x="12" y="46" width="7" height="34" rx="3" fill="${pants}" stroke="#171614" stroke-width="2"/>
      <rect x="21" y="46" width="7" height="34" rx="3" fill="${pants}" stroke="#171614" stroke-width="2"/>
    </svg>`;
  }
  const FIGS = [
    figure("#e8553f", "#3b4a6b"), figure("#8fb5ff", "#2a2a2a", "#6b4a2b"), figure("#f6d878", "#5c6b3b", "#171614", "#c98d62"),
    figure("#7fe0b5", "#8a6a4a", "#b03a2e"), figure("#f3a3c6", "#2d3e5e", "#171614", "#8d5a3b"),
  ];

  // ---------------------------------------------------------------- count-up numbers
  function countUp(root = document) {
    root.querySelectorAll("[data-count]").forEach((el) => {
      const to = parseFloat(el.dataset.count), dec = +(el.dataset.dec || 0), sep = el.dataset.sep === "1";
      const show = (v) => (sep ? Math.round(v).toLocaleString("en-US") : v.toFixed(dec));
      if (matchMedia("(prefers-reduced-motion: reduce)").matches) { el.textContent = show(to); return; }
      const from = parseFloat(el.textContent.replace(/,/g, "")) || 0, t0 = performance.now(), dur = 900;
      const step = (t) => {
        const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
        el.textContent = show(from + (to - from) * e);
        if (k < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }

  window.countUp = countUp;

  // ---------------------------------------------------------------- the paper (PDF)
  // The PDF sits with the encrypted data (it shows MARS images), so it is decrypted here and opened from memory.
  // The new tab is opened right away, on the click, so pop-up blockers allow it; the PDF is put in when ready.
  window.PaperCard = (where) => `
    <div class="card paper-card ${where === "home" ? "paper-home" : ""}">
      <span class="paper-ic">${icon("file")}</span>
      <div class="paper-txt">
        <div class="k">THE PAPER · IEEE FORMAT · PDF</div>
        <h3>${where === "home" ? "Read the full paper" : "Prefer it on paper?"}</h3>
        <p>${where === "home"
          ? "Everything on this site, written up properly: the methods, every experiment with its numbers, and what we learned."
          : "The same story as these chapters, as the full write-up: methods, equations, tables and references."}</p>
        <span class="paper-msg" role="status"></span>
      </div>
      <button class="btn btn-ink btn-sm" type="button" data-paper>${icon("file")}Open the PDF</button>
    </div>`;
  async function openPaper(btn) {
    const msg = btn.closest(".paper-card") && btn.closest(".paper-card").querySelector(".paper-msg");
    const say = (t) => { if (msg) msg.textContent = t; };
    if (!Data.ready) { say("Unlock the site first: the paper is stored with the encrypted data."); return; }
    const w = window.open("", "_blank");
    if (w) { try { w.document.title = "Opening the paper…"; w.document.body.innerHTML = "<p style='font:16px sans-serif;padding:24px'>Decrypting the paper…</p>"; } catch (e) {} }
    say("Opening…");
    try {
      const url = await Data.imageURL(C.links.paper, "application/pdf");
      if (w && !w.closed) w.location.href = url; else window.open(url, "_blank");
      say("");
    } catch (e) {
      if (w && !w.closed) w.close();
      say("The paper isn't in this build of the site yet.");
    }
  }
  window.bindPaper = (root) => root.querySelectorAll("[data-paper]").forEach((b) => { b.onclick = () => openPaper(b); });
  document.getElementById("side-chaps").innerHTML = ReportPage.chapters.map((c) =>
    `<li><a href="#/report/${c.id}" data-ch="${c.id}"><span>${String(c.id).padStart(2, "0")}</span>${c.short}</a></li>`).join("");

  // ---------------------------------------------------------------- pages
  function tile({ color, ic, title, text, href }) {
    return `<a class="card tile" href="${href}" style="--c:${color}">
      <span class="sq">${icon(ic)}</span>
      <span><div class="t">${title}</div><div class="d">${text}</div></span>
      ${icon("arrow")}
    </a>`;
  }

  function home() {
    const o = C.ours, v = C.vjepa, t = C.test;
    const nRuns = (window.META && window.META.runs && window.META.runs.length) || 19;
    return `
    <div class="home">
      <section class="hero">
        <div class="hero-top">
          <span class="eyebrow"><span class="dot"></span>TEMPORAL LEJEPA · PERSON RE-IDENTIFICATION</span>
          <span class="pill pill-yellow">${icon("camera")}${t.cameras} CAMERAS · 625 PEOPLE</span>
        </div>
        <h1>It learned<br>without names.</h1>
        <h2>Then it found <mark data-tag="ID 0417 · 0.97">you.</mark></h2>
        <p class="lead">Our model first taught itself from <b>unlabelled video of people</b>: who they are was never
          given, only how they look and move. Then 625 labelled people taught it who is who.
          Now it can <b>pick out the same person on a different camera.</b></p>
        <div class="hero-actions">
          <a class="btn btn-yellow" href="#/lab">${icon("flask")}Open the Ablation Lab</a>
          <a class="btn" href="#/search">${icon("search")}Try a search</a>
        </div>

        <div class="card drop">
          <div class="tag"><span class="chip">MARS TEST SET</span></div>
          <div class="people-strip">${FIGS.map((f) => `<span>${f}</span>`).join("")}</div>
          <h3>Pick anyone.</h3>
          <p>We'll find them on the other cameras.</p>
          <div class="chips">${[1, 2, 3, 4, 5, 6].map((c) => `<span class="chip">CAM ${c}</span>`).join("")}</div>
          <div class="drop-row">
            <a class="btn btn-ink" href="#/search?random">${icon("shuffle")}Random person</a>
            <a class="btn" href="#/search?mistake">${icon("x")}Show me a mistake</a>
            <span class="drop-note"><span class="dot" style="--c:var(--mint)"></span>${t.queries.toLocaleString()} QUERIES · ${t.gallery.toLocaleString()} GALLERY</span>
          </div>
        </div>

        <div class="stats">
          <div><div class="label">Rank-1</div><div class="num count" data-count="${o.reranked[0]}" data-dec="1">0</div><div class="sub">first match is right</div></div>
          <div><div class="label">mAP</div><div class="num count" data-count="${o.reranked[1]}" data-dec="1">0</div><div class="sub">all matches ranked high</div></div>
          <div><div class="label">Parameters</div><div class="num"><span class="count" data-count="5.5" data-dec="1">0</span>M</div><div class="sub">runs in your browser</div></div>
          <div><div class="label">Runs</div><div class="num count" data-count="${nRuns}">0</div><div class="sub">to switch between</div></div>
        </div>
      </section>

      <aside class="side-col">
        <div class="label">The two models</div>
        <div class="card versus">
          <div class="vs-head">
            <div class="vs-col ours"><span class="vs-tag">OURS</span><b>Temporal LeJEPA</b><small>ViT-Tiny</small></div>
            <span class="vs-x">VS</span>
            <div class="vs-col meta"><span class="vs-tag">META</span><b>V-JEPA 2.1</b><small>ViT-L</small></div>
          </div>
          <div class="vs-fig">
            <div><span class="mini-frames"><i></i><i></i><i></i><i></i></span><span class="mini-arrow">→</span><span class="mini-frames ghost"><i></i><i></i><i></i><i></i></span>
              <small>sees 4 frames, guesses the fingerprints of the next 4</small></div>
            <div><span class="mini-cube">${[...Array(12)].map((_, i) => `<i class="${[2, 5, 6, 9].includes(i) ? "hid" : ""}"></i>`).join("")}</span>
              <small>hides blocks of a 16-frame clip, guesses their fingerprints</small></div>
          </div>
          <table class="vs-tbl">
            <tr><th>Size</th><td><b>5.5M</b> numbers</td><td><b>300M</b> (55×)</td></tr>
            <tr><th>Learned from</th><td>MARS + web cut-outs, no labels: whole frames and body parts (by us)</td><td>millions of videos, no labels (by Meta)</td></tr>
            <tr><th>Then, with labels</th><td>every layer trained</td><td>top 8 of 24 layers + a head</td></tr>
            <tr><th>Input</th><td>frames of 128×64</td><td>16-frame clips of 256×128</td></tr>
            <tr><th>Best Rank-1 / mAP</th><td><b>${fmt(o.reranked[0])} / ${fmt(o.reranked[1])}</b></td><td><b>${fmt(v.reranked[0])} / ${fmt(v.reranked[1])}</b></td></tr>
            <tr><th>Runs</th><td>in this page</td><td>on a graphics card</td></tr>
          </table>
          <p class="vs-verdict"><b>Same idea, very different scale.</b> Both learn by predicting fingerprints instead of pixels.
            The 55× bigger model, pretrained on far more video, finds the right person first ${Math.round(v.reranked[0] - o.reranked[0])} points more often.</p>
          <a class="vs-link" href="#/report">Read the full story in the report ${icon("arrow")}</a>
        </div>
        <div class="label" style="margin-top:10px">The write-up</div>
        ${window.PaperCard("home")}
        <div class="label" style="margin-top:10px">The main piece</div>
        <div class="card cta">
          <span class="avatar">${FIGS[0]}</span>
          <span>
            <div class="k">WANT TO BREAK IT?</div>
            <h3>Open the lab</h3>
            <a href="#/lab">Ours and V-JEPA: switch parts off ${icon("arrow")}</a>
          </span>
        </div>
      </aside>
    </div>`;
  }

  function placeholder(title, text) {
    return `<div class="page-head">
      <span class="eyebrow"><span class="dot" style="--c:var(--yellow)"></span>COMING NEXT</span>
      <h1>${title}</h1><p>${text}</p></div>
      <div class="card soon"><h3>Being built.</h3><p>This page plugs into the exported data next.</p>
      <a class="btn btn-yellow btn-sm" href="#/home">${icon("home")}Back home</a></div>`;
  }

  const ROUTES = {
    home: { crumb: "HOME", render: home, mount: async () => window.bindPaper(view) },
    search: { crumb: "SEARCH", render: () => SearchPage.render(), mount: (p) => SearchPage.mount(p), unmount: () => SearchPage.unmount() },
    lab: { crumb: "ABLATION LAB", render: () => LabPage.render(), mount: () => LabPage.mount() },
    how: { crumb: "HOW IT WORKS", render: () => HowPage.render() },
    report: { crumb: "REPORT", render: (sub) => ReportPage.render(sub), mount: () => ReportPage.mount() },
  };

  let current = null;
  function route() {
    const [path, qs] = (location.hash.replace(/^#\/?/, "") || "home").split("?");
    const [name, sub] = path.split("/");
    const r = ROUTES[name] || ROUTES.home;
    if (current && current.unmount) current.unmount();
    current = r;
    document.querySelectorAll(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === (ROUTES[name] ? name : "home")));
    $("#crumb").textContent = r.crumb + (sub ? ` · CH ${String(sub).padStart(2, "0")}` : "");
    view.innerHTML = r.render(sub);
    document.querySelectorAll(".side-chaps a").forEach((a) => a.classList.toggle("active", name === "report" && a.dataset.ch === String(sub)));
    $("#sidebar").classList.remove("open");
    window.scrollTo(0, 0);
    countUp(view);
    if (r.mount) r.mount(new URLSearchParams(qs || "")).catch((e) => console.error(e));
  }
  window.addEventListener("hashchange", route);

  // CCTV-style clock in the top bar: each page is "a camera"
  const CAMS = { home: "01", search: "02", lab: "03", how: "04", report: "05" };
  function tick() {
    const name = (location.hash.replace(/^#\/?/, "") || "home").split("?")[0].split("/")[0];
    const t = new Date(), p = (n) => String(n).padStart(2, "0");
    const el = document.getElementById("clock");
    if (el) el.textContent = `CAM ${CAMS[name] || "01"} · ${p(t.getHours())}:${p(t.getMinutes())}:${p(t.getSeconds())}`;
  }
  tick(); setInterval(tick, 1000);

  // ---------------------------------------------------------------- keyboard
  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    const k = e.key.toLowerCase();
    if (k === "d") toggleTheme();
    else if (k === "l") location.hash = "#/lab";
    else if (k === "r") location.hash = "#/search?random&t=" + Date.now();
  });
  $("#menu-btn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));

  // ---------------------------------------------------------------- lock
  async function showLock() {
    $("#lock").hidden = false;
    $("#lock-input").value = "";
    setTimeout(() => $("#lock-input").focus(), 50);
  }
  $("#lock-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const ok = await Data.unlock($("#lock-input").value);
    if (ok) { $("#lock").hidden = true; $("#lock-err").hidden = true; await afterUnlock(); }
    else {
      $("#lock-err").hidden = false;
      const card = $(".lock-card");
      card.classList.remove("shake"); void card.offsetWidth; card.classList.add("shake");
    }
  });
  $("#lock-btn").addEventListener("click", () => {
    if (!Data.manifest || !Data.manifest.encrypted) return;
    Data.lock();
    showLock();
  });

  async function afterUnlock() {
    try { window.META = Data.ready ? await Data.json("meta.json") : null; } catch (e) { window.META = null; }
    if (window.META && $("#side-runs")) $("#side-runs").textContent = window.META.runs.length;
    route();
  }

  // ---------------------------------------------------------------- start
  (async () => {
    await Data.init();
    if (Data.needsPassword) { route(); showLock(); }
    else await afterUnlock();
    if (!Data.manifest.encrypted) $("#lock-btn").hidden = true;
  })();
})();
