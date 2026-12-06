/* =====================================================================================
   Charts in the site's own style: thick ink frames, square corners, mono labels.
   Bars and tables are plain HTML; line charts are SVG with a hover read-out.
   Series colours are used in a fixed order and every series also has a name label
   (legend) and, for lines, a dash pattern, so colour is never the only clue.
   ===================================================================================== */
window.Charts = (() => {
  const COL = ["var(--blue)", "var(--red)", "var(--ink)", "var(--green)"];
  const DASH = ["", "7 5", "2 4", "10 4 2 4"];
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
  const fmt = (v, d = 1) => (typeof v === "number" ? v.toFixed(d) : v);

  // ---------------------------------------------------------------- figure frame
  function figure(n, title, inner, caption) {
    return `<figure class="fig card">
      <figcaption class="fig-head"><span class="fig-n">FIG ${n}</span><span class="fig-t">${title}</span></figcaption>
      <div class="fig-body">${inner}</div>
      ${caption ? `<p class="fig-cap">${caption}</p>` : ""}
    </figure>`;
  }

  // ---------------------------------------------------------------- horizontal bars
  // rows: [{label, values: [v1, v2], hi: bool, note}], series: ["Rank-1", "mAP"]
  function bars({ rows, series = null, max = 100, unit = "", dec = 1, ref = null }) {
    const legend = series && series.length > 1
      ? `<div class="legend">${series.map((s, i) => `<span><i style="background:${COL[i]}"></i>${esc(s)}</span>`).join("")}</div>` : "";
    const body = rows.map((r) => {
      const vals = Array.isArray(r.values) ? r.values : [r.values];
      return `<div class="hb ${r.hi ? "hi" : ""} ${r.dim ? "dim" : ""}">
        <div class="hb-l">${r.label}${r.note ? `<small>${r.note}</small>` : ""}</div>
        <div class="hb-bars">${vals.map((v, i) => v == null ? "" : `<div class="hb-row" title="${esc(series ? series[i] : "")} ${fmt(v, dec)}${unit}">
          <div class="hb-track">${ref != null ? `<span class="hb-ref" style="left:${(ref / max) * 100}%"></span>` : ""}
          <span class="hb-fill" style="width:${Math.max(0.5, (v / max) * 100)}%;background:${vals.length > 1 ? COL[i] : (r.hi ? "var(--yellow)" : "var(--blue)")}"></span></div>
          <b>${fmt(v, dec)}${unit}</b></div>`).join("")}</div>
      </div>`;
    }).join("");
    return `${legend}<div class="hbars">${body}</div>${ref != null ? `<div class="hb-refnote">dashed line: ${esc(ref)}${unit}</div>` : ""}`;
  }

  // ---------------------------------------------------------------- vertical grouped columns (a ladder)
  function columns({ cats, series, data, max = 100, unit = "" }) {
    return `<div class="legend">${series.map((s, i) => `<span><i style="background:${COL[i]}"></i>${esc(s)}</span>`).join("")}</div>
    <div class="cols" style="--n:${cats.length}">${cats.map((c, j) => `<div class="col">
      <div class="col-bars">${series.map((s, i) => `<div class="col-bar" style="height:${(data[i][j] / max) * 100}%;background:${COL[i]}" title="${esc(s)}: ${fmt(data[i][j])}${unit}">
        <span>${fmt(data[i][j])}</span></div>`).join("")}</div>
      <div class="col-l">${c}</div></div>`).join("")}</div>`;
  }

  // ---------------------------------------------------------------- line chart (SVG + hover)
  let lcId = 0;
  function line({ series, xLabel = "", yLabel = "", xMin, xMax, yMin, yMax, hline = null, yTicks = 5, xTicks = 5, height = 260 }) {
    const W = 640, H = height, L = 46, R = 14, T = 12, B = 38;
    const xs = (x) => L + ((x - xMin) / (xMax - xMin)) * (W - L - R);
    const ys = (y) => T + (1 - (y - yMin) / (yMax - yMin)) * (H - T - B);
    const grid = [], id = `lc${++lcId}`;
    for (let i = 0; i <= yTicks; i++) {
      const v = yMin + ((yMax - yMin) * i) / yTicks, y = ys(v);
      grid.push(`<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" class="lc-grid"/><text x="${L - 8}" y="${y + 4}" class="lc-tick" text-anchor="end">${Math.round(v * 10) / 10}</text>`);
    }
    for (let i = 0; i <= xTicks; i++) {
      const v = xMin + ((xMax - xMin) * i) / xTicks, x = xs(v);
      grid.push(`<text x="${x}" y="${H - B + 18}" class="lc-tick" text-anchor="middle">${Math.round(v * 10) / 10}</text>`);
    }
    const paths = series.map((s, i) => {
      const d = s.points.map(([x, y], k) => `${k ? "L" : "M"}${xs(x).toFixed(1)},${ys(y).toFixed(1)}`).join("");
      return `<path d="${d}" fill="none" stroke="${COL[i]}" stroke-width="2.5" stroke-dasharray="${DASH[i]}" stroke-linejoin="round"/>`;
    }).join("");
    const hl = hline ? `<line x1="${L}" x2="${W - R}" y1="${ys(hline.y)}" y2="${ys(hline.y)}" class="lc-h"/>
      <text x="${W - R - 4}" y="${ys(hline.y) - 6}" class="lc-hl" text-anchor="end">${esc(hline.label)}</text>` : "";
    const data = esc(JSON.stringify({ series: series.map((s) => ({ name: s.name, points: s.points })), xLabel, xMin, xMax, yMin, yMax, W, H, L, R, T, B }));
    return `<div class="legend">${series.map((s, i) => `<span><svg width="26" height="10"><line x1="0" x2="26" y1="5" y2="5" stroke="${COL[i]}" stroke-width="3" stroke-dasharray="${DASH[i]}"/></svg>${esc(s.name)}</span>`).join("")}</div>
    <div class="lc" id="${id}" data-lc="${data}">
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img">
        ${grid.join("")}
        <line x1="${L}" x2="${L}" y1="${T}" y2="${H - B}" class="lc-axis"/><line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" class="lc-axis"/>
        ${hl}${paths}
        <line class="lc-cross" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/>
        <g class="lc-dots"></g>
        <text x="${(L + W - R) / 2}" y="${H - 4}" class="lc-lab" text-anchor="middle">${esc(xLabel)}</text>
        <text x="12" y="${(T + H - B) / 2}" class="lc-lab" text-anchor="middle" transform="rotate(-90 12 ${(T + H - B) / 2})">${esc(yLabel)}</text>
      </svg>
      <div class="lc-tip" hidden></div>
    </div>`;
  }

  function mount(root) {
    root.querySelectorAll(".lc[data-lc]").forEach((el) => {
      const o = JSON.parse(el.dataset.lc), svg = el.querySelector("svg"), tip = el.querySelector(".lc-tip");
      const cross = svg.querySelector(".lc-cross"), dots = svg.querySelector(".lc-dots");
      const xs = (x) => o.L + ((x - o.xMin) / (o.xMax - o.xMin)) * (o.W - o.L - o.R);
      const ys = (y) => o.T + (1 - (y - o.yMin) / (o.yMax - o.yMin)) * (o.H - o.T - o.B);
      const allX = [...new Set(o.series.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => a - b);
      el.addEventListener("pointermove", (e) => {
        const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * o.W;
        const xv = o.xMin + ((px - o.L) / (o.W - o.L - o.R)) * (o.xMax - o.xMin);
        const x = allX.reduce((b, v) => (Math.abs(v - xv) < Math.abs(b - xv) ? v : b), allX[0]);
        cross.setAttribute("x1", xs(x)); cross.setAttribute("x2", xs(x)); cross.setAttribute("visibility", "visible");
        const hits = o.series.map((s, i) => ({ s, i, p: s.points.find((p) => p[0] === x) })).filter((h) => h.p);
        dots.innerHTML = hits.map((h) => `<circle cx="${xs(x)}" cy="${ys(h.p[1])}" r="5" fill="var(--paper)" stroke="${COL[h.i]}" stroke-width="3"/>`).join("");
        tip.hidden = false;
        tip.innerHTML = `<b>${esc(o.xLabel || "")} ${x}</b>` + hits.map((h) => `<div><i style="background:${COL[h.i]}"></i>${esc(h.s.name)} <b>${fmt(h.p[1])}</b></div>`).join("");
        const left = (xs(x) / o.W) * r.width;
        tip.style.left = `${Math.min(r.width - 200, left + 12)}px`;
      });
      el.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); dots.innerHTML = ""; });
    });
  }

  // ---------------------------------------------------------------- tables
  function table({ head, rows, hi = [], note = "" }) {
    return `<div class="tbl-wrap"><table class="tbl">
      <thead><tr>${head.map((h, i) => `<th class="${i ? "num" : ""}">${h}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r, k) => `<tr class="${hi.includes(k) ? "hi" : ""} ${r.sub ? "sub" : ""}">${(r.cells || r).map((c, i) => `<td class="${i ? "num" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></div>${note ? `<p class="tbl-note">${note}</p>` : ""}`;
  }

  // ---------------------------------------------------------------- a flow of boxes (diagrams)
  function flow(steps) {
    return `<div class="flowline">${steps.map((s, i) => (i ? `<span class="fl-arrow">→</span>` : "") +
      `<div class="fl-box ${s.k || ""}"><span class="fl-k">${s.tag || ""}</span><b>${s.t}</b>${s.d ? `<small>${s.d}</small>` : ""}</div>`).join("")}</div>`;
  }

  return { figure, bars, columns, line, mount, table, flow };
})();
