/* Borderless Interactive SVG Charts & Scroll Animations — PyRUA-Coder Blog */
(function () {
  const D = window.BLOG_DATA;
  const C = D.palette;
  const NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs = {}, text = "") {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
    if (text !== "") n.textContent = text;
    return n;
  }

  function anim(node, cls, delayMs) {
    if (cls) node.classList.add(cls);
    if (delayMs !== undefined) node.style.setProperty("--d", `${delayMs}ms`);
    return node;
  }

  // PEAR / SANA sharp square bar (flat bottom on axis, crisp 90-degree corners)
  function barPath(x, y, w, h) {
    const yB = y + h;
    return `M${x},${yB}V${y}H${x + w}V${yB}Z`;
  }

  // PEAR-authentic vertical delta (.drop): always placed OUTSIDE bars; dashed .lvl (optional lvlBefore) + solid .dr + .dh + .dl
  function pearDrop(svg, { xFrom, xArrow, yBase, yTarget, label, side = "right", col = C.ours, fs = 11, delay = 0, lvlBefore = null }) {
    const up = yTarget < yBase, span = Math.abs(yTarget - yBase);
    if (xFrom !== null && xFrom !== undefined) {
      const lg = anim(el("g", { class: "drop" }), "", delay);
      const xEnd = side === "left" ? xArrow - 3 : xArrow + 3;
      lg.appendChild(el("path", { class: "lvl", d: `M${xFrom} ${yBase}H${xEnd}`, stroke: col, "stroke-dasharray": "2.5 2.5", "stroke-width": 1.15, fill: "none", opacity: 0.78 }));
      if (lvlBefore) svg.insertBefore(lg, lvlBefore);
      else svg.appendChild(lg);
    }
    const g = anim(el("g", { class: "drop" }), "", delay);
    if (span >= 10) {
      const yStart = up ? yBase - 2.5 : yBase + 2.5;
      const yEnd = up ? yTarget + 5.5 : yTarget - 5.5;
      g.appendChild(el("path", { class: "dr", d: `M${xArrow} ${yStart}V${yEnd}`, stroke: col, pathLength: 1 }));
    }
    const yTip = span < 6.5 ? (up ? yBase - 6.0 : yBase + 6.0) : yTarget;
    const tri = up
      ? `M${xArrow} ${yTip}l-3.2 5.6h6.4z`
      : `M${xArrow} ${yTip}l-3.2-5.6h6.4z`;
    g.appendChild(el("path", { class: "dh", d: tri, fill: col }));
    if (label) {
      const tx = side === "left" ? xArrow - 5.5 : xArrow + 5.5;
      const anc = side === "left" ? "end" : "start";
      const ty = span < 6.5 ? (up ? yBase - 0.5 : yBase + 6.8) : (yBase + yTarget) / 2 + 3.8;
      g.appendChild(el("text", { class: "dl", x: tx, y: ty, "text-anchor": anc, "font-size": fs, "font-weight": 680, fill: col }, label));
    }
    svg.appendChild(g);
  }

  // PEAR-authentic horizontal solid animated delta arrow
  function pearHorizDrop(svg, xFrom, xTo, y, label, opts = {}) {
    const col = opts.col || C.ours, delay = opts.delay || 0, left = xTo < xFrom;
    const g = anim(el("g", { class: "drop" }), "", delay);
    const xEnd = left ? xTo + 6 : xTo - 6;
    g.appendChild(el("path", { class: "dr", d: `M${xFrom} ${y}H${xEnd}`, stroke: col, pathLength: 1 }));
    const tri = left
      ? `M${xTo} ${y}l6.2-3.5v7.0z`
      : `M${xTo} ${y}l-6.2-3.5v7.0z`;
    g.appendChild(el("path", { class: "dh", d: tri, fill: col }));
    if (label) {
      g.appendChild(el("text", { class: "dl", x: (xFrom + xTo) / 2, y: y - 7, "text-anchor": "middle", "font-size": opts.fs || 10.8, "font-weight": 680, fill: col }, label));
    }
    svg.appendChild(g);
  }

  // Global floating tooltip
  const tip = document.getElementById("tip");
  function bindTip(node, html) {
    node.style.cursor = "pointer";
    node.addEventListener("mouseenter", (e) => {
      tip.innerHTML = html;
      tip.classList.add("show");
      moveTip(e);
    });
    node.addEventListener("mousemove", moveTip);
    node.addEventListener("mouseleave", () => tip.classList.remove("show"));
  }
  function moveTip(e) {
    const pad = 14;
    let x = e.clientX + pad, y = e.clientY + pad;
    const r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 10) x = e.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 10) y = e.clientY - r.height - pad;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }

  // §2.2 Perception Stack Ablation — 2-Panel PEAR-style Multi-Model Trajectory Chart
  function renderHarnessAblations() {
    const P = D.perceptionAblation;
    if (!P) return;
    const styleOf = (name) => {
      if (name.includes("Qwen3.8")) return { short: "Qwen3.8-27B (xhigh)", col: C.ours, w: 2.6, r: 4.1, dash: "none", hero: true };
      if (name.includes("6.2"))     return { short: "GPT-6.2 Astra (high)", col: "#3E3E3E", w: 2.0, r: 3.5, dash: "none", hero: false };
      if (name.includes("6.1"))     return { short: "GPT-6.1 Sol (high)", col: "#9E9E9E", w: 1.85, r: 3.3, dash: "5 3", hero: false };
      return { short: "GPT-6 Astra (high)", col: "#6E6E6E", w: 2.0, r: 3.5, dash: "none", hero: false };
    };
    const drawPanel = (hostId, rows, maxY, ticks) => {
      const host = document.getElementById(hostId);
      if (!host || !rows.length) return;
      host.classList.add("rl-curve");
      const W = 556, H = 266, m = { l: 34, r: 214, t: 22, b: 34 };
      const pw = W - m.l - m.r, ph = H - m.t - m.b;
      const sx = (j) => m.l + (j / 3) * pw;
      const sy = (v) => m.t + ph - (v / maxY) * ph;
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });

      ticks.forEach((v) => {
        const y = sy(v);
        svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: v === 0 ? C.axis : C.grid }));
        svg.appendChild(el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", "font-size": 12, fill: C.mute }, String(v)));
      });
      P.steps.forEach((st, j) => {
        const x = sx(j);
        svg.appendChild(el("line", { x1: x, y1: m.t, x2: x, y2: m.t + ph, stroke: C.grid, "stroke-dasharray": "2.5 3", opacity: 0.85 }));
        svg.appendChild(el("text", { x, y: H - m.b + 20, "text-anchor": "middle", "font-size": 12.4, "font-weight": j === 3 ? 650 : 520, fill: j === 3 ? C.ink : C.mute }, st));
      });

      const endLabels = [];
      const seriesMeta = rows.map((r) => ({ r, s: styleOf(r.model) }));
      seriesMeta.forEach(({ r, s }, ri) => {
        const pts = r.sr.map((v, j) => `${sx(j).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
        const pl = el("polyline", { points: pts, fill: "none", stroke: s.col, "stroke-width": s.w, "stroke-dasharray": s.dash, "stroke-linecap": "round", "stroke-linejoin": "round" });
        if (s.dash === "none") { pl.setAttribute("pathLength", "100"); anim(pl, "anim-line", ri * 65); }
        else anim(pl, "anim-dash", ri * 65);
        svg.appendChild(pl);

        r.sr.forEach((v, j) => {
          const cx = sx(j), cy = sy(v);
          svg.appendChild(anim(el("circle", { cx, cy, r: s.r, fill: s.col, stroke: "#F4F5F2", "stroke-width": 1.3 }), "anim-pt", 90 + j * 45 + ri * 30));
          if (s.hero && j < 3) {
            svg.appendChild(anim(el("text", {
              x: cx, y: cy - 9, "text-anchor": "middle", "font-size": 11.6, "font-weight": 700, fill: s.col,
              "paint-order": "stroke", stroke: "#F4F5F2", "stroke-width": 3, "stroke-linejoin": "round",
            }, v.toFixed(1)), "anim-v", 130 + j * 45));
          }
        });
        endLabels.push({ yRaw: sy(r.sr[3]), y: sy(r.sr[3]), s, endVal: r.sr[3], startVal: r.sr[0] });
      });

      // Resolve vertical label spacing cleanly on the right margin
      endLabels.sort((a, b) => a.y - b.y);
      const minGap = 22;
      for (let i = 1; i < endLabels.length; i++) {
        if (endLabels[i].y - endLabels[i - 1].y < minGap) endLabels[i].y = endLabels[i - 1].y + minGap;
      }
      if (endLabels[endLabels.length - 1].y > m.t + ph - 3) {
        endLabels[endLabels.length - 1].y = m.t + ph - 3;
        for (let i = endLabels.length - 2; i >= 0; i--) {
          if (endLabels[i + 1].y - endLabels[i].y < minGap) endLabels[i].y = endLabels[i + 1].y - minGap;
        }
      }
      endLabels.forEach((lb, li) => {
        const xDot = sx(3), xTxt = xDot + 11;
        if (Math.abs(lb.y - lb.yRaw) > 2.5) {
          svg.appendChild(anim(el("path", { d: `M${xDot + 4} ${lb.yRaw}L${xTxt - 3} ${lb.y}`, stroke: lb.s.col, "stroke-width": 0.9, opacity: 0.55, fill: "none" }), "anim-v", 240));
        }
        svg.appendChild(anim(el("text", {
          x: xTxt, y: lb.y + 4.2, "text-anchor": "start", "font-size": lb.s.hero ? 12.4 : 11.8,
          "font-weight": lb.s.hero ? 720 : 580, fill: lb.s.col,
        }, `${lb.s.short} (${lb.endVal.toFixed(1)})`), "anim-v", 220 + li * 30));
      });

      // Vertical hover crosshair snapping cleanly across Full -> -SAM3 -> -Depth -> -Calib
      const xh = el("line", { class: "xh", x1: m.l, x2: m.l, y1: m.t, y2: m.t + ph });
      svg.appendChild(xh);
      const xhDots = seriesMeta.map(({ s }) => {
        const d = el("circle", { class: "xh-dot", r: s.hero ? 5.6 : 4.8, fill: s.col, stroke: "#fff", "stroke-width": 1.8 });
        svg.appendChild(d);
        return d;
      });
      const hit = el("rect", { class: "hit", x: m.l - 14, y: m.t, width: pw + 28, height: ph, fill: "transparent" });
      const scrub = (e) => {
        const rect = svg.getBoundingClientRect();
        const xSvg = ((e.clientX - rect.left) / rect.width) * W;
        const j = Math.max(0, Math.min(3, Math.round(((xSvg - m.l) / pw) * 3)));
        const cx = sx(j);
        xh.setAttribute("x1", cx.toFixed(1));
        xh.setAttribute("x2", cx.toFixed(1));
        seriesMeta.forEach(({ r }, idx) => {
          xhDots[idx].setAttribute("cx", cx.toFixed(1));
          xhDots[idx].setAttribute("cy", sy(r.sr[j]).toFixed(1));
        });
        host.classList.add("hover");
        const ordered = [...seriesMeta].sort((a, b) => b.r.sr[j] - a.r.sr[j]);
        const listHtml = ordered.map(({ r, s }) => {
          const dFull = r.sr[j] - r.sr[0];
          const deltaTxt = j === 0 ? "" : ` <span style="opacity:.72">(${dFull >= 0 ? "+" : "−"}${Math.abs(dFull).toFixed(1)})</span>`;
          const nameHtml = s.hero ? `<b style="color:#F5B5B5">${s.short}</b>` : `<span>${s.short}</span>`;
          return `<i style="width:7px;height:7px;border-radius:50%;background:${s.col};display:inline-block"></i>${nameHtml}<span class="tm" style="text-align:right">${r.sr[j].toFixed(1)}%${deltaTxt}</span>`;
        }).join("");
        tip.innerHTML = `<b>${rows[0].bench}, ${P.stepNames[j]}</b><div style="margin-top:5px;display:grid;grid-template-columns:auto 1fr auto;gap:3px 9px;align-items:center">${listHtml}</div>`;
        tip.classList.add("show");
        moveTip(e);
      };
      hit.addEventListener("pointermove", scrub);
      hit.addEventListener("pointerdown", scrub);
      hit.addEventListener("pointerleave", () => { host.classList.remove("hover"); tip.classList.remove("show"); });
      svg.appendChild(hit);
      host.appendChild(svg);
    };

    drawPanel("fig3-libpro", P.rows.filter((r) => !r.rd), 88, [0, 20, 40, 60, 80]);
    drawPanel("fig3-rd", P.rows.filter((r) => r.rd), 68, [0, 20, 40, 60]);
  }

  // §3.2 Figure 8: Left = Overall Multi-Sim RL Reward (0-1, PEAR vertical hover crosshair)
  function renderRlPanels() {
    const host = document.getElementById("fig-rl-mix");
    const R = D.rlCurves;
    if (host && R && R.sm) {
      host.classList.add("rl-curve");
      const W = 398, H = 262, m = { l: 34, r: 34, t: 22, b: 36 };
      const pw = W - m.l - m.r, ph = H - m.t - m.b;
      const n = R.sm.length, maxStep = Math.max(180, n * R.stepsPerRollout);
      const sx = (step) => m.l + (step / maxStep) * pw;
      const sy = (v) => m.t + ph - v * ph;
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });

      [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const y = sy(v);
        svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: v === 0 ? C.axis : C.grid }));
        svg.appendChild(el("text", { x: m.l - 6, y: y + 3.5, "text-anchor": "end", "font-size": 11.2, fill: C.mute }, String(v)));
      });
      for (let st = 0; st <= maxStep; st += 130) {   // 12-06: 390 steps (it195), ticks 0/130/260/390
        svg.appendChild(el("text", { x: sx(st), y: H - m.b + 17, "text-anchor": "middle", "font-size": 11.2, fill: C.mute }, String(st)));
      }
      svg.appendChild(el("text", { x: m.l + pw / 2, y: H - 4, "text-anchor": "middle", "font-size": 11.6, fill: C.mute }, "Optimizer step"));

      const rawPts = R.raw.map((v, i) => `${sx((i + 1) * R.stepsPerRollout).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
      svg.appendChild(anim(el("polyline", { points: rawPts, fill: "none", stroke: C.ours, "stroke-width": 1.25, "stroke-opacity": 0.25, "stroke-linejoin": "round" }), "anim-dash", 40));
      const smPts = R.sm.map((v, i) => `${sx((i + 1) * R.stepsPerRollout).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
      const pl = el("polyline", { points: smPts, fill: "none", stroke: C.ours, "stroke-width": 2.5, "stroke-linecap": "round", "stroke-linejoin": "round" });
      pl.setAttribute("pathLength", "100");
      svg.appendChild(anim(pl, "anim-line", 60));

      const x0 = sx(R.stepsPerRollout), y0 = sy(R.sm[0]);
      const x1 = sx(n * R.stepsPerRollout), y1 = sy(R.sm[n - 1]);
      svg.appendChild(anim(el("circle", { cx: x0, cy: y0, r: 3.6, fill: C.ours, stroke: "#F4F5F2", "stroke-width": 1.5 }), "anim-pt", 120));
      svg.appendChild(anim(el("circle", { cx: x1, cy: y1, r: 4.1, fill: C.ours, stroke: "#F4F5F2", "stroke-width": 1.6 }), "anim-pt", 240));
      svg.appendChild(anim(el("text", { x: x0 + 6, y: y0 + 15, "text-anchor": "start", "font-size": 12, "font-weight": 700, fill: C.ink, "paint-order": "stroke", stroke: "#F4F5F2", "stroke-width": 3 }, R.sm[0].toFixed(2)), "anim-v", 140));
      svg.appendChild(anim(el("text", { x: x1 + 6, y: y1 + 3.5, "text-anchor": "start", "font-size": 12.4, "font-weight": 740, fill: C.ours, "paint-order": "stroke", stroke: "#F4F5F2", "stroke-width": 3 }, R.sm[n - 1].toFixed(2)), "anim-v", 260));

      const xh = el("line", { class: "xh", x1: m.l, x2: m.l, y1: m.t, y2: m.t + ph });
      const dPt = el("circle", { class: "xh-dot", r: 4.4, fill: C.ours, stroke: "#fff", "stroke-width": 1.7 });
      svg.appendChild(xh); svg.appendChild(dPt);

      const hit = el("rect", { class: "hit", x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" });
      const scrub = (e) => {
        const r = svg.getBoundingClientRect();
        const stepFloat = (((e.clientX - r.left) / r.width) * W - m.l) / pw * maxStep;
        const idx = Math.max(0, Math.min(n - 1, Math.round(stepFloat / R.stepsPerRollout) - 1));
        const st = (idx + 1) * R.stepsPerRollout, cx = sx(st);
        xh.setAttribute("x1", cx.toFixed(1)); xh.setAttribute("x2", cx.toFixed(1));
        dPt.setAttribute("cx", cx.toFixed(1)); dPt.setAttribute("cy", sy(R.sm[idx]).toFixed(1));
        host.classList.add("hover");
        tip.innerHTML = `<b>Step ${st}</b><br>` +
          `Smoothed reward <span class="tm">${R.sm[idx].toFixed(3)}</span>, this rollout <span class="tm">${R.raw[idx].toFixed(3)}</span><br>` +
          `<span style="opacity:.8">LIBERO ${R.libRaw[idx].toFixed(3)}, RoboDojo ${R.rdRaw[idx].toFixed(3)}</span>`;
        tip.classList.add("show");
        moveTip(e);
      };
      hit.addEventListener("pointermove", scrub);
      hit.addEventListener("pointerdown", scrub);
      hit.addEventListener("pointerleave", () => { host.classList.remove("hover"); tip.classList.remove("show"); });
      svg.appendChild(hit);
      host.appendChild(svg);
    }

    // Right panel: compact 3-bar progression + outside-right RL gain arrow + horizontal dashed GPT-6 Astra reference
    const hEval = document.getElementById("fig-rl-eval");
    if (hEval && D.rlInDomainEval) {
      const rows = D.rlInDomainEval;
      const W = 622, H = 262, m = { l: 30, r: 10, t: 22, b: 36 };
      const pw = W - m.l - m.r, ph = H - m.t - m.b, maxY = 92;
      const sy = (v) => m.t + ph - (v / maxY) * ph;
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });
      [0, 25, 50, 75].forEach((v) => {
        const y = sy(v);
        svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: v === 0 ? C.axis : C.grid }));
        svg.appendChild(el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", "font-size": 11.6, fill: C.mute }, String(v)));
      });
      const grpStep = pw / rows.length, bw = 30, bgap = 4, refCol = "#3B556E";
      const oaiD = "M22.2819 9.8211a5.9847 5.9847 0 0 0-.5157-4.9108 6.0462 6.0462 0 0 0-6.5098-2.9A6.0651 6.0651 0 0 0 4.9807 4.1818a5.9847 5.9847 0 0 0-3.9977 2.9 6.0462 6.0462 0 0 0 .7427 7.0966 5.98 5.98 0 0 0 .511 4.9107 6.051 6.051 0 0 0 6.5146 2.9001A5.9847 5.9847 0 0 0 13.2599 24a6.0557 6.0557 0 0 0 5.7718-4.2058 5.9894 5.9894 0 0 0 3.9977-2.9001 6.0557 6.0557 0 0 0-.7475-7.0729zm-9.022 12.6081a4.4755 4.4755 0 0 1-2.8764-1.0408l.1419-.0804 4.7783-2.7582a.7948.7948 0 0 0 .3927-.6813v-6.7369l2.02 1.1686a.071.071 0 0 1 .038.052v5.5826a4.504 4.504 0 0 1-4.4945 4.4944zm-9.6607-4.1254a4.4708 4.4708 0 0 1-.5346-3.0137l.142.0852 4.783 2.7582a.7712.7712 0 0 0 .7806 0l5.8428-3.3685v2.3324a.0804.0804 0 0 1-.0332.0615L9.74 19.9502a4.4992 4.4992 0 0 1-6.1408-1.6464zM2.3408 7.8956a4.485 4.485 0 0 1 2.3655-1.9728V11.6a.7664.7664 0 0 0 .3879.6765l5.8144 3.3543-2.0201 1.1685a.0757.0757 0 0 1-.071 0l-4.8303-2.7865A4.504 4.504 0 0 1 2.3408 7.872zm16.5963 3.8558L13.1038 8.364 15.1192 7.2a.0757.0757 0 0 1 .071 0l4.8303 2.7913a4.4944 4.4944 0 0 1-.6765 8.1042v-5.6772a.79.79 0 0 0-.407-.667zm2.0107-3.0231l-.142-.0852-4.7735-2.7818a.7759.7759 0 0 0-.7854 0L9.409 9.2297V6.8974a.0662.0662 0 0 1 .0284-.0615l4.8303-2.7866a4.4992 4.4992 0 0 1 6.6802 4.66zM8.3065 12.863l-2.02-1.1638a.0804.0804 0 0 1-.038-.0567V6.0742a4.4992 4.4992 0 0 1 7.3757-3.4537l-.142.0805L8.704 5.459a.7948.7948 0 0 0-.3927.6813zm1.0976-2.3654l2.602-1.4998 2.6069 1.4998v2.9994l-2.5974 1.4997-2.6067-1.4997Z";
      rows.forEach((d, i) => {
        const x0 = m.l + grpStep * i + 20, dl = i * 85;
        const xs = [x0, x0 + bw + bgap, x0 + 2 * (bw + bgap)];
        const eps = parseInt(d.sub, 10);
        const bars = [
          { lbl: "Base model, direct decoding", v: d.base, fill: C.base },
          { lbl: "After SFT", v: d.sft, fill: C.sft },
          { lbl: "After RL", v: d.rl, fill: C.ours },
        ];
        let sftBar = null;
        bars.forEach((b, bi) => {
          const x = xs[bi], y = sy(b.v), h = Math.max(3, m.t + ph - y);
          const r = anim(el("path", { d: barPath(x, y, bw, h), fill: b.fill }), "bar-v", dl + bi * 35);
          bindTip(r, `<b>${d.bench}</b><br>${b.lbl}: <span class="tm">${b.v.toFixed(1)}%</span> of ${eps} episodes`);
          svg.appendChild(r);
          if (bi === 1) sftBar = r;
          const inside = bi === 1 || (bi === 2 && d.rl <= d.gpt6);
          const ly = inside ? y + 15.5 : y - 6;
          const fill = inside ? "#FFFFFF" : (bi === 2 ? C.ours : C.mute);
          svg.appendChild(anim(el("text", {
            x: x + bw / 2, y: ly, "text-anchor": "middle",
            "font-size": bi === 2 ? 12 : (bi === 1 ? 11.4 : 11),
            "font-weight": bi === 2 ? 730 : (bi === 1 ? 660 : 500), fill,
          }, b.v.toFixed(1)), "anim-v", dl + bi * 35));
        });
        pearDrop(svg, {
          xFrom: xs[0] + bw, xArrow: xs[2] + bw + 9, yBase: sy(d.base), yTarget: sy(d.rl),
          label: `+${(d.rl - d.base).toFixed(1)}`, side: "right", col: C.ours, fs: 11.8, delay: dl + 115, lvlBefore: sftBar,
        });
        const yG = sy(d.gpt6), lx1 = xs[0] + 14.5, lx2 = xs[2] + bw + 2.5;
        const gRef = anim(el("g"), "anim-v", dl + 95);
        gRef.appendChild(el("line", { x1: lx1, y1: yG, x2: lx2, y2: yG, stroke: "#FFFFFF", "stroke-width": 3.4, opacity: 0.88 }));
        gRef.appendChild(el("line", { x1: lx1, y1: yG, x2: lx2, y2: yG, stroke: refCol, "stroke-width": 1.9, "stroke-dasharray": "5 3" }));
        const gIcon = el("g", { transform: `translate(${(xs[0] - 1.5).toFixed(1)},${(yG - 6.8).toFixed(1)}) scale(0.5667)` });
        gIcon.appendChild(el("path", { d: oaiD, fill: refCol }));
        gRef.appendChild(gIcon);
        gRef.appendChild(el("text", { x: xs[0] + 16.5, y: yG - 5.5, "text-anchor": "start", "font-size": 11.8, "font-weight": 700, fill: refCol }, d.gpt6.toFixed(1)));
        const delta = d.rl - d.gpt6, dStr = `${delta >= 0 ? "+" : "−"}${Math.abs(delta).toFixed(1)} pt`;
        const src = d.gpt6Src.replace(/\s*\([\d.]+%\)$/, "");
        const hit = el("rect", { x: xs[0] - 2, y: yG - 8, width: lx2 - (xs[0] - 2), height: 16, fill: "transparent" });
        bindTip(hit, `<b>${d.bench}, GPT-6 Astra</b><br><span class="tm">${d.gpt6.toFixed(d.gpt6 === 22.48 ? 2 : 1)}%</span>, ${src}${d.bench === "RoboDojo" ? "" : `<br>RL minus GPT-6 Astra: <span class="tm">${dStr}</span>`}`);  // RoboDojo: leaderboard, another episode set
        gRef.appendChild(hit);
        svg.appendChild(gRef);
        const cx = xs[1] + bw / 2;
        svg.appendChild(el("text", { x: cx, y: H - m.b + 18, "text-anchor": "middle", "font-size": 12.8, "font-weight": 660, fill: C.ink }, d.bench));
      });
      hEval.appendChild(svg);
    }
  }

  // §3.3 Figure 9 Left: 5-Benchmark Success Rate vs. PEAR (tight pairs + PEAR outside-right rising arrows)
  function renderSuccessVsPear() {
    const host = document.getElementById("fig-sr-cmp");
    if (!host || !D.tokenCompare) return;
    const rows = D.tokenCompare;
    const W = 508, H = 264, m = { l: 30, r: 6, t: 28, b: 36 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b, maxV = 90;
    const sy = (v) => m.t + ph - (v / maxV) * ph;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });

    [0, 25, 50, 75].forEach((v) => {
      const y = sy(v);
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: v === 0 ? C.axis : C.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", "font-size": 11.2, fill: C.mute }, String(v)));
    });

    const step = pw / rows.length, bw = 18, gap = 4;
    rows.forEach((d, i) => {
      const gx = m.l + step * i + 6, dl = i * 75;
      const xPear = gx, xOurs = gx + bw + gap, cx = gx + bw + gap / 2;
      const yPear = sy(d.pearSr), hPear = Math.max(3, m.t + ph - yPear);
      const yOurs = sy(d.oursSr), hOurs = Math.max(3, m.t + ph - yOurs);
      const rPear = anim(el("path", { d: barPath(xPear, yPear, bw, hPear, 3), fill: C.pear }), "bar-v", dl);
      bindTip(rPear, `<b>PEAR, ${d.bench}</b><br>Success <span class="tm">${d.pearSr.toFixed(1)}%</span><br>Tokens per episode <span class="tm">${d.pear.toLocaleString()}</span>`);
      svg.appendChild(rPear);
      svg.appendChild(anim(el("text", { x: xPear + bw / 2 - 1.5, y: yPear - 5, "text-anchor": "middle", "font-size": 10.6, "font-weight": 480, fill: C.mute }, d.pearSr.toFixed(1)), "anim-v", dl));

      const rOurs = anim(el("path", { d: barPath(xOurs, yOurs, bw, hOurs, 3), fill: C.ours }), "bar-v", dl + 55);
      bindTip(rOurs, `<b>PyRUA-Coder 1.0, ${d.bench}</b><br>Success <span class="tm">${d.oursSr.toFixed(1)}%</span>${d.srDelta ? ` (${d.srDelta} pt over PEAR)` : ""}<br>Tokens per episode <span class="tm">${d.ours.toLocaleString()}</span>`);
      svg.appendChild(rOurs);
      svg.appendChild(anim(el("text", { x: xOurs + bw / 2 + 1.5, y: yOurs - 5, "text-anchor": "middle", "font-size": 11, "font-weight": 680, fill: C.ink }, d.oursSr.toFixed(1)), "anim-v", dl + 55));

      if (d.srDelta) {
        const xArr = xOurs + bw + 6;
        pearDrop(svg, { xFrom: xPear + bw, xArrow: xArr, yBase: yPear, yTarget: yOurs, label: d.srDelta, side: "right", col: C.ours, fs: 11, delay: dl + 40, lvlBefore: rOurs });
      }
      svg.appendChild(el("text", { x: cx, y: H - m.b + 17, "text-anchor": "middle", "font-size": 11.6, "font-weight": 620, fill: C.ink }, d.short || d.bench));
    });
    host.appendChild(svg);
  }

  // §3.3 Figure 9 Right: 5-Benchmark Generated Tokens vs. PEAR (tight pairs + PEAR outside-right downward arrows)
  function renderTokenEfficiency() {
    const host = document.getElementById("fig-tok-cmp");
    if (!host || !D.tokenCompare) return;
    const rows = D.tokenCompare;
    const W = 508, H = 264, m = { l: 34, r: 24, t: 28, b: 36 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b, maxT = 200000;
    const sy = (t) => m.t + ph - (t / maxT) * ph;
    const fmtK = (t) => (t / 1000).toFixed(1) + "k";
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });

    [0, 50000, 100000, 150000, 200000].forEach((v) => {
      const y = sy(v);
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: v === 0 ? C.axis : C.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", "font-size": 11.2, fill: C.mute }, v === 0 ? "0" : (v / 1000) + "k"));
    });

    const step = pw / rows.length, bw = 18, gap = 4;
    rows.forEach((d, i) => {
      const gx = m.l + step * i + 6, dl = i * 75;
      const xPear = gx, xOurs = gx + bw + gap, cx = gx + bw + gap / 2;
      const yOurs = sy(d.ours), hOurs = Math.max(4, m.t + ph - yOurs);

      const rOurs = anim(el("path", { d: barPath(xOurs, yOurs, bw, hOurs, 3), fill: C.ours }), "bar-v", dl + 55);
      bindTip(rOurs, `<b>PyRUA-Coder 1.0, ${d.bench}</b><br>Tokens per episode <span class="tm">${d.ours.toLocaleString()}</span>${d.ratio ? ` (${d.ratio} fewer)` : ""}<br>Success <span class="tm">${d.oursSr.toFixed(1)}%</span>`);

      if (d.pear !== null && d.pear !== undefined) {
        const yPear = sy(d.pear), hPear = Math.max(4, m.t + ph - yPear);
        const rPear = anim(el("path", { d: barPath(xPear, yPear, bw, hPear, 3), fill: C.pear }), "bar-v", dl);
        bindTip(rPear, `<b>PEAR, ${d.bench}</b><br>Tokens per episode <span class="tm">${d.pear.toLocaleString()}</span><br>Success <span class="tm">${d.pearSr.toFixed(1)}%</span>`);
        svg.appendChild(rPear);
        svg.appendChild(anim(el("text", { x: xPear + bw / 2, y: yPear - 5, "text-anchor": "middle", "font-size": 10.4, "font-weight": 480, fill: C.mute }, fmtK(d.pear)), "anim-v", dl));
        svg.appendChild(rOurs);
        svg.appendChild(anim(el("text", { x: xOurs + bw / 2, y: yOurs - 5, "text-anchor": "middle", "font-size": 10.6, "font-weight": 680, fill: C.ink }, fmtK(d.ours)), "anim-v", dl + 55));

        const xArr = xOurs + bw + 8;
        pearDrop(svg, { xFrom: xPear + bw, xArrow: xArr, yBase: yPear, yTarget: yOurs, label: d.ratio, side: "right", col: C.ours, fs: 11, delay: dl + 40 });
      } else {
        const nr = el("text", { x: xPear + bw / 2, y: m.t + ph - 8, "text-anchor": "middle", "font-size": 10.4, "font-style": "italic", fill: C.mute }, "N/R*");
        bindTip(nr, `<b>PEAR (xhigh, paper), ${d.bench}</b><br>Paper reports 37.3% SR without per-episode token count. Base Qwen3.8 xhigh uses 126.4k tok/ep.`);
        svg.appendChild(nr);
        svg.appendChild(rOurs);
        svg.appendChild(anim(el("text", { x: xOurs + bw / 2, y: yOurs - 5, "text-anchor": "middle", "font-size": 10.6, "font-weight": 680, fill: C.ink }, fmtK(d.ours)), "anim-v", dl + 55));
      }

      svg.appendChild(el("text", { x: cx, y: H - m.b + 17, "text-anchor": "middle", "font-size": 11.6, "font-weight": 620, fill: C.ink }, d.short || d.bench));
    });
    host.appendChild(svg);
  }

  // §3.3 Controlled SFT Ablation: Inline # Comments vs. AST-Stripped Plain Code (Epoch 3)
  function renderNotesAblation() {
    const host = document.getElementById("fig4-notes");
    if (!host || !D.sftCommentsAblation) return;
    const rows = D.sftCommentsAblation;
    const W = 860, H = 252, m = { l: 42, r: 42, t: 28, b: 30 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const step = pw / rows.length, bw = 34;
    const sy = (v) => m.t + ph - (v / 86) * ph;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });

    const oodX = m.l + step * 3 + 10;
    svg.appendChild(el("rect", { x: oodX, y: m.t - 10, width: W - m.r - oodX + 34, height: ph + 10, rx: 0, fill: "#F2F2F2", opacity: 1 }));
    svg.appendChild(el("line", { x1: oodX, y1: m.t - 10, x2: oodX, y2: m.t + ph, stroke: "#B5B5B5", "stroke-dasharray": "4 3", "stroke-width": 1.1 }));
    svg.appendChild(el("text", { x: m.l + step * 1.5, y: m.t - 14, "text-anchor": "middle", "font-size": 11.4, "font-weight": 560, fill: C.mute }, "In-Domain"));
    svg.appendChild(el("text", { x: oodX + (W - m.r - oodX + 30) / 2, y: m.t - 14, "text-anchor": "middle", "font-size": 11.4, "font-weight": 620, fill: C.ours }, "Unseen Benchmarks"));

    [0, 20, 40, 60, 80].forEach((v) => {
      const y = sy(v);
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r + 30, y2: y, stroke: v === 0 ? C.axis : C.grid }));
      svg.appendChild(el("text", { x: m.l - 7, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: C.mute }, String(v)));
    });
    rows.forEach((d, i) => {
      const cx = m.l + step * (i + 0.5) - 6, diff = d.notes - d.plain, dl = i * 75;
      const eps = parseInt(d.sub, 10);
      const bars = [
        { v: d.plain, tok: d.pTok, col: C.base, dx: -bw / 2 - 2.5, lbl: "without RCR" },
        { v: d.notes, tok: d.nTok, col: C.ours, dx: bw / 2 + 2.5, lbl: "with RCR" },
      ];
      let notesBarNode = null;
      bars.forEach((b, bi) => {
        const h = Math.max(3, (b.v / 86) * ph), y = sy(b.v);
        const r = anim(el("path", { d: barPath(cx + b.dx - bw / 2, y, bw, h, 3), fill: b.col }), "bar-v", dl + bi * 45);
        bindTip(r, `<b>${d.bench}, ${b.lbl}</b><br><span class="tm">${b.v.toFixed(1)}%</span> of ${eps} episodes<br><span class="tm">${b.tok.toLocaleString()}</span> tokens per episode`);
        svg.appendChild(r);
        if (bi === 1) notesBarNode = r;
        svg.appendChild(anim(el("text", { x: cx + b.dx, y: y - 5, "text-anchor": "middle", "font-size": 10.6, "font-weight": bi === 1 ? 680 : 450, fill: bi === 1 ? C.ink : C.mute }, b.v.toFixed(1)), "anim-v", dl + bi * 45));
      });
      // Arrows only where the gap is visible; sub-point in-domain gaps read from the two bar labels.
      if (diff >= 2) {
        const xFrom = cx + bars[0].dx + bw / 2;
        const xArrow = cx + bars[1].dx + bw / 2 + 9;
        pearDrop(svg, { xFrom, xArrow, yBase: sy(d.plain), yTarget: sy(d.notes), label: `+${diff.toFixed(1)}`, side: "right", col: C.ours, fs: 11.4, delay: dl + 40, lvlBefore: notesBarNode });
      }
      svg.appendChild(el("text", { x: cx, y: H - m.b + 16, "text-anchor": "middle", "font-size": 11.8, "font-weight": 660, fill: C.ink }, d.bench));
    });
    host.appendChild(svg);
  }

  // §3.4 Zero-Shot Transfer: PEAR Figure 7 Style (Base grey -> SFT pale-outlined -> RL solid, shared Base dashed level + 2 left rising arrows)
  function renderHBars(hostId, rows, maxY) {
    const host = document.getElementById(hostId);
    if (!host || !rows || rows.length < 3) return;
    const W = 440, H = 236, m = { l: 34, r: 22, t: 24, b: 30 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const sy = (v) => m.t + ph - (v / maxY) * ph;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });
    for (let v = 0; v <= maxY; v += 20) {
      const y = sy(v);
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: v === 0 ? C.axis : C.grid }));
      svg.appendChild(el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", "font-size": 11.2, fill: C.mute }, String(v)));
    }
    const bw = 48, cxs = [m.l + 60, m.l + pw / 2 + 4, W - m.r - 50];
    let sftBar = null;
    rows.forEach((d, i) => {
      const cx = cxs[i], y = sy(d.sr), h = Math.max(4, m.t + ph - y), dl = i * 80;
      const isRl = d.grp === "ours", isSft = d.grp === "oursMid", lbl = isRl ? "RL" : (isSft ? "SFT" : "Base");
      const fill = isRl ? C.ours : (isSft ? C.sft : C.base);
      const r = anim(el("path", { d: barPath(cx - bw / 2, y, bw, h), fill }), "bar-v", dl);
      bindTip(r, `<b>${isRl ? "After RL" : (isSft ? "After SFT" : "Base model, direct decoding")}</b><br>Success <span class="tm">${d.sr.toFixed(1)}%</span>${d.tok && d.tok !== "—" ? `<br>Tokens per episode <span class="tm">${d.tok}</span>` : ""}`);
      svg.appendChild(r);
      if (isSft) sftBar = r;
      svg.appendChild(anim(el("text", {
        x: cx, y: y - 6, "text-anchor": "middle", "font-size": isRl ? 11.6 : 10.8,
        "font-weight": isRl ? 720 : (isSft ? 600 : 480), fill: isRl ? C.ink : C.mute,
      }, d.sr.toFixed(1)), "anim-v", dl));
      svg.appendChild(el("text", { x: cx, y: H - m.b + 18, "text-anchor": "middle", "font-size": 12.4, "font-weight": isRl ? 700 : 560, fill: C.ink }, lbl));
    });
    // Shared dashed baseline from Base passing behind SFT bar to RL arrow (exact PEAR Fig 6)
    const yB = sy(rows[0].sr), xA1 = cxs[1] - bw / 2 - 9, xA2 = cxs[2] - bw / 2 - 9;
    const lg = anim(el("g", { class: "drop" }), "", 110);
    lg.appendChild(el("path", { class: "lvl", d: `M${cxs[0] + bw / 2} ${yB}H${xA2 + 2}`, stroke: C.ours, "stroke-dasharray": "2.5 2.5", "stroke-width": 1.15, fill: "none", opacity: 0.72 }));
    svg.insertBefore(lg, sftBar);
    pearDrop(svg, { xFrom: null, xArrow: xA1, yBase: yB, yTarget: sy(rows[1].sr), label: `+${(rows[1].sr - rows[0].sr).toFixed(1)}`, side: "left", col: C.oursMid, fs: 11.0, delay: 130 });
    pearDrop(svg, { xFrom: null, xArrow: xA2, yBase: yB, yTarget: sy(rows[2].sr), label: `+${(rows[2].sr - rows[0].sr).toFixed(1)}`, side: "left", col: C.ours, fs: 11.4, delay: 180 });
    host.appendChild(svg);
  }

  // §4.1 Left: MTP Speculative Decoding Acceptance Length (tokens/step)
  function renderMtpAccept() {
    const host = document.getElementById("fig9-mtp");
    if (!host || !D.mtpAccept) return;
    const rows = D.mtpAccept, rowH = 50, divGap = 14, m = { l: 132, r: 88, t: 10, b: 28 };
    const extraGap = rows.filter((d) => d.dividerBefore).length * divGap;
    const W = 468, H = m.t + m.b + rows.length * rowH + extraGap;
    const pw = W - m.l - m.r, sx = (v) => m.l + (v / 8.5) * pw;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });
    [0, 2, 4, 6, 8].forEach((v) => {
      const x = sx(v);
      svg.appendChild(el("line", { x1: x, y1: m.t, x2: x, y2: H - m.b, stroke: v === 0 ? C.axis : C.grid }));
      svg.appendChild(el("text", { x, y: H - 8, "text-anchor": "middle", "font-size": 11.2, fill: C.mute }, String(v)));
    });
    let yOff = 0;
    rows.forEach((d, i) => {
      if (d.dividerBefore) {
        const yDiv = m.t + i * rowH + yOff + divGap / 2 - 2;
        svg.appendChild(el("line", { x1: 6, y1: yDiv, x2: W - 6, y2: yDiv, stroke: "#BDBDBD", "stroke-width": 1.0, "stroke-dasharray": "3.5 2.5" }));
        yOff += divGap;
      }
      const y = m.t + i * rowH + yOff + 10, bh = 24, isOurs = d.grp === "ours", isSft = d.grp === "sft", dl = i * 75;
      const col = isOurs ? C.ours : (isSft ? C.sft : C.base);
      svg.appendChild(el("text", {
        x: m.l - 10, y: d.subLabel ? y + 11 : y + 16, "text-anchor": "end", "font-size": 11.4,
        "font-weight": isOurs ? 720 : 540, fill: isOurs ? C.ours : C.ink,
      }, d.name));
      if (d.subLabel) {
        svg.appendChild(el("text", {
          x: m.l - 10, y: y + 23, "text-anchor": "end", "font-size": 9.2, fill: C.mute,
        }, d.subLabel));
      }
      const r = anim(el("rect", { x: m.l, y, width: Math.max(8, sx(d.val) - m.l), height: bh, rx: 0, fill: col }), "bar-h", dl);
      bindTip(r, `<b>${d.name}</b><br><span class="tm">${d.txt} tok/step</span><br>${d.sub}`);
      svg.appendChild(r);
      svg.appendChild(anim(el("text", {
        x: sx(d.val) + 8, y: y + 16, "font-size": 11.2,
        "font-weight": i > 0 ? 700 : 520, fill: isOurs ? C.ours : (isSft ? C.ink : C.mute),
      }, d.txt), "anim-v", dl));
    });
    host.appendChild(svg);
  }

  // §4.1 Right: Turn Latency (GPT-6 Astra, PEAR, PyRUA-Coder 1.0). A dashed line marks our time; under each slower bar an
  // arrow runs back to it, labelled with the speedup, as in the
  // teaser's panel (b). Rows are taller than the MTP chart's to fit the arrows.
  function renderEdgeLatency() {
    const host = document.getElementById("fig9-latency");
    if (!host || !D.edgeLatency || D.edgeLatency.length < 2) return;
    // 12-05: rows may form groups (one per GPU class). A non-ours row's arrow points back to the "ours" row named by its
    // `to` (default: the first "ours" row); `gapBefore` adds space above a row that starts a new group.
    // 12-09: the name column grew 132 -> 166 for "Ours (RTX 4090, 48 GB)" (151 px in the blog font) (the 48 GB card said in the label, as in the paper)
    const rows = D.edgeLatency, rowH = 58, bh = 24, gap = 16, m = { l: 166, r: 34, t: 10, b: 28 };
    const ys = [];
    rows.forEach((d, i) => ys.push(i === 0 ? m.t + 9 : ys[i - 1] + (rows[i - 1].grp === "ours" ? bh + 14 : rowH) + (d.gapBefore ? gap : 0)));
    const W = 450, H = ys[ys.length - 1] + bh + 12 + m.b;
    const vmax = 24, pw = W - m.l - m.r, sx = (v) => m.l + (v / vmax) * pw;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "rise" });
    [0, 6, 12, 18, 24].forEach((v) => {
      const x = sx(v);
      svg.appendChild(el("line", { x1: x, y1: m.t, x2: x, y2: H - m.b, stroke: v === 0 ? C.axis : C.grid }));
      svg.appendChild(el("text", { x, y: H - 8, "text-anchor": "middle", "font-size": 11.2, fill: C.mute }, v + " s"));
    });
    const firstOurs = rows.find((d) => d.grp === "ours");
    const target = (d) => (d.to ? rows.find((r) => r.name === d.to) : firstOurs);
    rows.forEach((d, i) => {
      const ours = target(d), xo = ours ? sx(ours.sec) : 0;
      const y = ys[i], isOurs = d.grp === "ours", dl = i * 75;
      const col = isOurs ? C.ours : (C[d.grp] || C.pear);
      const val = d.txt || (d.sec + " s");                // 12-06: `txt` shows two decimals; speedups use the exact `sec`
      svg.appendChild(el("text", {
        x: m.l - 10, y: y + 16, "text-anchor": "end", "font-size": 11.4,
        "font-weight": isOurs ? 720 : 540, fill: isOurs ? C.ours : C.ink,
      }, d.name));
      const r = anim(el("rect", { x: m.l, y, width: Math.max(8, sx(d.sec) - m.l), height: bh, rx: 0, fill: col }), "bar-h", dl);
      bindTip(r, `<b>${d.name}</b><br><span class="tm">${val} / turn</span><br>${d.tok.split(" · ").join("<br>")}`);
      svg.appendChild(r);
      svg.appendChild(anim(el("text", {
        x: sx(d.sec) + 8, y: y + 16, "font-size": 11.2,
        "font-weight": isOurs ? 740 : 520, fill: isOurs ? C.ours : C.mute,
      }, val), "anim-v", dl));
      if (ours && !isOurs) {                                   // the arrow back to our time, with the speedup over it
        const ya = y + bh + 22, x1 = sx(d.sec), x2 = xo + 1;
        const lab = `${Math.round(d.sec / ours.sec)}× faster`, short = x1 - x2 < 86;
        const g = anim(el("g", {}), "anim-v", dl + 140);
        g.appendChild(el("line", { x1, y1: ya, x2: x2 + 7, y2: ya, stroke: C.ours, "stroke-width": 1.6 }));
        g.appendChild(el("polygon", { points: `${x2},${ya} ${x2 + 8},${ya - 4} ${x2 + 8},${ya + 4}`, fill: C.ours }));
        g.appendChild(el("text", {                             // a short arrow carries its label beside it, not over it
          x: short ? x1 + 8 : (x1 + x2) / 2, y: short ? ya + 4 : ya - 7, "text-anchor": short ? "start" : "middle",
          "font-size": 11.4, "font-weight": 720, fill: C.ours,
        }, lab));
        svg.appendChild(g);
      }
    });
    rows.forEach((o, j) => {                                   // a dashed line at each of our times, from its group's first row
      if (o.grp !== "ours") return;
      const firstPointing = rows.findIndex((d) => d.grp !== "ours" && target(d) === o);
      if (firstPointing < 0) return;
      svg.appendChild(anim(el("line", {
        x1: sx(o.sec), y1: ys[firstPointing] - 6, x2: sx(o.sec), y2: ys[j], stroke: C.ours, "stroke-width": 1.2, "stroke-dasharray": "3,3",
      }), "anim-v", 220));
    });
    host.appendChild(svg);
  }

  // PEAR-style Scroll-Triggered Chart Reveal Observer
  function initScrollReveal() {
    const svgs = Array.from(document.querySelectorAll("svg.rise"));
    if (!svgs.length) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window)) {
      svgs.forEach((s) => s.classList.add("in"));
      return;
    }
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting && en.intersectionRatio >= 0.06) en.target.classList.add("in");
        else if (!en.isIntersecting) en.target.classList.remove("in");
      });
    }, { threshold: [0, 0.06] });
    svgs.forEach((s) => {
      const r = s.getBoundingClientRect();
      if (r.top < window.innerHeight * 0.92 && r.bottom > 0) s.classList.add("in");
      io.observe(s);
    });
  }

  // Sticky TOC Scroll-Spy + Top Header Shadow + Draft/Final Toggle + BibTeX Copy
  function initChrome() {
    if (D.FINAL_MODE) document.documentElement.classList.add("final");
    const topEl = document.querySelector(".top");
    if (topEl) {
      const onScroll = () => topEl.classList.toggle("scrolled", window.scrollY > 10);
      window.addEventListener("scroll", onScroll, { passive: true });
      onScroll();
    }
    const mBtn = document.getElementById("mode-toggle");
    if (mBtn) {
      const sync = () => { mBtn.textContent = document.documentElement.classList.contains("final") ? "Preview: Final" : "Preview: Draft (Notices)"; };
      sync();
      mBtn.onclick = () => { document.documentElement.classList.toggle("final"); sync(); };
    }
    const cBtn = document.getElementById("copy-bib");
    if (cBtn) {
      cBtn.onclick = () => {
        navigator.clipboard?.writeText(document.getElementById("bib-code").textContent).catch(() => {});
        cBtn.textContent = "Copied!";
        setTimeout(() => (cBtn.textContent = "Copy"), 1600);
      };
    }
    const openDetailsForHash = () => {
      const id = window.location.hash.slice(1);
      if (!id) return;
      const target = document.getElementById(id);
      if (!target) return;
      const det = target.tagName === "DETAILS" ? target : target.closest("details");
      if (det && !det.open) {
        det.open = true;
        requestAnimationFrame(() => target.scrollIntoView({ behavior: "smooth", block: "start" }));
      }
    };
    window.addEventListener("hashchange", openDetailsForHash);
    openDetailsForHash();
    const links = Array.from(document.querySelectorAll(".toc a"));
    const targets = links.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
    if ("IntersectionObserver" in window && targets.length) {
      const io = new IntersectionObserver((entries) => {
        entries.forEach((en) => {
          if (en.isIntersecting) {
            const id = "#" + en.target.id;
            links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === id));
          }
        });
      }, { rootMargin: "-15% 0px -70% 0px" });
      targets.forEach((t) => io.observe(t));
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    initChrome();
    renderHarnessAblations();
    renderRlPanels();
    renderSuccessVsPear();
    renderTokenEfficiency();
    renderNotesAblation();
    renderHBars("fig7-robolab", D.robolab, 66);
    renderHBars("fig7-robotwin", D.robotwin, 66);
    renderMtpAccept();
    renderEdgeLatency();
    initScrollReveal();
  });
})();
