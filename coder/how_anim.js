(function () {
  "use strict";
  const root = document.getElementById("how-anim-root");
  const D = window.RD_DEMO;
  if (!root || !D) return;

  // Identical decode speed (220 tok/s) on BOTH rows using 100% real RoboDojo traces
  const TOK_RATE = 220;
  const SCALE_MAX = 60000;
  const PEAR_TURNS = D.pear.turns.map((t) => Object.assign({}, t));
  const OURS_TURNS = D.ours.turns.map((t) => Object.assign({}, t));
  const [P_COLS, P_ROWS] = D.pear.grid;
  const [O_COLS, O_ROWS] = D.ours.grid;

  let ptCur = 0;
  PEAR_TURNS.forEach((tr) => {
    tr.obs0 = ptCur; tr.obs1 = ptCur + 0.35;
    tr.thk0 = tr.obs1; tr.thk1 = tr.thk0 + tr.tok / TOK_RATE;
    tr.act0 = tr.thk1; tr.moveS = 1.60; tr.act1 = tr.act0 + 0.15 + tr.moveS;
    ptCur = tr.act1;
  });
  const PEAR_DONE_S = ptCur;

  let otCur = 0;
  OURS_TURNS.forEach((tr) => {
    tr.chars = tr.lines.reduce((a, s) => a + s.length, 0);
    tr.obs0 = otCur; tr.obs1 = otCur + 0.35;
    tr.gen0 = tr.obs1; tr.gen1 = tr.gen0 + tr.tok / TOK_RATE;
    tr.exec0 = tr.gen1;
    tr.execS = tr.envSteps > 0 ? Math.max(1.5, tr.envSteps * 0.22) : (tr.tool === "finish" ? 0.35 : 0.75);
    tr.exec1 = tr.exec0 + tr.execS;
    otCur = tr.exec1;
  });
  const OURS_DONE_S = otCur;
  const CYCLE_S = PEAR_DONE_S + 4.0;
  const RATIO = (D.pear.totalTok / D.ours.totalTok).toFixed(1);
  const SPEEDUP = (PEAR_DONE_S / OURS_DONE_S).toFixed(1);
  const OURS_MARK_PCT = ((OURS_DONE_S / CYCLE_S) * 100).toFixed(2);

  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function setSprite(el, frame, cols, rows, maxF) {
    const f = clamp(Math.round(frame), 0, maxF);
    const c = f % cols, r = Math.floor(f / cols);
    el.style.backgroundPosition = `${(c / Math.max(1, cols - 1) * 100).toFixed(4)}% ${(r / Math.max(1, rows - 1) * 100).toFixed(4)}%`;
  }
  function escHtml(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function escThink(s, cursor) {
    return escHtml(s).replace(/&lt;(\/?think)&gt;/g, '<span class="tk-tag">&lt;$1&gt;</span>') + (cursor ? '<span class="ha-cur t"></span>' : "");
  }
  function fmtJson(raw) {
    return escHtml(raw)
      .replace(/("[^"]+")(?=\s*:)/g, '<span class="jk">$1</span>')
      .replace(/:\s*(-?\d+(?:\.\d+)?)/g, ': <span class="jv">$1</span>');
  }
  function fmtHeroLine(raw) {
    const e = escHtml(raw);
    if (e.trim().startsWith("#")) return `<span class="cm">${e}</span>`;
    return e
      .replace(/(&quot;[^&]*&quot;|"[^"]*"|'[^']*')/g, '<span class="st">$1</span>')
      .replace(/\b(robo\.\w+)\b/g, '<span class="fn">$1</span>')
      .replace(/\b(if|for|in|print|not)\b/g, '<span class="kw">$1</span>');
  }
  function stageHTML(id, ours) {
    const cls = ours ? "ours" : "pear";
    const acc = ours ? "#8C0000" : "#8C95A1";
    const fill = ours ? "#8C0000" : "#4B5563";
    const tcol = "#FFFFFF";
    return `<div class="ha-stage"><div class="ha-spr ${cls}" id="${id}-spr"></div>
      <svg class="ha-ov" viewBox="0 0 400 300" aria-hidden="true">
        <g id="${id}-ok" opacity="0">
          <rect x="12" y="12" width="166" height="32" rx="16" fill="${fill}"/>
          <text id="${id}-okt" x="95" y="33" text-anchor="middle" fill="${tcol}" font-size="14.5" font-weight="700" font-family="monospace"></text>
        </g>
        <rect id="${id}-scan" x="0" y="-22" width="400" height="20" fill="${acc}" opacity="0"/>
      </svg></div>`;
  }

  root.innerHTML = `
    <div class="ha-top">
      <div class="ha-title">
        <span class="ha-task-k">Task:</span>
        <span class="ha-task">"${escHtml(D.task)}"</span>
      </div>
      <div class="ha-ctls">
        <span class="ha-clk"><b id="ha-clk">0.0 s</b></span>
        <button class="ha-btn" id="ha-spd" type="button">4×</button>
        <button class="ha-btn" id="ha-play" type="button">Pause</button>
        <button class="ha-btn" id="ha-rep" type="button">Replay</button>
      </div>
    </div>
    <div class="ha-race">
      <div class="ha-race-meta">
        <span><b>PyRUA-Coder 1.0 finishes at ${OURS_DONE_S.toFixed(1)} s (${SPEEDUP}× faster)</b></span>
        <span>PEAR finishes at ${PEAR_DONE_S.toFixed(0)} s</span>
      </div>
      <div class="ha-prog" id="ha-prog" title="Click to scrub timeline">
        <i id="ha-prog-i"></i>
        <span class="ha-prog-ours" id="ha-prog-o" style="width:0%"></span>
        <span class="ha-prog-mark" style="left:${OURS_MARK_PCT}%" title="PyRUA-Coder finishes at ${OURS_DONE_S.toFixed(1)} s"></span>
      </div>
    </div>
    <div class="ha-row pear">
      <div class="ha-rh">
        <div class="ha-who"><b>PEAR (EEF as Action)</b></div>
        <div class="ha-metrics"><span class="ha-stat wait" id="p-st">Thinking</span></div>
      </div>
      <div class="ha-cols pear-grid">
        <div class="ha-card" id="p-c-bot"><div class="ha-ck"><span>Robot</span></div>${stageHTML("p-a", false)}</div>
        <div class="ha-bridge">
          <div class="ha-arr fwd" id="p-fw"><span>Observe</span><i></i></div>
          <div class="ha-arr bwd" id="p-bw"><i></i><span>Execute</span></div>
        </div>
        <div class="ha-card" id="p-c-thk">
          <div class="ha-ck"><span>&lt;think&gt;</span><span id="p-thk-n">0 tok</span></div>
          <div class="ha-think" id="p-thk-wrap">
            <div class="ha-think-scroll" id="p-thk-scr"><div class="ha-think-in" id="p-thk-txt"></div></div>
            <div class="tk-bar"><i id="p-thk-bar"></i></div>
          </div>
        </div>
        <div class="ha-card" id="p-c-act">
          <div class="ha-ck"><span>Action</span></div>
          <div class="ha-json"><div id="p-js-txt"></div><span class="ha-jnote" id="p-js-note">1 move</span></div>
        </div>
      </div>
      <div class="ha-ctx">
        <div class="ha-ctx-l">Tokens</div>
        <div class="ha-ctx-bar" id="p-ctx-bar">${PEAR_TURNS.map((p, i) => `<div class="ha-seg pear-t ${i % 2 ? "alt" : ""}" id="p-s${i}" title="Turn ${i + 1}: ${p.tok.toLocaleString()} tok (${p.note})"></div>`).join("")}</div>
        <div class="ha-ctx-tot" id="p-ctx-tot">0 tok</div>
      </div>
    </div>
    <div class="ha-row ours">
      <div class="ha-rh">
        <div class="ha-who"><b>PyRUA-Coder 1.0 (Code as Action)</b></div>
        <div class="ha-metrics"><span class="ha-stat hot" id="o-st">Python + # comments</span></div>
      </div>
      <div class="ha-cols ours-grid">
        <div class="ha-card" id="o-c-bot"><div class="ha-ck"><span>Robot</span></div>${stageHTML("o-a", true)}</div>
        <div class="ha-bridge">
          <div class="ha-arr fwd" id="o-fw"><span>Observe</span><i></i></div>
          <div class="ha-arr bwd" id="o-bw"><i></i><span>Execute</span></div>
        </div>
        <div class="ha-card" id="o-c-code">
          <div class="ha-ck"><span>Code (# comments + action chunk)</span><span id="o-tok-n">0 tok</span></div>
          <div class="ha-code-box" id="o-code-wrap">
            <div class="ha-code-scroll" id="o-code-scr"><div class="ha-lines" id="o-lines"></div></div>
          </div>
        </div>
      </div>
      <div class="ha-ctx">
        <div class="ha-ctx-l" style="color:var(--c-ours)">Tokens</div>
        <div class="ha-ctx-bar">
          ${OURS_TURNS.map((o, i) => `<div class="ha-seg ours-t ${i % 2 ? "alt" : ""}" id="o-s${i}" title="Turn ${i + 1}: ${o.tok} tok (${o.note})"></div>`).join("")}
          <span class="ha-tok-note" id="o-note"></span>
        </div>
        <div class="ha-ctx-tot" id="o-ctx-tot">0 tok</div>
      </div>
    </div>`;

  const $ = (id) => document.getElementById(id);
  const SPDS = [4, 1, 10];
  let spdIdx = 0, tSec = 0, playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches, lastT = null, curOurs = -1;
  if (!playing) tSec = OURS_DONE_S + 2.0;

  let pearBarW = 700, lastPThkKey = "", lastPActKey = "", lastPFrame = -1, lastOFrame = -1;
  let lastOCodeKey = "", lastOExec = -99, oLineTops = [], oLineBots = [], oScrH = 180, oScrollWant = 0;
  const lastPSeg = PEAR_TURNS.map(() => -1), lastOSeg = OURS_TURNS.map(() => -1);
  function measureBars() { pearBarW = Math.max(200, $("p-ctx-bar").clientWidth || 700); }
  window.addEventListener("resize", measureBars, { passive: true });
  measureBars();

  function setScan(id, frac) {
    const el = $(id);
    if (frac <= 0 || frac >= 1) { el.setAttribute("opacity", "0"); return; }
    el.setAttribute("y", (frac * 300 - 16).toFixed(1));
    el.setAttribute("opacity", "0.42");
  }
  function lit(id, on) { $(id).classList.toggle("lit", !!on); }
  function mountOurs(idx) {
    if (curOurs === idx) return;
    curOurs = idx; lastOCodeKey = ""; lastOExec = -99; oScrollWant = 0;
    const tr = OURS_TURNS[idx];
    $("o-lines").innerHTML = tr.lines.map((raw, i) => `<div class="ha-ln" id="ol-${i}">${fmtHeroLine(raw) || "&nbsp;"}</div>`).join("");
    const scr = $("o-code-scr");
    oScrH = scr.clientHeight || 180;
    oLineTops = tr.lines.map((_, i) => $("ol-" + i).offsetTop);
    oLineBots = tr.lines.map((_, i) => oLineTops[i] + $("ol-" + i).offsetHeight);
    tr.lines.forEach((_, i) => { $("ol-" + i).innerHTML = "&nbsp;"; });
    scr.scrollTop = 0;
    $("o-code-wrap").classList.remove("scrolled");
  }

  function renderCodeStream(lines, charsShown, totalChars, execIdx, instant) {
    const remInit = Math.round(clamp(charsShown, 0, totalChars));
    const streaming = remInit > 0 && remInit < totalChars;
    const codeKey = `${curOurs}|${remInit}|${streaming ? 1 : 0}`;
    if (codeKey !== lastOCodeKey) {
      lastOCodeKey = codeKey;
      let rem = remInit, placedCur = false, lastShown = -1;
      lines.forEach((raw, i) => {
        const el = $("ol-" + i);
        if (rem <= 0) { el.innerHTML = "&nbsp;"; return; }
        const take = Math.min(raw.length, rem);
        rem -= take; lastShown = i;
        let out = fmtHeroLine(raw.slice(0, take));
        if (streaming && !placedCur && (take < raw.length || rem === 0)) {
          out += '<span class="ha-cur"></span>'; placedCur = true;
        }
        el.innerHTML = out || "&nbsp;";
      });
      if (streaming && lastShown >= 0) {
        oScrollWant = Math.max(0, (oLineBots[lastShown] || 0) - oScrH + 16);
      }
    }
    const activeLine = streaming ? -1 : execIdx;
    if (activeLine !== lastOExec) {
      if (lastOExec >= 0 && $("ol-" + lastOExec)) $("ol-" + lastOExec).classList.remove("act");
      if (activeLine >= 0 && $("ol-" + activeLine)) {
        $("ol-" + activeLine).classList.add("act");
        oScrollWant = Math.max(0, (oLineTops[activeLine] || 0) - oScrH * 0.42);
      }
      lastOExec = activeLine;
    }
    const scr = $("o-code-scr");
    if (instant || Math.abs(oScrollWant - scr.scrollTop) < 1.2) scr.scrollTop = oScrollWant;
    else scr.scrollTop += (oScrollWant - scr.scrollTop) * 0.22;
    $("o-code-wrap").classList.toggle("scrolled", scr.scrollTop > 12);
  }

  function renderPear(t) {
    const doneAll = t >= PEAR_DONE_S;
    let idx = PEAR_TURNS.length - 1;
    if (!doneAll) idx = Math.max(0, PEAR_TURNS.findIndex((tr) => t < tr.act1));
    const tr = PEAR_TURNS[idx];
    const inObs = !doneAll && t < tr.obs1;
    const inThk = !doneAll && t >= tr.thk0 && t < tr.thk1;
    const inAct = doneAll || t >= tr.act0;
    const curTok = inObs ? 0 : (inThk ? Math.min(tr.tok, Math.round((t - tr.thk0) * TOK_RATE)) : tr.tok);
    const frame = doneAll ? 14 : (inAct && (t - tr.act0) > 0.55 ? tr.f1 : tr.f0);

    let totTok = 0;
    PEAR_TURNS.forEach((p, i) => {
      const segTok = i < idx ? p.tok : (i === idx ? curTok : 0);
      totTok += segTok;
      if (segTok !== lastPSeg[i]) {
        lastPSeg[i] = segTok;
        const el = $("p-s" + i);
        el.style.display = segTok > 0 ? "flex" : "none";
        const pct = segTok / SCALE_MAX;
        el.style.width = `${(pct * 100).toFixed(2)}%`;
        el.textContent = (segTok >= 4200 && pct * pearBarW >= 48) ? `T${i + 1} ${(segTok / 1000).toFixed(1)}k` : "";
      }
    });
    $("p-ctx-tot").textContent = `${totTok.toLocaleString()} tok`;
    $("p-thk-n").textContent = `${curTok.toLocaleString()} tok`;
    $("p-thk-bar").style.width = `${(curTok / tr.tok * 100).toFixed(1)}%`;

    const frac = tr.tok > 0 ? clamp(curTok / tr.tok, 0, 1) : 1;
    const nChars = inObs ? 0 : Math.min(tr.prose.length, Math.max(inThk ? 7 : 0, Math.round(frac * tr.prose.length)));
    const thkKey = `${idx}|${nChars}|${inThk ? 1 : 0}`;
    if (thkKey !== lastPThkKey) {
      lastPThkKey = thkKey;
      const sliceStart = nChars > 2200 ? nChars - 2200 : 0;
      $("p-thk-txt").innerHTML = nChars > 0 ? escThink(tr.prose.slice(sliceStart, nChars), inThk) : "";
      const scr = $("p-thk-scr");
      scr.scrollTop = scr.scrollHeight;
      $("p-thk-wrap").classList.toggle("scrolled", sliceStart > 0 || scr.scrollTop > 2);
    }

    const actKey = `${idx}|${inAct ? 1 : 0}`;
    if (actKey !== lastPActKey) {
      lastPActKey = actKey;
      $("p-js-txt").innerHTML = inAct ? fmtJson(tr.json) : '<div class="ha-skel"><i></i><i></i><i></i></div><span class="ha-skel-lbl">Waiting...</span>';
      $("p-js-note").textContent = inAct ? tr.note : "1 move";
    }
    const pst = $("p-st");
    if (doneAll) { pst.className = "ha-stat done-pear"; pst.textContent = `Done in ${PEAR_DONE_S.toFixed(0)} s, 15 turns`; }
    else if (inAct) { pst.className = "ha-stat"; pst.textContent = `Turn ${idx + 1}/15: ${tr.note}`; }
    else { pst.className = "ha-stat wait"; pst.textContent = `Turn ${idx + 1}/15: thinking`; }

    const fInt = clamp(Math.round(frame), 0, D.pear.nFrames - 1);
    if (fInt !== lastPFrame) { lastPFrame = fInt; setSprite($("p-a-spr"), fInt, P_COLS, P_ROWS, D.pear.nFrames - 1); }
    setScan("p-a-scan", inObs ? (t - tr.obs0) / 0.35 : 0);
    $("p-a-ok").setAttribute("opacity", doneAll ? "1" : "0");
    if (doneAll) $("p-a-okt").textContent = `Done in ${PEAR_DONE_S.toFixed(0)} s`;
    $("p-fw").classList.toggle("on", inObs);
    $("p-bw").classList.toggle("on", inAct && !doneAll);
    lit("p-c-bot", inObs || (inAct && !doneAll)); lit("p-c-thk", inThk); lit("p-c-act", inAct && !doneAll);
  }

  function renderOurs(t, instant) {
    const doneAll = t >= OURS_DONE_S;
    let idx = OURS_TURNS.length - 1;
    if (!doneAll) idx = Math.max(0, OURS_TURNS.findIndex((tr) => t < tr.exec1));
    mountOurs(idx);
    const tr = OURS_TURNS[idx];
    const inObs = !doneAll && t < tr.obs1;
    const inGen = !doneAll && t >= tr.gen0 && t < tr.gen1;
    const inExec = !doneAll && t >= tr.exec0;
    const curTok = inObs ? 0 : (inGen ? Math.min(tr.tok, Math.round((t - tr.gen0) * TOK_RATE)) : tr.tok);
    const genFrac = tr.tok > 0 ? clamp(curTok / tr.tok, 0, 1) : 1;
    const execFrac = inExec ? clamp((t - tr.exec0) / tr.execS, 0, 1) : (doneAll ? 1 : 0);
    const frame = doneAll ? D.ours.nFrames - 1 : (inExec ? tr.f0 + execFrac * (tr.f1 - tr.f0) : tr.f0);

    let totTok = 0;
    OURS_TURNS.forEach((o, i) => {
      const segTok = i < idx ? o.tok : (i === idx ? curTok : 0);
      totTok += segTok;
      if (segTok !== lastOSeg[i]) {
        lastOSeg[i] = segTok;
        const el = $("o-s" + i);
        el.style.display = segTok > 0 ? "flex" : "none";
        el.style.width = `${Math.max(0.28, segTok / SCALE_MAX * 100).toFixed(2)}%`;
      }
    });
    $("o-ctx-tot").textContent = `${totTok.toLocaleString()} tok`;
    $("o-tok-n").textContent = `${curTok.toLocaleString()} tok`;
    $("o-note").textContent = doneAll
      ? `${OURS_TURNS.length} turns, ${RATIO}× fewer tokens, ${SPEEDUP}× faster`
      : (totTok > 0 ? `Turn ${idx + 1}/${OURS_TURNS.length}: Python with # comments` : "");

    const apiLines = [];
    tr.lines.forEach((ln, i) => { if (/\brobo\./.test(ln)) apiLines.push(i); });
    const execLine = inExec && apiLines.length ? apiLines[Math.min(apiLines.length - 1, Math.floor(execFrac * apiLines.length))] : -1;
    renderCodeStream(tr.lines, inObs ? 0 : genFrac * tr.chars, tr.chars, execLine, instant);

    const ost = $("o-st");
    if (doneAll) {
      ost.className = "ha-stat done-ours";
      const waitS = Math.max(0, Math.min(PEAR_DONE_S, t) - OURS_DONE_S);
      ost.textContent = t < PEAR_DONE_S
        ? `Done in ${OURS_DONE_S.toFixed(1)} s; PEAR still running (+${waitS.toFixed(0)} s)`
        : `Done in ${OURS_DONE_S.toFixed(1)} s, ${SPEEDUP}× faster`;
    } else if (inExec) {
      ost.className = "ha-stat hot"; ost.textContent = `Turn ${idx + 1}/9: ${tr.note}`;
    } else {
      ost.className = "ha-stat hot"; ost.textContent = `Turn ${idx + 1}/9: writing code`;
    }

    const fInt = clamp(Math.round(frame), 0, D.ours.nFrames - 1);
    if (fInt !== lastOFrame) { lastOFrame = fInt; setSprite($("o-a-spr"), fInt, O_COLS, O_ROWS, D.ours.nFrames - 1); }
    setScan("o-a-scan", inObs ? (t - tr.obs0) / 0.35 : 0);
    $("o-a-ok").setAttribute("opacity", doneAll ? "1" : "0");
    if (doneAll) $("o-a-okt").textContent = `Done in ${OURS_DONE_S.toFixed(1)} s`;
    $("o-fw").classList.toggle("on", inObs);
    $("o-bw").classList.toggle("on", inExec);
    lit("o-c-bot", inObs || inExec); lit("o-c-code", inGen || inExec);
  }

  function render(t, instant) {
    $("ha-clk").textContent = `${t.toFixed(1)} s`;
    $("ha-prog-i").style.width = `${(t / CYCLE_S * 100).toFixed(2)}%`;
    $("ha-prog-o").style.width = `${(Math.min(t, OURS_DONE_S) / CYCLE_S * 100).toFixed(2)}%`;
    renderPear(t); renderOurs(t, instant);
  }
  let inView = false, startedOnce = false;
  function tick(now) {
    if (lastT !== null && playing && inView) tSec = (tSec + ((now - lastT) / 1000) * SPDS[spdIdx]) % CYCLE_S;
    lastT = now; render(tSec, false); requestAnimationFrame(tick);
  }

  // fetch the sprite sheets only when the figure is about to scroll into view, so they do not compete with the hero video
  if ("IntersectionObserver" in window) {
    const near = new IntersectionObserver((entries) => {
      if (entries.some((en) => en.isIntersecting)) { root.classList.add("near"); near.disconnect(); }
    }, { rootMargin: "800px 0px" });
    near.observe(root);
  } else {
    root.classList.add("near");
  }

  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      const vis = entries.some((en) => en.isIntersecting);
      if (vis && !startedOnce) { startedOnce = true; tSec = 0; lastT = null; }
      inView = vis;
    }, { threshold: 0.25 });
    io.observe(root);
  } else {
    inView = true;
  }

  $("ha-play").addEventListener("click", () => { playing = !playing; $("ha-play").textContent = playing ? "Pause" : "Play"; });
  $("ha-rep").addEventListener("click", () => { tSec = 0; playing = true; inView = true; $("ha-play").textContent = "Pause"; render(0, true); });
  $("ha-spd").addEventListener("click", () => { spdIdx = (spdIdx + 1) % SPDS.length; $("ha-spd").textContent = `${SPDS[spdIdx]}×`; });
  $("ha-prog").addEventListener("click", (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    tSec = clamp((e.clientX - r.left) / r.width, 0, 1) * CYCLE_S;
    render(tSec, true);
  });
  $("ha-play").textContent = playing ? "Pause" : "Play";
  window.__howSeek = (sec) => { tSec = sec; playing = false; $("ha-play").textContent = "Play"; render(tSec, true); };
  render(tSec, true);
  requestAnimationFrame(tick);
})();
