// §5.3 Figures 11 and 12: one uncut take each of ten consecutive trials on the real dual-arm Franka (2026-12-05); the blog and the
// paper report only these ten per task, numbered 1-10 (user's decisions, 12-05).
// Figure 11, goal-image stacking: compare-1.MOV, 7/10 (tmp/blog-video-1127/stack/: make_stack.py, pieces.json, trials.json).
// Figure 12, clutter search: compare-2.MOV, the ten consecutive trials with the most successes, 8/10; trial 4 called finish
// holding the wrong toy, so the LED shows SUCCESS there but the row shows Failure (tmp/blog-video-1127/stack2/: make_search.py,
// pieces.json, trials.json, README.txt). Outcomes are judged from the video, not from the policy's report.
// Each file plays robot runs at 8x and the resets between them at 32x, with no cuts. The clock shows real time since the take
// began, mapped back through those speed changes; the row under the video fills in each trial's outcome when that trial ends.
// The corner card shows the image the policy was given; in Figure 12 it follows the trial's target (between trials: the next one).
// The bar under the video can be dragged, like the other players' .rt-prog (user, 12-05); clock, label, card and row follow a seek.
(function () {
  "use strict";
  // piece: [real start, real end] (s from the take's start), speed, output start (s), trial (1..10 or null), outcome, target key
  const TAKES = [{
    id: "stack-take", v: "20261205a", src: "/PyRUA-Coder.github.io/media/real/stack10.mp4", poster: "media/real/stack10.jpg", total: 1722.1, dur: 167.67,
    aria: "Ten consecutive goal-image stacking trials on the real dual-arm Franka, one uncut take, sped up", label: "Goal",
    goals: { "": ["media/real/stack10_goal.jpg", "Goal photo: a tower of purple, green, light blue and red blocks, bottom to top"] },
    pieces: [[0.0, 3.0, 8, 0.0, null, null, ""], [3.0, 142.9, 8, 0.375, 1, "failure", ""], [142.9, 166.0, 32, 17.8625, null, null, ""], [166.0, 284.1, 8, 18.5844, 2, "failure", ""], [284.1, 306.0, 32, 33.3469, null, null, ""], [306.0, 394.3, 8, 34.0312, 3, "success", ""], [394.3, 413.0, 32, 45.0688, null, null, ""], [413.0, 504.5, 8, 45.6531, 4, "success", ""], [504.5, 848.0, 32, 57.0906, null, null, ""], [848.0, 1083.5, 8, 67.825, 5, "failure", ""], [1083.5, 1107.0, 32, 97.2625, null, null, ""], [1107.0, 1200.4, 8, 97.9969, 6, "success", ""], [1200.4, 1221.0, 32, 109.6719, null, null, ""], [1221.0, 1338.0, 8, 110.3156, 7, "success", ""], [1338.0, 1356.0, 32, 124.9406, null, null, ""], [1356.0, 1450.0, 8, 125.5031, 8, "success", ""], [1450.0, 1468.0, 32, 137.2531, null, null, ""], [1468.0, 1581.6, 8, 137.8156, 9, "success", ""], [1581.6, 1602.0, 32, 152.0156, null, null, ""], [1602.0, 1722.1, 8, 152.6531, 10, "success", ""]],
  }, {
    id: "search-take", v: "20261205a", src: "/PyRUA-Coder.github.io/media/real/search10.mp4", poster: "media/real/search10.jpg", total: 1780.0, dur: 162.13,
    aria: "Ten consecutive clutter-search trials on the real dual-arm Franka, one uncut take, sped up", label: "Target",
    goals: { shark: ["media/real/search10_target_shark.jpg", "Target photo: a grey plush shark"],
             turtle: ["media/real/search10_target_turtle.jpg", "Target photo: a plush turtle with a brown shell and green limbs"],
             pink: ["media/real/search10_target_pink.jpg", "Target photo: a pale pink round-face plush toy"] },
    pieces: [[0.0, 3.0, 8, 0.0, null, null, null], [3.0, 113.6, 8, 0.375, 1, "success", "shark"], [113.6, 219.0, 32, 14.2, null, null, null], [219.0, 345.5, 8, 17.4937, 2, "success", "turtle"], [345.5, 409.0, 32, 33.3062, null, null, null], [409.0, 532.4, 8, 35.2906, 3, "success", "turtle"], [532.4, 603.0, 32, 50.7156, null, null, null], [603.0, 770.1, 8, 52.9219, 4, "failure", "turtle"], [770.1, 835.0, 32, 73.8094, null, null, null], [835.0, 906.9, 8, 75.8375, 5, "failure", "turtle"], [906.9, 962.0, 32, 84.825, null, null, null], [962.0, 1111.4, 8, 86.5469, 6, "success", "turtle"], [1111.4, 1194.0, 32, 105.2219, null, null, null], [1194.0, 1315.8, 8, 107.8031, 7, "success", "pink"], [1315.8, 1374.0, 32, 123.0281, null, null, null], [1374.0, 1453.0, 8, 124.8469, 8, "success", "pink"], [1453.0, 1506.0, 32, 134.7219, null, null, null], [1506.0, 1615.5, 8, 136.3781, 9, "success", "pink"], [1615.5, 1706.0, 32, 150.0656, null, null, null], [1706.0, 1780.0, 8, 152.8938, 10, "success", "pink"]],
  }];
  const mmss = (s) => { const r = Math.max(0, Math.floor(s)); return `${String(Math.floor(r / 60)).padStart(2, "0")}:${String(r % 60).padStart(2, "0")}`; };

  function init(cfg) {
    const root = document.getElementById(cfg.id);
    if (!root) return;
    const PIECES = cfg.pieces, V = cfg.v;
    // a gap shows the next trial's image (the pile is being set up for it)
    const goalOf = PIECES.map((p, k) => { let j = k; while (j < PIECES.length && PIECES[j][6] == null) j++; return PIECES[Math.min(j, PIECES.length - 1)][6]; });
    // a trial's outcome shows when its run ends (its piece runs 3 s past the end, for the LED's last screen)
    const TRIALS = PIECES.filter((p) => p[4]).map((p) => ({ n: p[4], outcome: p[5], end: p[3] + (p[1] - p[0] - 3) / p[2] }));
    const pieceAt = (t) => { let k = 0; while (k + 1 < PIECES.length && PIECES[k + 1][3] <= t) k++; return k; };
    const g0 = cfg.goals[goalOf[0]];
    root.innerHTML =
      `<div class="st-media"><video muted playsinline preload="none" poster="${cfg.poster}?v=${V}" aria-label="${cfg.aria}"></video>` +
      `<span class="st-trial" aria-hidden="true"></span>` +
      `<span class="rr-goal"><span class="rr-goal-h">${cfg.label}</span><img src="${g0[0]}?v=${V}" alt="${g0[1]}" loading="lazy"></span>` +
      `<div class="rr-hud st-hud"><span class="rr-zs">ZERO-SHOT</span><span class="rr-clock"><i class="rr-rec"></i><em>UNCUT</em>` +
      `<b>00:00</b><span class="rr-tot">/ ${mmss(cfg.total)}</span></span><span class="st-x">8×</span></div>` +
      `<div class="rt-prog" role="slider" tabindex="0" aria-label="Seek video" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">` +
      `<div class="rt-prog-track"><i class="rt-prog-fill"></i><span class="rt-prog-thumb"></span></div></div></div>` +
      `<div class="st-row"><ol class="st-strip">${TRIALS.map((t) => `<li data-n="${t.n}"><span class="st-n">${t.n}</span><span class="st-o"></span></li>`).join("")}</ol>` +
      `<div class="st-sum"><b>0</b> of 10 succeeded so far</div></div>`;
    const video = root.querySelector("video"), clock = root.querySelector(".rr-clock b"), x = root.querySelector(".st-x");
    const chip = root.querySelector(".st-trial"), cells = [...root.querySelectorAll(".st-strip li")], sum = root.querySelector(".st-sum b");
    const prog = root.querySelector(".rt-prog"), goalImg = root.querySelector(".rr-goal img");
    let shown = "", pctShown = -1, goalShown = goalOf[0];
    const update = (t) => {
      const dur = video.duration || cfg.dur, frac = Math.max(0, Math.min(1, t / dur));
      prog.style.setProperty("--p", frac.toFixed(4));
      const pct = Math.round(frac * 100); if (pct !== pctShown) { pctShown = pct; prog.setAttribute("aria-valuenow", pct); }
      const k = pieceAt(t), p = PIECES[k], real = p[0] + (t - p[3]) * p[2];
      const key = `${mmss(real)}|${p[2]}|${p[4]}|${k}|${TRIALS.filter((q) => t >= q.end).length}`;
      if (key === shown) return; shown = key;
      clock.textContent = mmss(real); x.textContent = `${p[2]}×`;
      chip.textContent = p[4] ? `Trial ${p[4]} of 10` : k === 0 ? "Before trial 1" : "Between trials";
      if (goalOf[k] !== goalShown) { goalShown = goalOf[k]; const g = cfg.goals[goalShown]; goalImg.src = `${g[0]}?v=${V}`; goalImg.alt = g[1]; }
      let ok = 0;
      cells.forEach((c, i) => {
        const q = TRIALS[i], done = t >= q.end, running = !done && p[4] === q.n;
        c.className = done ? q.outcome : running ? "running" : "";
        c.querySelector(".st-o").textContent = done ? (q.outcome === "success" ? "Success" : "Failure") : running ? "Running" : "";
        if (done && q.outcome === "success") ok++;
      });
      sum.textContent = ok;
    };
    const VFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
    const onFrame = (now, meta) => { update(meta.mediaTime); video.requestVideoFrameCallback(onFrame); };
    if (VFC) video.requestVideoFrameCallback(onFrame); else video.addEventListener("timeupdate", () => update(video.currentTime));
    video.addEventListener("seeked", () => update(video.currentTime));
    update(0);
    // at the end, hold the last frame with all ten outcomes for 5 s, then start over
    let again = 0;
    video.addEventListener("ended", () => { update(video.duration); clearTimeout(again);
      again = setTimeout(() => { if (!root.classList.contains("paused")) { video.currentTime = 0; video.play().catch(() => {}); } }, 5000); });
    let loaded = false;
    const load = () => { if (!loaded) { video.src = `${cfg.src}?v=${V}`; loaded = true; } };
    const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    new IntersectionObserver((es) => es.forEach((e) => {
      if (e.isIntersecting) {
        load();
        if (!reduce && !root.classList.contains("paused")) video.play().catch(() => {});
      } else video.pause();
    }), { threshold: 0.3 }).observe(root);
    const seek = (f) => { load(); clearTimeout(again); const go = () => { video.currentTime = Math.max(0, Math.min(1, f)) * video.duration; };
      if (video.duration) go(); else video.addEventListener("loadedmetadata", go, { once: true }); };
    // drag the bar to seek (pointer capture, as the other players' .rt-prog): pause while dragging, resume if it was playing
    let dragPid = null, wasPlaying = false;
    const fracFrom = (e) => { const r = prog.getBoundingClientRect(); return r.width > 0 ? Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) : 0; };
    prog.addEventListener("pointerdown", (e) => {
      e.stopPropagation(); e.preventDefault(); dragPid = e.pointerId;
      wasPlaying = !video.paused && !video.ended; if (wasPlaying) video.pause();
      prog.classList.add("dragging"); try { prog.setPointerCapture(e.pointerId); } catch (err) {}
      seek(fracFrom(e));
    });
    prog.addEventListener("pointermove", (e) => { if (dragPid === e.pointerId) { e.stopPropagation(); seek(fracFrom(e)); } });
    const endDrag = (e) => {
      if (dragPid !== e.pointerId) return; e.stopPropagation(); dragPid = null;
      prog.classList.remove("dragging"); try { prog.releasePointerCapture(e.pointerId); } catch (err) {}
      seek(fracFrom(e)); if (wasPlaying || video.ended) { root.classList.remove("paused"); video.play().catch(() => {}); }
    };
    prog.addEventListener("pointerup", endDrag); prog.addEventListener("pointercancel", endDrag);
    prog.addEventListener("click", (e) => e.stopPropagation());
    prog.addEventListener("keydown", (e) => {
      const step = e.key === "ArrowRight" ? 0.05 : e.key === "ArrowLeft" ? -0.05 : e.key === "Home" ? -1 : e.key === "End" ? 1 : 0;
      if (!step) return; e.preventDefault(); e.stopPropagation();
      const cur = video.duration ? video.currentTime / video.duration : 0; seek(step === -1 ? 0 : step === 1 ? 1 : cur + step);
    });
    root.querySelector(".st-media").addEventListener("click", (e) => {
      if (e.target.closest(".rt-prog, .rr-hud")) return;
      load();
      if (video.paused) { root.classList.remove("paused"); video.play().catch(() => {}); } else { root.classList.add("paused"); video.pause(); }
    });
  }
  const start = () => TAKES.forEach(init);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
