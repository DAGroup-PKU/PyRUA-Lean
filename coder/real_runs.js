// Real-robot runs (dual-arm Franka, PyRUA-Coder 27B served locally), 2026-11-29 .. 2026-11-30.
// One component for both places, the 3D theater (the run in front plays; its neighbours recede to the sides):
//   hero (#hero-theater): one run per task family, with a row of the family names (as PEAR's hero names its demos);
//   §4.2 (#real-gallery): every run, grouped by task family behind a row of tabs, one theater per family.
// Videos and each run's GOAL / REFERENCE image only: no code, no prompt text, no scrubbing.
// Each run has media/real/<id>_{1x,4x,20x}.mp4 (1x 720p, 4x/20x 1080p), <id>.jpg (poster: the finished result, 1080p), <id>_t.jpg (thumb)
// and, for the drawings, <id>_goal.jpg: the reference line art cropped the way the drawing task's own stroke
// extraction crops it (top 94%, bbox of pixels < 160). Runs with `goal` show that image as GOAL (the stacking run's
// assets/goal_stack.jpg; the DA and re-stack runs' head-camera references cropped to the blocks, the DA one turned
// 180 degrees so it reads "DA" from the video's side, user's request 2026-12-01); runs with `noGoal` had no image.
// Sources: the user's 4.mov..31.MP4 and the goal-stacking clip; cuts, runs and stats in tmp/blog-video-1127/v4..v11
// (make_real.sh, clips.tsv, stats.json). wall = the run's elapsed_s (1x length); calls = model requests in the run.
// family names follow PEAR's demo names ("Copy a painting", "Chemistry experiment"), in Title Case (user, 2026-12-01)
window.REAL_FAMILIES = [
  { key: "draw",  label: "Copy Painting",        desc: "A pen held in the left gripper copies a reference line drawing onto the whiteboard." },
  { key: "sort",  label: "Toy Sorting",          desc: "One instruction for four scenes with different toys: plush toys into the blue basket, the rest into the white one." },
  { key: "search", label: "Clutter Search",      desc: "Find the plush toy shown in a picture inside a pile, setting the others aside with either arm." },  // 29.MOV (user, 2026-12-05)
  { key: "lab",   label: "Chemistry Experiment", desc: "Glassware on a chemistry bench: cap a lit alcohol lamp, pour into a funnel, place a beaker, use a dropper." },
  { key: "block", label: "Block Arrangement",    desc: "Arrange blocks to match a goal image taken by the robot's head camera." },
  { key: "fold",  label: "Towel Folding",        desc: "Both arms pinch the towel's corners and fold it into quarters, in two stages." },
  { key: "desk",  label: "Desk Tidying",         desc: "Close a laptop, move its mouse, bin paper, lid a mug, put a pen in its holder, stand a marker tube upright." },  // one line on desktop
];
// Within a family the best run comes first (the one the theater opens on), then the rest by how well they read.
window.REAL_RUNS = [
  { id: "little-prince", fam: "draw",  task: "Draw The Little Prince",             wall: 269.7, calls: 10 },
  { id: "pikachu",       fam: "draw",  task: "Draw Pikachu",                       wall: 224.2, calls: 8 },
  { id: "luffy",         fam: "draw",  task: "Draw Luffy",                         wall: 367.4, calls: 10 },
  { id: "apple-calf",    fam: "draw",  task: "Draw a calf with a tangerine",       wall: 267.5, calls: 8 },
  { id: "nailong",       fam: "draw",  task: "Draw Nailong",                       wall: 166.2, calls: 8 },
  { id: "portrait",      fam: "draw",  task: "Draw a portrait",                    wall: 235.8, calls: 9, photo: "media/real/portrait_photo.jpg" },  // photo next to its line art (user, 2026-12-01)
  { id: "nailong-dance", fam: "draw",  task: "Draw Nailong in a tai chi pose",     wall: 463.7, calls: 11 },
  { id: "robot",         fam: "draw",  task: "Draw our dual-arm robot",            wall: 310.7, calls: 10 },
  { id: "anime-boy",     fam: "draw",  task: "Draw a spiky-haired boy",            wall: 220.0, calls: 7 },
  { id: "sort-toys-2",   fam: "sort",  task: "Sort toys into two baskets",         wall: 421.8, calls: 46, noGoal: true },
  { id: "sort-toys",     fam: "sort",  task: "Sort toys into two baskets",         wall: 326.7, calls: 40, noGoal: true },
  { id: "sort-toys-3",   fam: "sort",  task: "Sort toys into two baskets",         wall: 512.7, calls: 66, noGoal: true },
  { id: "sort-toys-4",   fam: "sort",  task: "Sort toys into two baskets",         wall: 212.0, calls: 27, noGoal: true },
  { id: "toy-search",    fam: "search", task: "Find the pictured turtle in a pile of plush toys", wall: 172.6, calls: 27, goal: "media/real/toy-search_goal.jpg", goalLabel: "Target" },  // the picture the run was given
  { id: "toy-search-2",  fam: "search", task: "Find the pictured shark in a pile of plush toys", wall: 240.2, calls: 29, goal: "media/real/toy-search-2_goal.jpg", goalLabel: "Target" },  // 31.MP4: only the 960x544 second camera filmed it
  { id: "pour-beaker",   fam: "lab",   task: "Pour a beaker into a funnel",        wall: 115.9, calls: 21, noGoal: true },
  { id: "alcohol-lamp",  fam: "lab",   task: "Cap an alcohol lamp to put it out",  wall: 37.4,  calls: 9,  noGoal: true },
  { id: "beaker-gauze",  fam: "lab",   task: "Place a beaker on the wire gauze",   wall: 37.4,  calls: 9,  noGoal: true },
  { id: "dropper",       fam: "lab",   task: "Drip liquid into a funnel with a dropper", wall: 37.5, calls: 7, noGoal: true },
  { id: "blocks-da",     fam: "block", task: "Place two blocks to finish \u201cDA\u201d", wall: 54.9, calls: 8, goal: "media/real/blocks-da_goal.jpg?v=r180" },
  { id: "goal-stack",    fam: "block", task: "Stack four blocks to match a goal image", wall: 97.1, calls: 14, goal: "assets/goal_stack.jpg" },
  { id: "restack",       fam: "block", task: "Re-stack three blocks to match a goal image", wall: 92.7, calls: 12, goal: "media/real/restack_goal.jpg" },
  { id: "towel",         fam: "fold",  task: "Fold a towel into quarters",         wall: 94.9,  calls: 13, noGoal: true },
  { id: "towel-2",       fam: "fold",  task: "Fold a towel into quarters",         wall: 83.0, calls: 9, noGoal: true },
  { id: "tidy-desk-6",   fam: "desk",  task: "Tidy the desk: six chores in order",  wall: 203.3, calls: 30, noGoal: true },  // 28.mov, the longest-horizon run: first in its family and in the hero (user, 2026-12-02)
  { id: "pen-holder",    fam: "desk",  task: "Put a loose pen upright in the pen holder", wall: 52.2, calls: 8, noGoal: true },
  { id: "tidy-desk",     fam: "desk",  task: "Tidy up the desk",                   wall: 104.4, calls: 14, noGoal: true },
  { id: "marker-tube",   fam: "desk",  task: "Stand a fallen marker tube upright", wall: 81.4,  calls: 18, noGoal: true },
];
// the hero: each family's best run (the drawing: The Little Prince, the user's pick 2026-12-01), one per family, so the
// row under it names every family, as PEAR's hero does ("Copy a painting", "Chemistry experiment")
window.REAL_HERO = ["little-prince", "sort-toys-2", "toy-search", "pour-beaker", "blocks-da", "towel", "tidy-desk-6"];  // sort: the 7:02 run, lab: the pour (user, 2026-12-01); desk: the six-chore run (user, 2026-12-02)

(function () {
  "use strict";
  const RUNS = window.REAL_RUNS, FAMS = window.REAL_FAMILIES;
  const byId = Object.fromEntries(RUNS.map((r) => [r.id, r]));
  const famLabel = (r) => (FAMS.find((f) => f.key === r.fam) || {}).label || r.task;
  const SPEEDS = [1, 4, 20];
  const DEFAULT_SPEED = 20;  // every run opens at 20x (user, 2026-12-01); 1x and 4x on demand
  const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const MEDIA_V = "20261203orig";  // bump when files in media/real/ are re-encoded under the same names (2026-12-03 orig: restored original v9 camera videos/posters)
  const src = (r, s) => `/PyRUA-Coder.github.io/media/real/${r.id}_${s}x.mp4?v=${MEDIA_V}`;  // public page: videos from DAGroup-PKU/PyRUA-Coder.github.io (same origin)
  // The next run's file is prefetched into a blob once the current one is fully buffered (network URL -> blob: URL).
  // At most BLOB_MAX blobs are kept (oldest revoked first, never one a <video> is using); INFLIGHT holds the
  // AbortController of a prefetch still downloading, so a run that starts before it finishes does not fetch twice.
  const BLOBS = new Map(), INFLIGHT = new Map(), BLOB_MAX = 4;
  function keepBlob(u, b) {
    BLOBS.set(u, URL.createObjectURL(b));
    for (const [k, bu] of Array.from(BLOBS)) {
      if (BLOBS.size <= BLOB_MAX) break;
      if (Array.from(document.querySelectorAll("video")).some((v) => (v.getAttribute("src") || "").startsWith(bu))) continue;
      URL.revokeObjectURL(bu); BLOBS.delete(k);
    }
  }
  const goal = (r) => r.goal || `media/real/${r.id}_goal.jpg`;
  // drawings show the line art they copy (REFERENCE); the block runs show their target (GOAL); the rest show none
  const hasGoal = (r) => !r.noGoal;
  const goalLabel = (r) => r.goalLabel || (r.goal ? "Goal" : "Reference");   // goalLabel: the search run's "Target"
  const goalAlt = (r) => `${goalLabel(r)}: ${r.task.replace(/^Draw /, "")}`;
  const goalCard = (r) => {
    if (!hasGoal(r)) return "";
    const ref = `<span class="rr-goal-h">${goalLabel(r)}</span><img src="${goal(r)}" alt="${goalAlt(r)}" loading="lazy">`;
    if (!r.photo) return `<span class="rr-goal">${ref}</span>`;
    // a run with `photo` (the portrait): the photo, an arrow, then the line art the robot copies, side by side
    return `<span class="rr-goal rr-goal2"><span class="rr-goal-i"><span class="rr-goal-h">Photo</span>` +
      `<img src="${r.photo}" alt="Photo of the person in the portrait" loading="lazy"></span>` +
      `<span class="rr-goal-to" aria-hidden="true">${ICON.next}</span><span class="rr-goal-i">${ref}</span></span>`;
  };
  const fmt = (s) => { const r = Math.round(s); return `${Math.floor(r / 60)}:${String(r % 60).padStart(2, "0")}`; };
  const mmss = (v) => `${String(Math.floor(v / 60)).padStart(2, "0")}:${String(v % 60).padStart(2, "0")}`;  // as the LED
  // The UNCUT clock replays the LED run timer standing in each shot (real_led.js, read off the LED frame by frame,
  // user 2026-12-01: align it with the LED in every run): per run, the 1x-clip frame at which each second appears and
  // the frame the LED switches to SUCCESS. ledAt(run, frame) = the second shown then, or -1 once it reads SUCCESS.
  const LED_ALPHA = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const ledCache = {};
  const ledTicks = (r) => {
    if (r.id in ledCache) return ledCache[r.id];
    const d = (window.REAL_LED || {})[r.id];
    let out = null;
    if (d) {
      const F = [d.f], t = d.t;
      for (let i = 0; i < t.length;) {
        let g;
        if (t[i] === "+") { g = LED_ALPHA.indexOf(t[i + 1]) * 62 + LED_ALPHA.indexOf(t[i + 2]); i += 3; }
        else { g = LED_ALPHA.indexOf(t[i]); i += 1; }
        F.push(F[F.length - 1] + g);
      }
      out = { F, e: d.e };
    }
    return (ledCache[r.id] = out);
  };
  const ledAt = (r, f) => {
    const L = ledTicks(r);
    if (!L) return Math.max(0, Math.min(Math.floor(r.wall), Math.floor(f / 30) - 1));  // no table: the cut's 1 s pre-roll
    if (f >= L.e) return -1;
    let lo = 0, hi = L.F.length;                     // how many seconds have appeared by frame f
    while (lo < hi) { const m = (lo + hi) >> 1; if (L.F[m] <= f) lo = m + 1; else hi = m; }
    return lo;
  };
  const title = (r) => r.sub ? `${r.task}, ${r.sub.toLowerCase()}` : r.task;
  const ICON = {
    clock: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l11-6.5z"/></svg>',
    prev: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 5l-7 7 7 7"/></svg>',
    next: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5l7 7-7 7"/></svg>',
    draw: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20l4.2-1L19 8.2 15.8 5 5 15.8z"/><path d="M13.6 7.2l3.2 3.2"/></svg>',
    sort: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 9.5h17l-1.8 10h-13.4z"/><path d="M8 9.5l4-5 4 5"/></svg>',
    search: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/></svg>',
    lab: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3.5h6"/><path d="M10 3.5v6l-5.2 8.6A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.9L14 9.5v-6"/><path d="M7.4 15h9.2"/></svg>',
    block: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="13.5" width="7" height="7" rx="1"/><rect x="13.5" y="13.5" width="7" height="7" rx="1"/><rect x="8.5" y="3.5" width="7" height="7" rx="1"/></svg>',
    fold: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5h16v6H4z"/><path d="M4 11.5l3.5 7H20l-3.5-7"/></svg>',
    desk: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4.5 7h15"/><path d="M9.5 7V4.5h5V7"/><path d="M6.5 7l1 13h9l1-13"/><path d="M10.5 11v5.5M13.5 11v5.5"/></svg>',
  };

  // A player = one <video> that can switch between the 1x / 4x / 20x files of a run, keeping the run's moment.
  // Handlers are assigned (onended = ...), not added: a slide's <video> gets a new player each time it comes to the
  // front, and added listeners piled up, so one 'ended' advanced the carousel two or three runs (fixed 2026-11-29).
  function makePlayer(video, onEnd, onProgress, onTime) {
    const st = { run: null, speed: DEFAULT_SPEED, token: 0, switching: false, scrubbing: false, rebuf: false };
    // On a mid-play stall, hold until min(remaining, 4 s) is buffered, so one longer wait replaces many short stutters.
    const ahead = () => { const t = video.currentTime; for (let i = 0; i < video.buffered.length; i++) if (video.buffered.start(i) <= t + 0.05 && video.buffered.end(i) >= t) return video.buffered.end(i) - t; return 0; };
    let rebufTimer = 0;
    const rebufCheck = () => { if (!st.rebuf) return; const need = Math.min(4, (video.duration || 0) - video.currentTime - 0.05);
      if (ahead() >= need) { st.rebuf = false; clearInterval(rebufTimer); rebufTimer = 0; video.play().catch(() => {}); } };
    video.onwaiting = () => { if (st.switching || st.scrubbing || video.paused || !video.duration) return;
      if (video.currentTime < 0.1) return;  /* initial start is handled by the browser */
      st.rebuf = true; video.pause(); if (!rebufTimer) rebufTimer = setInterval(rebufCheck, 250); };
    // the UNCUT clock gets the 1x-clip frame on screen: requestVideoFrameCallback's mediaTime is that frame's own
    // timestamp, so at 20x each frame's clock matches the LED in it (currentTime runs ahead of the frame);
    // without it, a per-frame loop on currentTime. Held while a speed switch loads (the new file starts at 0).
    const VFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
    let raf = 0, vfc = 0, live = true;
    // frame k of the 4x / 20x file shows 1x frame speed*k + (speed-1)/2 (the fps filter keeps the middle input frame of
    // each output interval; measured on the LED digits of four clips: 4k+1 and 20k+9 agree with the 1x table 99.7-100%)
    const emit = (mt, exact) => {
      if (!(onTime && st.run && !st.switching && video.duration)) return;
      const k = exact ? Math.round(mt * 30) : Math.floor(mt * 30 + 1e-3);
      onTime(st.speed * k + ((st.speed - 1) >> 1));
    };
    const onFrame = (now, meta) => { if (!live) return; vfc = video.requestVideoFrameCallback(onFrame); emit(meta.mediaTime, true); };
    if (VFC) vfc = video.requestVideoFrameCallback(onFrame);
    const tick = () => {
      raf = 0;
      if (!live) return;
      if (!st.scrubbing && !st.switching && video.duration) {
        if (onProgress) onProgress(Math.max(0, Math.min(1, video.currentTime / video.duration)));
        if (!VFC) emit(video.currentTime, false);
      }
      if (!video.paused && !video.ended) raf = requestAnimationFrame(tick);
    };
    const startTick = () => { if (live && !raf && !video.paused && !video.ended) raf = requestAnimationFrame(tick); };
    video.muted = true; video.playsInline = true; video.controls = false; video.disablePictureInPicture = true;
    video.setAttribute("disableRemotePlayback", "");
    video.onended = () => {
      if (st.scrubbing) return;
      if (onProgress) onProgress(1);
      if (onEnd) onEnd();
    };
    video.ontimeupdate = () => {
      if (!st.scrubbing && !st.switching && onProgress && video.duration) onProgress(video.currentTime / video.duration);
      startTick();
    };

    // While the next speed's file loads, the current frame stays on a canvas over the video (no poster flash).
    let frozen = null;
    function freeze() {
      try {
        if (!video.videoWidth) return;
        if (!frozen) { frozen = document.createElement("canvas"); frozen.className = "rr-freeze"; video.after(frozen); }
        frozen.width = video.videoWidth; frozen.height = video.videoHeight;
        frozen.getContext("2d").drawImage(video, 0, 0, frozen.width, frozen.height);
        frozen.classList.add("on");
      } catch (e) { /* drawing is a nicety only */ }
    }
    const thaw = () => { if (frozen) frozen.classList.remove("on"); };

    // Start the new file at t0 s. Three ways, because browsers differ (Safari tends to ignore a currentTime set
    // at loadedmetadata): a #t= media fragment, then currentTime at loadedmetadata, then a re-check at canplay /
    // playing until the video sits within 0.6 s of t0 (at most 3 tries; after that it is left alone).
    function load(run, speed, t0, autoplay) {
      st.run = run; st.speed = speed;
      const token = ++st.token;
      let landed = !(t0 > 0), tries = 0;
      st.switching = !landed;
      video.preload = autoplay ? "auto" : "none";
      const net = src(run, speed), frag = t0 > 0 ? `#t=${t0.toFixed(2)}` : "";
      if (INFLIGHT.has(net)) { INFLIGHT.get(net).abort(); INFLIGHT.delete(net); }  // the element fetches it now
      const blob = BLOBS.get(net);
      // a prefetched blob plays at once; if the browser rejects it (seen on some Safari builds), fall back to the network
      video.onerror = blob ? () => {
        if (token !== st.token) return;
        video.onerror = null; BLOBS.delete(net); URL.revokeObjectURL(blob); video.src = net + frag;
      } : null;
      video.src = (blob || net) + frag;
      const fix = () => {
        if (token !== st.token) return;
        if (!landed && video.duration) {
          const want = Math.min(t0, video.duration - 0.05);
          if (Math.abs(video.currentTime - want) <= 0.6) landed = true;
          else if (tries++ < 3) { try { video.currentTime = want; } catch (e) {} }
          else landed = true;
        }
        if (landed) { st.switching = false; if (video.readyState >= 2) thaw(); }
      };
      video.onloadedmetadata = () => {
        if (token !== st.token) return;
        fix();
        if (autoplay) video.play().catch(() => {});
      };
      video.oncanplay = fix;
      video.onseeked = () => { fix(); emit(video.currentTime, false); };
      video.onplaying = () => { fix(); startTick(); };
      setTimeout(() => { if (token === st.token) { st.switching = false; thaw(); } }, 6000);
    }
    return {
      st,
      load,
      seek(frac) {
        const p = Math.max(0, Math.min(1, frac));
        if (video.duration && isFinite(video.duration)) {
          const target = p >= 0.998 ? Math.max(0, video.duration - 0.03) : p * video.duration;
          try { video.currentTime = target; } catch (e) {}
          emit(target, false);
        }
        if (onProgress) onProgress(p);
      },
      setScrubbing(flag) { st.scrubbing = !!flag; },
      setSpeed(speed) {
        if (!st.run || speed === st.speed) return;
        const t0 = (video.currentTime || 0) * st.speed / speed;  // the 1x / 4x / 20x files cut the same segment
        const wasPlaying = !video.paused && !video.ended;
        freeze();
        load(st.run, speed, t0, wasPlaying || video.readyState < 2);
      },
      unload() {
        st.token++; st.switching = false; thaw();
        if (raf) { cancelAnimationFrame(raf); raf = 0; }
        live = false; if (vfc) { video.cancelVideoFrameCallback(vfc); vfc = 0; }
        video.onended = video.ontimeupdate = video.onloadedmetadata = video.oncanplay = video.onseeked = video.onplaying = video.onwaiting = video.onerror = null; st.rebuf = false; if (rebufTimer) { clearInterval(rebufTimer); rebufTimer = 0; }
        video.pause(); video.removeAttribute("src"); video.load(); st.run = null;
      },
      toggle() { if (video.paused) video.play().catch(() => {}); else video.pause(); },
    };
  }

  // the pill over the run in front: an UNCUT clock (the LED's run timer, ticking through the whole clip, so the take
  // visibly never jumps; user 2026-12-01: show "no cuts" on the video, not in small print) + the speeds. When the
  // LED switches to SUCCESS the clock shows the run's length and its dot turns the LED's SUCCESS green.
  function speedGroup(onPick) {
    const hud = document.createElement("div");
    hud.className = "rr-hud";
    hud.innerHTML = `<span class="rr-zs" title="Zero real-robot training data">ZERO-SHOT</span>` +
      `<span class="rr-clock" title="One continuous take: the clock is real time since the run started">` +
      `<i class="rr-rec" aria-hidden="true"></i><em>UNCUT</em><b aria-hidden="true">00:00</b><span class="rr-tot" aria-hidden="true"></span></span>`;
    const clk = hud.querySelector(".rr-clock b"), tot = hud.querySelector(".rr-tot"), cl = hud.querySelector(".rr-clock");
    let run = null, shown = "";
    hud.setRun = (r) => {
      run = r; shown = ""; clk.textContent = "00:00"; tot.textContent = `/ ${mmss(Math.round(r.wall))}`; hud.classList.remove("done");
      hud.classList.toggle("at-top", !!((window.REAL_LED || {})[r.id] || {}).top);   // keep the LED in the shot visible
      cl.setAttribute("aria-label", `Uncut: one continuous take, ${fmt(r.wall)} real time`);
    };
    hud.setTime = (frame) => {                                     // the 1x-clip frame on screen
      if (!run) return;
      const v = ledAt(run, frame);
      const t = v < 0 ? mmss(Math.round(run.wall)) : mmss(v);
      if (t === shown && hud.classList.contains("done") === v < 0) return;
      shown = t; clk.textContent = t; hud.classList.toggle("done", v < 0);
    };
    const g = document.createElement("div");
    g.className = "rr-speed"; g.setAttribute("role", "group"); g.setAttribute("aria-label", "Playback speed");
    SPEEDS.forEach((s) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = `${s}×`; b.dataset.s = s;
      b.setAttribute("aria-pressed", s === DEFAULT_SPEED ? "true" : "false");
      b.addEventListener("click", (e) => { e.stopPropagation(); onPick(s); });
      g.appendChild(b);
    });
    hud.mark = (s) => g.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.s === s ? "true" : "false"));
    hud.appendChild(g);
    return hud;
  }

  // ---------------------------------------------------------------- the 3D theater (hero and each §4.2 family)
  // root holds .rt-track (with the two .rt-nav buttons) and a row to choose a run: .rt-thumbs (thumbnails, §4.2) or
  // .rt-labs (the hero: each run's family name over a thin progress line, as in PEAR's hero). enabled = false: built
  // but idle (a hidden family); no video is loaded until enable().
  function makeTheater(root, runs, enabled = true) {
    const track = root.querySelector(".rt-track");
    const labels = root.querySelector(".rt-labs");
    const thumbs = labels || root.querySelector(".rt-thumbs");
    if (labels) root.classList.add("rt-nocap");
    const n = runs.length;
    let cur = 0, speed = DEFAULT_SPEED, visible = !("IntersectionObserver" in window), on = enabled;
    let player = null, video = null;
    const slides = runs.map((r, i) => {
      const fig = document.createElement("figure");
      fig.className = "rt-slide"; fig.dataset.i = i;
      const cap = labels ? "" : `<figcaption><b>${r.task}${r.sub ? `<span class="rt-sub">${r.sub}</span>` : ""}</b></figcaption>`;
      fig.innerHTML = `<div class="rt-media"><video muted playsinline preload="none" data-poster="media/real/${r.id}.jpg?v=${MEDIA_V}" aria-label="${title(r)}, real robot"></video>` +
        `${goalCard(r)}<span class="rt-paused" aria-hidden="true">${ICON.play}</span>` +
        `<div class="rt-prog" role="slider" tabindex="0" aria-label="Seek video" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">` +
        `<div class="rt-prog-track"><i class="rt-prog-fill"></i><span class="rt-prog-thumb"></span></div></div></div>${cap}`;
      track.appendChild(fig);
      const prog = fig.querySelector(".rt-prog");
      let dragPid = null, wasPlaying = false;
      const fracFrom = (e) => {
        const rect = prog.getBoundingClientRect();
        return rect.width > 0 ? Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) : 0;
      };
      prog.addEventListener("pointerdown", (e) => {
        if (+fig.dataset.pos !== 0 || !player) return;
        e.stopPropagation(); e.preventDefault();
        dragPid = e.pointerId;
        wasPlaying = !!(video && !video.paused && !video.ended);
        player.setScrubbing(true);
        if (video && wasPlaying) video.pause();
        prog.classList.add("dragging");
        try { prog.setPointerCapture(e.pointerId); } catch (err) {}
        player.seek(fracFrom(e));
      });
      prog.addEventListener("pointermove", (e) => {
        if (dragPid !== e.pointerId || !player) return;
        e.stopPropagation();
        player.seek(fracFrom(e));
      });
      const endDrag = (e) => {
        if (dragPid !== e.pointerId) return;
        e.stopPropagation();
        dragPid = null;
        prog.classList.remove("dragging");
        try { prog.releasePointerCapture(e.pointerId); } catch (err) {}
        if (player) { player.seek(fracFrom(e)); player.setScrubbing(false); }
        if (video && wasPlaying) video.play().catch(() => {});
      };
      prog.addEventListener("pointerup", endDrag);
      prog.addEventListener("pointercancel", endDrag);
      prog.addEventListener("click", (e) => e.stopPropagation());
      prog.addEventListener("keydown", (e) => {
        if (+fig.dataset.pos !== 0 || !player || !video || !video.duration) return;
        const step = e.key === "ArrowRight" ? 0.05 : e.key === "ArrowLeft" ? -0.05 : e.key === "Home" ? -1 : e.key === "End" ? 1 : 0;
        if (!step) return;
        e.preventDefault(); e.stopPropagation();
        const curP = video.currentTime / video.duration;
        player.seek(step === -1 ? 0 : step === 1 ? 1 : curP + step);
      });
      fig.addEventListener("click", (e) => {
        if (+fig.dataset.pos !== 0) { e.preventDefault(); go(i); return; }
        if (e.target.closest(".rr-hud, .rt-prog")) return;
        if (player) player.toggle();
      });
      return fig;
    });
    const tbs = runs.map((r, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.title = title(r); b.setAttribute("aria-label", labels ? `${famLabel(r)}: ${title(r)}` : title(r));
      if (labels) { b.className = "rt-lab"; b.innerHTML = `<i class="rt-lp" aria-hidden="true"><i></i></i><span>${famLabel(r)}</span>`; }
      else { b.className = "rt-thumb"; b.innerHTML = `<img src="media/real/${r.id}_t.jpg?v=${MEDIA_V}" alt="" loading="lazy" width="160" height="90"><i class="rt-bar"></i>`; }
      b.addEventListener("click", () => go(i));
      thumbs.appendChild(b);
      return b;
    });
    const sg = speedGroup((s) => { speed = s; sg.mark(s); if (player) player.setSpeed(s); });

    const warmed = new Set();
    const maybePrefetch = () => { if (video && video.duration && video.buffered.length && video.buffered.end(video.buffered.length - 1) >= video.duration - 0.1) prefetch(runs[(cur + 1) % n], speed); };
    function prefetch(r, s) {
      const u = src(r, s);
      if (warmed.has(u) || BLOBS.has(u) || INFLIGHT.has(u) || !visible) return;
      warmed.add(u);
      const ctrl = typeof AbortController === "function" ? new AbortController() : null;
      if (ctrl) INFLIGHT.set(u, ctrl);
      fetch(u, ctrl ? { priority: "low", signal: ctrl.signal } : { priority: "low" })
        .then((x) => (x.ok ? x.blob() : Promise.reject(new Error(String(x.status)))))
        .then((b) => { if (INFLIGHT.get(u) === ctrl) keepBlob(u, b); })
        .catch(() => warmed.delete(u))
        .finally(() => { if (INFLIGHT.get(u) === ctrl) INFLIGHT.delete(u); });
    }
    function bindActive() {
      if (player) { player.unload(); player = null; }
      if (!on) return;
      const fig = slides[cur];
      video = fig.querySelector("video");
      fig.querySelector(".rt-media").appendChild(sg);
      const bar = tbs[cur], prog = fig.querySelector(".rt-prog");  // --p drives both the button's progress line and the video scrub bar
      tbs.forEach((t) => t.style.setProperty("--p", 0));
      prog.style.setProperty("--p", "0");
      prog.setAttribute("aria-valuenow", "0");
      prog.classList.remove("dragging");
      sg.setRun(runs[cur]);
      player = makePlayer(video, () => go(cur + 1), (p) => {
        const s = p.toFixed(4);
        bar.style.setProperty("--p", s);
        prog.style.setProperty("--p", s);
        prog.setAttribute("aria-valuenow", String(Math.round(p * 100)));
      }, sg.setTime);
      video.onplay = () => fig.classList.remove("paused");
      video.onpause = () => { if (!video.ended && player && !player.st.switching && !player.st.scrubbing && !player.st.rebuf) fig.classList.add("paused"); };
      // warm the next run's file once this one is fully buffered
      video.onprogress = video.onsuspend = video.oncanplaythrough = maybePrefetch;
      player.load(runs[cur], speed, 0, visible);
    }
    function layout() {
      slides.forEach((s, i) => {
        let d = (i - cur + n) % n;
        if (d > n / 2) d -= n;
        const pos = Math.max(-3, Math.min(3, d));
        s.dataset.pos = String(pos);
        s.setAttribute("aria-hidden", pos === 0 ? "false" : "true");
        s.classList.remove("paused");
        const v = s.querySelector("video");
        if (on && Math.abs(pos) <= 1 && v.dataset.poster && !v.getAttribute("poster")) v.setAttribute("poster", v.dataset.poster);
      });
      tbs.forEach((t, i) => { t.classList.toggle("on", i === cur); t.setAttribute("aria-current", i === cur ? "true" : "false"); });
      const t = tbs[cur];
      if (thumbs.scrollWidth > thumbs.clientWidth) {
        const left = t.offsetLeft - (thumbs.clientWidth - t.offsetWidth) / 2;
        thumbs.scrollTo({ left, behavior: reduce ? "auto" : "smooth" });
      }
    }
    function go(i) {
      const next = ((i % n) + n) % n;
      if (next === cur && player) return;
      cur = next; layout(); bindActive();
    }
    root.querySelector(".rt-nav.prev").addEventListener("click", () => go(cur - 1));
    root.querySelector(".rt-nav.next").addEventListener("click", () => go(cur + 1));
    root.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { go(cur - 1); e.preventDefault(); }
      if (e.key === "ArrowRight") { go(cur + 1); e.preventDefault(); }
    });
    let tx = null, ty = 0;
    track.addEventListener("touchstart", (e) => {
      if (e.target.closest(".rt-prog, .rr-hud")) { tx = null; return; }
      tx = e.touches[0].clientX; ty = e.touches[0].clientY;
    }, { passive: true });
    track.addEventListener("touchend", (e) => {
      if (tx === null) return;
      const dx = e.changedTouches[0].clientX - tx, dy = e.changedTouches[0].clientY - ty; tx = null;
      if (Math.abs(dx) > 50 && Math.abs(dx) > 1.6 * Math.abs(dy)) go(cur + (dx < 0 ? 1 : -1));
    }, { passive: true });
    // play only while the theater is on screen
    if ("IntersectionObserver" in window) {
      new IntersectionObserver((es) => es.forEach((e) => {
        visible = e.isIntersecting;
        if (!video || !player) return;
        if (visible) { video.preload = "auto"; video.play().catch(() => {}); maybePrefetch(); } else video.pause();
      }), { threshold: 0.25 }).observe(track);
    }
    layout();
    if (on) bindActive();
    return {
      enable() { if (on) return; on = true; layout(); bindActive(); },
      disable() { if (!on) return; on = false; if (player) { player.unload(); player = null; } slides.forEach((s) => s.classList.remove("paused")); },
    };
  }

  function theaterShell(label) {
    const root = document.createElement("div");
    root.className = "rt"; root.setAttribute("aria-roledescription", "carousel"); root.setAttribute("aria-label", label);
    root.innerHTML = `<div class="rt-track"><button class="rt-nav prev" type="button" aria-label="Previous run">${ICON.prev}</button>` +
      `<button class="rt-nav next" type="button" aria-label="Next run">${ICON.next}</button></div>` +
      `<div class="rt-foot"><div class="rt-thumbs" role="group" aria-label="Choose a run"></div></div>`;
    return root;
  }

  // ---------------------------------------------------------------- hero: the highlights
  function initHero() {
    const root = document.getElementById("hero-theater");
    if (!root || !RUNS) return;
    const ids = window.REAL_HERO || RUNS.map((r) => r.id);
    makeTheater(root, ids.map((id) => byId[id]).filter(Boolean));
  }

  // ---------------------------------------------------------------- §4.2: every run, by task family
  function initGallery() {
    const host = document.getElementById("real-gallery");
    if (!host || !RUNS || !FAMS) return;
    const tabs = document.createElement("div");
    tabs.className = "rg-tabs"; tabs.setAttribute("role", "tablist"); tabs.setAttribute("aria-label", "Task families on the real robot");
    const ink = document.createElement("span"); ink.className = "rg-ink"; ink.setAttribute("aria-hidden", "true");
    tabs.appendChild(ink);
    const desc = document.createElement("p"); desc.className = "rg-desc";
    const stage = document.createElement("div"); stage.className = "rg-stage";
    const fams = FAMS.map((f) => ({ ...f, runs: RUNS.filter((r) => r.fam === f.key) })).filter((f) => f.runs.length);
    let active = -1;
    const panes = fams.map((f, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "rg-tab"; b.setAttribute("role", "tab"); b.id = `rg-tab-${f.key}`;
      b.setAttribute("aria-controls", `rg-fam-${f.key}`);
      b.innerHTML = `<span>${f.label}</span>`;  // the family icon sits in the description line below
      b.addEventListener("click", () => pick(i));
      tabs.appendChild(b);
      const pane = theaterShell(`${f.label} on the real dual-arm Franka`);
      pane.id = `rg-fam-${f.key}`; pane.setAttribute("role", "tabpanel"); pane.setAttribute("aria-labelledby", b.id);
      stage.appendChild(pane);
      return { tab: b, pane, theater: makeTheater(pane, f.runs, false) };
    });
    host.append(tabs, desc, stage);
    function moveInk() {
      if (active < 0) return;
      const t = panes[active].tab;
      ink.style.width = `${t.offsetWidth}px`; ink.style.transform = `translateX(${t.offsetLeft}px)`;
    }
    function pick(i) {
      if (i === active) return;
      panes.forEach((p, j) => {
        const sel = j === i;
        p.tab.classList.toggle("on", sel); p.tab.setAttribute("aria-selected", sel ? "true" : "false"); p.tab.tabIndex = sel ? 0 : -1;
        p.pane.hidden = !sel;
        if (!sel) p.theater.disable();
      });
      active = i;
      desc.innerHTML = `${ICON[fams[i].key] || ""}<span>${fams[i].desc}</span>`;
      panes[i].theater.enable();
      moveInk();
      const t = panes[i].tab;  // keep the chosen tab in view when the row scrolls (phones)
      if (tabs.scrollWidth > tabs.clientWidth) tabs.scrollTo({ left: t.offsetLeft - (tabs.clientWidth - t.offsetWidth) / 2, behavior: reduce ? "auto" : "smooth" });
    }
    tabs.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault(); e.stopPropagation();
      const i = (active + (e.key === "ArrowRight" ? 1 : -1) + panes.length) % panes.length;
      pick(i); panes[i].tab.focus();
    });
    window.addEventListener("resize", moveInk);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(moveInk);
    pick(0);
  }

  function init() { initHero(); initGallery(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
