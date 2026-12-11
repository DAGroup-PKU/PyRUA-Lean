// Figure 1 (e): each real-world tile loops its run at 20x, muted, over the still, only while the tiles are on screen
// (2026-12-02: loops only, no click-to-open player).
// No autoplay with prefers-reduced-motion or Save-Data: the stills stay. The loops are assets/teaser/clips/<run>_20x.mp4,
// cut by blog/scripts/build_html_figs.py from media/real/<run>_20x.mp4 with the tile's own crop.
(function () {
  "use strict";
  const tiles = Array.from(document.querySelectorAll(".hfig-teaser .tz-play"));
  if (!tiles.length) return;
  const mm = (q) => window.matchMedia && window.matchMedia(q).matches;
  if (mm("(prefers-reduced-motion: reduce)") || (navigator.connection && navigator.connection.saveData)) return;
  const videos = tiles.map((t) => {
    const v = t.querySelector("video");
    if (v) v.addEventListener("playing", () => t.classList.add("tz-on"));
    return v;
  }).filter(Boolean);
  function loops(on) {
    videos.forEach((v) => {
      if (on) {
        if (!v.getAttribute("src")) v.src = v.dataset.src;
        const p = v.play();
        if (p && p.catch) p.catch(() => {});
      } else if (!v.paused) v.pause();
    });
  }
  if (!("IntersectionObserver" in window)) { loops(true); return; }
  const row = tiles[0].closest(".tz-bot") || tiles[0];
  new IntersectionObserver((es) => loops(es.some((e) => e.isIntersecting)), { rootMargin: "120px 0px" }).observe(row);
})();
