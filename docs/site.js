// KansaiML's website: copy buttons, the rail's current section, and the ZMode sprites (frame 0 is the resting state;
// they hold still for Reduce Motion, off screen and in a hidden tab). No cookies, nothing loaded from elsewhere.
"use strict";

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

function toast(text) {
  const t = document.querySelector(".toast");
  if (!t) return;
  t.querySelector("span").textContent = text;
  t.classList.add("on");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("on"), 1600);
}

function initCopy() {
  document.querySelectorAll("[data-copy]").forEach((b) => {
    b.addEventListener("click", async () => {
      const src = document.querySelector(b.dataset.copy);
      const text = src ? src.innerText.trim() + "\n" : "";
      try {
        await navigator.clipboard.writeText(text);
        toast("Copied");
      } catch (e) {
        const r = document.createRange();
        r.selectNodeContents(src);
        const s = window.getSelection();
        s.removeAllRanges();
        s.addRange(r);
        toast("Selected: press Command-C to copy");
      }
    });
  });
}

function initRail() {
  // the current section: the last one whose top has passed a line a third of the way down the window
  const links = [...document.querySelectorAll(".rail .nav-item")];
  const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  let queued = false;
  const update = () => {
    queued = false;
    const line = window.innerHeight / 3;
    let current = null;
    document.querySelectorAll("main .screen").forEach((s) => {
      if (!s.hidden && s.getBoundingClientRect().top <= line) current = s.id;
    });
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) {
      const shown = [...document.querySelectorAll("main .screen")].filter((s) => !s.hidden);
      current = shown[shown.length - 1]?.id ?? current;   // at the very bottom, the last section
    }
    current = current || "top";
    if (current === initRail.current) return;
    initRail.current = current;
    links.forEach((a) => a.removeAttribute("aria-current"));
    const a = byId.get(current);
    if (!a) return;
    a.setAttribute("aria-current", "true");
    const bar = a.closest(".rail");   // on a phone the rail is a scrolling row: keep the current item in view
    if (bar && bar.scrollWidth > bar.clientWidth) bar.scrollTo({ left: a.offsetLeft - 60, behavior: "auto" });
  };
  const queue = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
  window.addEventListener("scroll", queue, { passive: true });
  window.addEventListener("resize", queue);
  initRail.update = queue;
  initRail.now = update;
  update();
}

async function initSprite(el) {
  if (el.dataset.ready) return;
  el.dataset.ready = "1";
  const base = el.dataset.sheet;
  let meta;
  try {
    meta = await (await fetch(base + ".json")).json();
  } catch (e) {
    return;
  }
  const [fw, fh] = meta.frameSize, [iw, ih] = meta.imageSize;
  Object.assign(el.style, {
    width: fw + "px", height: fh + "px", backgroundImage: `url(${base}.png)`, backgroundSize: `${iw}px ${ih}px`,
  });
  const show = (i) => {
    const [x, y] = meta.frames[i].rect;
    el.style.backgroundPosition = `${-x}px ${-y}px`;
  };
  show(0);
  let i = 0, visible = false, timer = null;
  const tick = () => { i = (i + 1) % meta.frames.length; show(i); };
  const update = () => {
    const run = visible && !document.hidden && !reduceMotion.matches;
    if (run && !timer) timer = setInterval(tick, 1000 / meta.clip.fps);
    if (!run && timer) { clearInterval(timer); timer = null; i = 0; show(0); }
  };
  new IntersectionObserver((e) => { visible = e[0].isIntersecting; update(); }).observe(el);
  document.addEventListener("visibilitychange", update);
  reduceMotion.addEventListener?.("change", update);
}

window.kansaiSite = { initSprite, observeScreen: () => initRail.update?.(), toast, railNow: () => initRail.now?.() };

document.addEventListener("DOMContentLoaded", () => {
  initCopy();
  initRail();
  document.querySelectorAll(".zsprite").forEach((el) => {
    if (!el.closest("[hidden]")) initSprite(el);   // the community run's starts when its section is shown
  });
});
