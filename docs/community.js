// The community run's section appears only when community.json (written by `kansai community announce`) carries a
// signature by KansaiML's owner key, checked here in the page: Ed25519 (RFC 8032), the same algorithm as
// python/kansai/community.py, with the key site/build.py copies from it. No file, a bad signature, an expired or closed
// announcement, or a browser without Web Crypto: nothing is shown.
"use strict";

(() => {
  const OWNER_KEY = "e5ae9db19f6bf5da059939d36eaf6dd568bc401081556be8513fca7b87cd498b";
  const FORMAT = "kansai-community/1";

  // --- Ed25519 verification ---------------------------------------------------------------------------------------
  const P = 2n ** 255n - 19n;
  const L = 2n ** 252n + 27742317777372353535851937790883648493n;
  const mod = (a, m = P) => ((a % m) + m) % m;
  const pow = (b, e, m = P) => {
    let r = 1n;
    b = mod(b, m);
    while (e > 0n) {
      if (e & 1n) r = (r * b) % m;
      b = (b * b) % m;
      e >>= 1n;
    }
    return r;
  };
  const inv = (x) => pow(x, P - 2n);
  const D = mod(-121665n * inv(121666n));
  const SQRT_M1 = pow(2n, (P - 1n) / 4n);
  const add = (p, q) => {
    const A = mod((p[1] - p[0]) * (q[1] - q[0])), B = mod((p[1] + p[0]) * (q[1] + q[0]));
    const C = mod(2n * p[3] * q[3] * D), DD = mod(2n * p[2] * q[2]);
    const E = B - A, F = DD - C, G = DD + C, H = B + A;
    return [mod(E * F), mod(G * H), mod(F * G), mod(E * H)];
  };
  const mul = (s, p) => {
    let q = [0n, 1n, 1n, 0n];
    while (s > 0n) {
      if (s & 1n) q = add(q, p);
      p = add(p, p);
      s >>= 1n;
    }
    return q;
  };
  const equal = (p, q) => mod(p[0] * q[2] - q[0] * p[2]) === 0n && mod(p[1] * q[2] - q[1] * p[2]) === 0n;
  const recoverX = (y, sign) => {
    if (y >= P) return null;
    const x2 = mod((y * y - 1n) * inv(D * y * y + 1n));
    if (x2 === 0n) return sign ? null : 0n;
    let x = pow(x2, (P + 3n) / 8n);
    if (mod(x * x - x2) !== 0n) x = mod(x * SQRT_M1);
    if (mod(x * x - x2) !== 0n) return null;
    if (Number(x & 1n) !== sign) x = P - x;
    return x;
  };
  const GY = mod(4n * inv(5n)), GX = recoverX(GY, 0), BASE = [GX, GY, 1n, mod(GX * GY)];
  const le = (b) => b.reduceRight((n, byte) => (n << 8n) | BigInt(byte), 0n);
  const decompress = (b) => {
    if (b.length !== 32) return null;
    let y = le(b);
    const sign = Number(y >> 255n);
    y &= (1n << 255n) - 1n;
    const x = recoverX(y, sign);
    return x === null ? null : [x, y, 1n, mod(x * y)];
  };
  const hex = (s) => {
    if (typeof s !== "string" || s.length % 2 || /[^0-9a-f]/i.test(s)) return null;
    return Uint8Array.from(s.match(/../g) || [], (h) => parseInt(h, 16));
  };
  async function verify(pub, msg, sig) {
    if (!pub || !sig || pub.length !== 32 || sig.length !== 64) return false;
    const A = decompress(pub), R = decompress(sig.slice(0, 32));
    if (!A || !R) return false;
    const s = le(sig.slice(32));
    if (s >= L) return false;
    const data = new Uint8Array(64 + msg.length);   // R || A || message, as RFC 8032 hashes them
    data.set(sig.slice(0, 32), 0);
    data.set(pub, 32);
    data.set(msg, 64);
    const h = le(new Uint8Array(await crypto.subtle.digest("SHA-512", data))) % L;
    return equal(mul(s, BASE), add(R, mul(h, A)));
  }

  // --- reading and showing the announcement -----------------------------------------------------------------------
  async function load() {
    if (!window.crypto?.subtle || !/^[0-9a-f]{64}$/.test(OWNER_KEY)) return null;
    let doc;
    try {
      const r = await fetch("community.json", { cache: "no-store" });
      if (!r.ok) return null;
      doc = await r.json();
    } catch (e) {
      return null;
    }
    if (!doc || doc.format !== FORMAT || typeof doc.payload !== "string") return null;
    const ok = await verify(hex(OWNER_KEY), new TextEncoder().encode(doc.payload), hex(doc.signature));
    if (!ok) return null;
    let p;
    try {
      p = JSON.parse(doc.payload);
    } catch (e) {
      return null;
    }
    if (!p || typeof p.run !== "string" || typeof p.summary !== "string" || !["open", "paused", "finished"].includes(p.status)) return null;
    if (p.expires && Date.parse(p.expires) < Date.now()) return null;
    return p;
  }

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };

  function show(p) {
    const sec = document.getElementById("odysseus");
    const $ = (sel) => sec.querySelector(sel);
    $("[data-run-name]").textContent = p.run;
    $("[data-run-title]").textContent = p.run;
    $("[data-run-summary]").textContent = p.summary;
    const tone = { open: ["ok", "Open"], paused: ["warn", "Paused"], finished: ["", "Finished"] }[p.status];
    $("[data-run-chips]").append(el("span", "chip " + tone[0], tone[1]));
    const facts = $("[data-run-facts]");
    const fact = (k, v, mono) => {
      if (!v) return;
      facts.append(el("dt", null, k));
      const dd = el("dd");
      if (mono) dd.append(el("code", "inline", v)); else dd.textContent = v;
      facts.append(dd);
    };
    const when = (iso) => {
      const t = Date.parse(iso);
      if (isNaN(t)) return iso;
      try {
        return new Date(t).toLocaleString(undefined, {
          year: "numeric", month: "long", day: "numeric", hour: "2-digit", minute: "2-digit", timeZoneName: "short",
        });
      } catch (e) {
        return iso;
      }
    };
    fact("Opens", p.opens && when(p.opens));
    fact("How to join", p.join?.how);
    fact("Host", p.join?.host, true);
    fact("Fingerprint", p.join?.fingerprint, true);
    fact("Announced", p.issued && when(p.issued));
    const links = $("[data-run-links]");
    (p.links || []).forEach((l, i) => {
      if (typeof l.url !== "string" || !l.url.startsWith("https://")) return;
      const a = el("a", "btn" + (i === 0 ? " primary" : ""), l.title || "Link");
      a.href = l.url;
      links.append(a);
    });
    $("[data-run-key]").textContent = OWNER_KEY.slice(0, 8) + "…" + OWNER_KEY.slice(-8);
    sec.hidden = false;
    const nav = document.getElementById("nav-community");
    nav.querySelector("[data-run-short]").textContent = p.run.replace(/^Kansai\s+/, "");
    nav.hidden = false;
    window.kansaiSite?.initSprite(sec.querySelector(".zsprite"));
    window.kansaiSite?.observeScreen(sec);
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const p = await load();
    if (p) show(p);
  });

  window.kansaiCommunity = { verify, hex };   // for the test page
})();
