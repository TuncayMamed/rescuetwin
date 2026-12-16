// Service worker: offline-first for static shell, cache-first for models/gallery.
const SHELL = "rescuetwin-shell-v3";
const ASSETS = "rescuetwin-assets-v3";
const BASE = self.location.pathname.replace(/sw\.js$/, ""); // scope dir, e.g. /rescuetwin/
const SHELL_FILES = [
  "./", "./index.html", "./manifest.webmanifest", "./icons/icon-192.png",
  "./lib/ort/ort.wasm.min.js", "./lib/qrcode-generator.js",
  "./src/main.js", "./src/state.js",
  "./src/ml/embed.js", "./src/ml/retrieval.js", "./src/ml/gbm.js",
  "./src/ml/calib.js", "./src/ml/waitmath.js", "./src/ml/dupguard.js",
  "./src/pay/ledger.js", "./src/pay/match.js", "./src/pay/provider.js",
  "./src/card/twincard.js",
];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(SHELL).then((c) => c.addAll(SHELL_FILES)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  const keys = await caches.keys();
  await Promise.all(keys.filter((k) => k.startsWith("rescuetwin-") && k !== SHELL && k !== ASSETS).map((k) => caches.delete(k)));
  await self.clients.claim();
})()));

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  // cache-first: models, gallery, vendored libs (immutable)
  const rel = url.pathname.startsWith(BASE) ? url.pathname.slice(BASE.length) : url.pathname;
  if (/^(models|gallery|lib)\//.test(rel)) {
    e.respondWith(
      caches.open(ASSETS).then(async (c) => {
        const hit = await c.match(e.request);
        if (hit) return hit;
        const res = await fetch(e.request);
        if (res.ok) c.put(e.request, res.clone());
        return res;
      })
    );
    return;
  }
  // network-first for everything else (src/*.js, html) — shell-cache fallback offline
  e.respondWith(
    fetch(e.request)
      .then((res) => {
        const clone = res.clone();
        caches.open(SHELL).then((c) => c.put(e.request, clone));
        return res;
      })
      .catch(() => caches.open(SHELL).then((c) =>
        c.match(e.request).then((r) => r || (e.request.mode === "navigate" ? c.match("./index.html") : Response.error()))
      ))
  );
});
