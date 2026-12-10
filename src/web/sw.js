/* Service Worker for 城隅几何眼 (City Geo Puzzle) — Offline PWA Shell & Unlocked Card Cache */
const SHELL_CACHE = "city-geo-shell-v3";
const CARDS_CACHE = "city-geo-cards-v1";
const SHELL_URLS = ["/", "/manifest.webmanifest", "/static/styles.css", "/static/app.js"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE)
      .then((cache) => cache.addAll(SHELL_URLS))
      .catch(() => undefined)
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k !== SHELL_CACHE && k !== CARDS_CACHE)
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  const pathname = url.pathname;

  // Never cache live API calls or protected JSON/JSONL records
  if (
    pathname.startsWith("/api/") ||
    pathname.endsWith(".json") ||
    pathname.endsWith(".jsonl")
  ) {
    return;
  }

  // Cache-First (with background refresh) for unlocked standalone puzzle cards & static images
  if (
    (pathname.startsWith("/outputs/") && (pathname.endsWith(".html") || pathname.endsWith(".png") || pathname.endsWith(".jpg") || pathname.endsWith(".jpeg") || pathname.endsWith(".webp"))) ||
    pathname.startsWith("/data/images/")
  ) {
    event.respondWith(
      caches.open(CARDS_CACHE).then(async (cache) => {
        const cached = await cache.match(req);
        const networkPromise = fetch(req)
          .then((resp) => {
            if (resp && resp.ok) {
              cache.put(req, resp.clone()).catch(() => undefined);
            }
            return resp;
          })
          .catch(() => null);
        return cached || (await networkPromise) || new Response("离线状态下未找到已缓存的谜题资源。", { status: 503 });
      })
    );
    return;
  }

  // Network-First with cache fallback for app shell & manifest
  if (pathname === "/" || pathname === "/manifest.webmanifest" || pathname.startsWith("/static/") || req.mode === "navigate") {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp && resp.ok) {
            const copy = resp.clone();
            caches.open(SHELL_CACHE).then((cache) => cache.put(req, copy)).catch(() => undefined);
          }
          return resp;
        })
        .catch(async () => {
          const cached = await caches.match(req);
          if (cached) return cached;
          return caches.match("/") || new Response("当前处于离线状态。", { status: 503 });
        })
    );
  }
});
