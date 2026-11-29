// The service worker of the lobule demo, scoped to its folder: it adds the headers of cross-origin
// isolation to every response of the demo, which GitHub Pages cannot send itself. An isolated page
// has SharedArrayBuffer, which the kernel pool needs to run the cells on every core.
//
// The viewer's live mode registers it (viewer/src/live/isolation.ts) and reloads once when it
// takes control (guarded in sessionStorage, so a page it cannot isolate stays on one thread and
// never reloads in a loop). `?coi=0` in the page's URL skips it: the page then loads as the server
// sends it, not isolated.
//
// Every resource of the demo must be same-origin: Cross-Origin-Embedder-Policy require-corp
// blocks a resource of another origin which does not opt in (CORP or CORS), such as a font or a
// script from a CDN.

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

/** The response with Cross-Origin-Opener/Embedder/Resource-Policy for an isolated page. */
function isolate(response) {
  // An opaque response or redirect cannot be rebuilt (and is no resource of the demo).
  if (response.status === 0) return response;
  const headers = new Headers(response.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  // Not ours to answer: another origin, or the page asked to skip the isolation.
  if (url.origin !== self.location.origin) return;
  if (request.mode === "navigate" && url.searchParams.get("coi") === "0") return;
  // A request of the developer tools which a service worker may not fetch.
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;
  event.respondWith(fetch(request).then(isolate));
});
