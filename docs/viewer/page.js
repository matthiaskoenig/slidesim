// The colour scheme of the viewer's pages of the site (docs/viewer/app, docs/viewer/app3d,
// docs/viewer/vessels and the live page docs/demo/lobule), loaded by each in its head before the
// page is drawn: the one chosen with the palette toggle of the documentation, else the system's.
// The toggle stores it as "<site path>.__palette"; the site is two folders up from a page. Only
// this site's key: the project sites of one github.io origin share its storage.
try {
  const key = new URL("../../", location).pathname + ".__palette";
  const color = JSON.parse(localStorage.getItem(key))?.color;
  if (color && color.media !== "(prefers-color-scheme)") {
    document.documentElement.style.colorScheme = color.scheme === "slate" ? "dark" : "light";
  }
} catch {}
