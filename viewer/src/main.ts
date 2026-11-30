// The pages of the viewer: the viewer on the whole page. The app's page (index.html, and the
// viewer's page of the docs) has none in its HTML and gets one, on the store of `?result=<url>`
// and the slide of `?slide=<url>`; the live page (docs/demo/lobule) has its own,
// `<slidesim-viewer live="./">`, whose kernel workers `?workers=N` sets. Both show the variables
// of `?vars=S,P`. A store opened from the viewer's form and the variables chosen go into the URL,
// so that a reload or a link shows them again.
import { register, VIEWER_TAG } from './element'

const params = new URLSearchParams(location.search)
const viewer = document.querySelector(VIEWER_TAG) ?? document.createElement(VIEWER_TAG)
for (const name of ['result', 'slide', 'vars', 'theme', 'workers'] as const) {
  const value = params.get(name)
  if (value) viewer.setAttribute(name, value)
}
// defined after its attributes are set: an element of the page's HTML upgrades with all of them
register()
// the page's own surface (index.html) follows a scheme asked for by name, as the viewer does
const theme = params.get('theme')
if (theme === 'light' || theme === 'dark') document.documentElement.style.colorScheme = theme
/** `name` set to `value` in the page's URL, its commas as they are (`?vars=S,P`). */
function remember(name: string, value: string): void {
  const next = new URL(location.href)
  next.searchParams.set(name, value)
  next.search = next.search.replace(/%2C/gi, ',')
  history.replaceState(null, '', next)
}
viewer.addEventListener('open', (event) => {
  remember('result', (event as CustomEvent<[string]>).detail[0])
})
viewer.addEventListener('vars', (event) => {
  remember('vars', (event as CustomEvent<[string]>).detail[0])
})
if (!viewer.isConnected) document.body.append(viewer)
