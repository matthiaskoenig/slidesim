// The pages of the viewer: the viewer on the whole page. The app's page (index.html, and the
// viewer's page of the docs) has none in its HTML and gets one, on the store of `?result=<url>`
// and the slide of `?slide=<url>`; the live page (docs/demo/lobule) has its own,
// `<slidesim-viewer live="./">`, whose kernel workers `?workers=N` sets. Both show the variables
// of `?vars=S,P` and the pinned points of `?pins=x1,y1;x2,y2` (um; `x,y,z` on a 3D result), a 3D
// result on the slice of `?slice=z:150`. A store opened from the viewer's form, the variables
// chosen, the points pinned and the slice go into the URL, so that a reload or a link shows them
// again.
import { register, VIEWER_TAG } from './element'

const params = new URLSearchParams(location.search)
const viewer = document.querySelector(VIEWER_TAG) ?? document.createElement(VIEWER_TAG)
for (const name of ['result', 'slide', 'vars', 'pins', 'slice', 'theme', 'workers'] as const) {
  const value = params.get(name)
  if (value) viewer.setAttribute(name, value)
}
// defined after its attributes are set: an element of the page's HTML upgrades with all of them
register()
// the page's own surface (index.html) follows a scheme asked for by name, as the viewer does
const theme = params.get('theme')
if (theme === 'light' || theme === 'dark') document.documentElement.style.colorScheme = theme
/**
 * `name` set to `value` in the page's URL, its commas, semicolons and colons as they are
 * (`?pins=1,2;3,4`, `?slice=z:150`); empty, `name` is left out.
 */
function remember(name: string, value: string): void {
  const next = new URL(location.href)
  if (value) next.searchParams.set(name, value)
  else next.searchParams.delete(name)
  next.search = next.search.replace(/%2C/gi, ',').replace(/%3B/gi, ';').replace(/%3A/gi, ':')
  history.replaceState(null, '', next)
}
viewer.addEventListener('open', (event) => {
  remember('result', (event as CustomEvent<[string]>).detail[0])
})
viewer.addEventListener('vars', (event) => {
  remember('vars', (event as CustomEvent<[string]>).detail[0])
})
viewer.addEventListener('pins', (event) => {
  remember('pins', (event as CustomEvent<[string]>).detail[0])
})
viewer.addEventListener('slice', (event) => {
  remember('slice', (event as CustomEvent<[string]>).detail[0])
})
if (!viewer.isConnected) document.body.append(viewer)
