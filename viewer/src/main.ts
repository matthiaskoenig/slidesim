// The pages of the viewer: the viewer on the whole page. The app's page (index.html, and the
// viewer's page of the docs) has none in its HTML and gets one, on the store of `?result=<url>`
// and the slide of `?slide=<url>`; the live page (docs/demo/lobule) has its own,
// `<slidesim-viewer live="./">`, whose kernel workers `?workers=N` sets. A store opened from the
// viewer's form goes into the URL, so that a reload or a link shows it again.
import { register, VIEWER_TAG } from './element'

const params = new URLSearchParams(location.search)
const viewer = document.querySelector(VIEWER_TAG) ?? document.createElement(VIEWER_TAG)
for (const name of ['result', 'slide', 'theme', 'workers'] as const) {
  const value = params.get(name)
  if (value) viewer.setAttribute(name, value)
}
// defined after its attributes are set: an element of the page's HTML upgrades with all of them
register()
// the page's own surface (index.html) follows a scheme asked for by name, as the viewer does
const theme = params.get('theme')
if (theme === 'light' || theme === 'dark') document.documentElement.style.colorScheme = theme
viewer.addEventListener('open', (event) => {
  const [url] = (event as CustomEvent<[string]>).detail
  const next = new URL(location.href)
  next.searchParams.set('result', url)
  history.replaceState(null, '', next)
})
if (!viewer.isConnected) document.body.append(viewer)
