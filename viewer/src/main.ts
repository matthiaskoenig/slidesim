// The app's page (index.html): the viewer on the whole page, on the store of `?result=<url>` and
// the slide of `?slide=<url>`. A store opened from the viewer's form goes into the URL, so that a
// reload or a link shows it again.
import { register, VIEWER_TAG } from './element'

register()

const params = new URLSearchParams(location.search)
const viewer = document.createElement(VIEWER_TAG)
for (const name of ['result', 'slide', 'theme'] as const) {
  const value = params.get(name)
  if (value) viewer.setAttribute(name, value)
}
// the page's own surface (index.html) follows a scheme asked for by name, as the viewer does
const theme = params.get('theme')
if (theme === 'light' || theme === 'dark') document.documentElement.style.colorScheme = theme
viewer.addEventListener('open', (event) => {
  const [url] = (event as CustomEvent<[string]>).detail
  const next = new URL(location.href)
  next.searchParams.set('result', url)
  history.replaceState(null, '', next)
})
document.body.append(viewer)
