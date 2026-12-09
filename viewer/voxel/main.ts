// The voxel viewer's page (voxel.html): `?store=` (URLs, comma separated), `?budget=` (MiB) and
// `?v=` (the view state) become the element's attributes; the state it reports goes back into the
// URL, so that a reload or a shared link shows the same view.
import { register, VOXEL_VIEWER_TAG } from './element'

const viewer =
  document.querySelector(VOXEL_VIEWER_TAG) ??
  document.body.appendChild(document.createElement(VOXEL_VIEWER_TAG))
const params = new URLSearchParams(location.search)
for (const name of ['store', 'budget', 'v'] as const) {
  const value = params.get(name)
  if (value) viewer.setAttribute(name, value)
}
register()
viewer.addEventListener('state', (event) => {
  const next = new URL(location.href)
  next.searchParams.set('v', (event as CustomEvent<[string]>).detail[0])
  history.replaceState(null, '', next)
})
