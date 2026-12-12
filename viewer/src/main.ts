// The pages of the viewer: the viewer on the whole page. The app's page (index.html) has none in
// its HTML and gets one, on the store of `?result=<url>` and the slide of `?slide=<url>`; the
// viewer's pages of the docs (docs/viewer/app, app3d) have theirs, on their example with the
// view it opens on (`vars`, `time`), which another store, of `?result=` or of the viewer's form,
// opens without; the live page (docs/demo/lobule) has its own, `<voxstrata-viewer live="./">`,
// whose kernel workers `?workers=N` sets and whose scene `?scene=slab3d` or `slab3d150` (a 3D
// slab; else the 2D lobule). All show the variables of `?vars=S,P` and the pinned points of
// `?pins=x1,y1;x2,y2` (um; `x,y,z` on a 3D result), a 3D result on the slice of `?slice=z:150`
// or in the 3D view of `?view=3d` (its mode `?mode=cutaway|iso`, its camera `?cam=`, the clip by
// the slice's plane `?clip=on|off` keeping the side `?side=below|above`, the levels of its iso
// mode `?iso=`, its vessel trees shown `?trees=`, their opacity `?vop=` and whole `?wtrees=1`),
// the pressure lines `?plines=1` and the flow arrows `?arrows=1` (their opacity `?aop=0.5`) of a
// perfusion, a voxel store's atlas of `?budget=512` MiB on the GPU, and a store at the output time
// nearest `?time=960` (s; the live page has no use for it). A store opened from the viewer's
// form, the variables chosen, the points pinned, the slice, the time, the 3D view, the perfusion
// drawn and the live page's scene go into the URL, so that a reload or a link shows them again.
import { register, VIEWER_TAG } from './element'

const params = new URLSearchParams(location.search)
const viewer = document.querySelector(VIEWER_TAG) ?? document.createElement(VIEWER_TAG)
/** The attributes of the view of a page's example, which is not that of another store. */
const EXAMPLE_VIEW = [
  'slide',
  'vars',
  'pins',
  'slice',
  'time',
  'view',
  'mode',
  'cam',
  'clip',
  'side',
  'iso',
  'plines',
  'arrows',
  'aop',
  'trees',
  'vop',
  'wtrees',
] as const
if (params.get('result')) {
  for (const name of EXAMPLE_VIEW) viewer.removeAttribute(name)
}
for (const name of [
  'result',
  'budget',
  'slide',
  'vars',
  'pins',
  'slice',
  'time',
  'view',
  'mode',
  'cam',
  'clip',
  'side',
  'iso',
  'plines',
  'arrows',
  'aop',
  'trees',
  'vop',
  'wtrees',
  'theme',
  'workers',
  'scene',
] as const) {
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
  // as `?result=` opens it, so that a reload shows the same: without the view of the example,
  // with that of the URL (the choices made since)
  const now = new URLSearchParams(location.search)
  for (const name of EXAMPLE_VIEW) {
    const value = now.get(name)
    if (value) viewer.setAttribute(name, value)
    else viewer.removeAttribute(name)
  }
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
for (const name of [
  'time',
  'view',
  'mode',
  'cam',
  'clip',
  'side',
  'iso',
  'plines',
  'arrows',
  'aop',
  'trees',
  'vop',
  'wtrees',
] as const) {
  viewer.addEventListener(name, (event) => {
    remember(name, (event as CustomEvent<[string]>).detail[0])
  })
}
viewer.addEventListener('scene', (event) => {
  remember('scene', (event as CustomEvent<[string]>).detail[0])
})
if (!viewer.isConnected) document.body.append(viewer)
