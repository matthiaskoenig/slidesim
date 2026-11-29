// The page of the renderer's end-to-end tests: a result/1 store drawn by the renderer, driven
// by the tests through `window.harness`.
import type { ColormapName } from '../../src/gpu/colormap'
import { cellIndexOfTriangles, perTriangle } from '../../src/gpu/geometry'
import { createRenderer, type Renderer } from '../../src/gpu/renderer'
import type { ResultMeta, ResultSource } from '../../src/source/types'
import { openZarrResult } from '../../src/source/zarr'

export type Range = [number, number] | 'auto'

/** What the tests call. */
export interface Harness {
  /** Opens the store at `url` and draws its mesh, fitted, without values; its root attributes. */
  open(url: string): Promise<ResultMeta>
  /** Draws field `id` at time index `t`; `auto` ranges over its values. Resolves to the range. */
  field(id: string, t: number, colormap: ColormapName, range: Range): Promise<[number, number]>
  /** Draws cell value `name` at time index `t`, as `field`. */
  cells(name: string, t: number, colormap: ColormapName, range: Range): Promise<[number, number]>
  /** Zooms by `factor` about the canvas point `px` (CSS px), then draws. */
  zoom(px: [number, number], factor: number): Promise<void>
  /** Sets the layers, then draws. */
  layers(options: { edges?: boolean; tags?: string[]; opacity?: number }): Promise<void>
  /** CSS px of the canvas of a point in um. */
  toPx(um: [number, number]): [number, number]
  /** Loses the device, as a driver reset would (`GPUDevice.destroy()`). */
  loseDevice(): void
  /** The renderer's `lost` and `restored` events so far. */
  events: string[]
  /** Resolves on the next `restored`. */
  restored(): Promise<void>
}

declare global {
  interface Window {
    harness: Harness
  }
}

// The device of the renderer, captured where it is created: the tests destroy it as the browser
// would on a loss, without an API for that on the renderer.
let device: GPUDevice | undefined
const requestDevice = Object.getOwnPropertyDescriptor(GPUAdapter.prototype, 'requestDevice')
  ?.value as (this: GPUAdapter, descriptor?: GPUDeviceDescriptor) => Promise<GPUDevice>
GPUAdapter.prototype.requestDevice = async function (this: GPUAdapter, descriptor) {
  device = await requestDevice.call(this, descriptor)
  return device
}

const canvas = document.querySelector('canvas')
if (!canvas) throw new Error('the harness has no canvas')
let renderer: Renderer | undefined
let source: ResultSource | undefined
const waiting: (() => void)[] = []

function ready(): { renderer: Renderer; source: ResultSource } {
  if (!renderer || !source) throw new Error('open a store first')
  return { renderer, source }
}

window.harness = {
  events: [],
  async open(url) {
    source = await openZarrResult(url)
    renderer ??= await createRenderer(canvas)
    renderer.on('lost', () => window.harness.events.push('lost'))
    renderer.on('restored', () => {
      window.harness.events.push('restored')
      for (const done of waiting.splice(0)) done()
    })
    renderer.setMesh(source.mesh)
    renderer.view.fit()
    await renderer.draw()
    return source.meta
  },
  async field(id, t, colormap, range) {
    const { renderer, source } = ready()
    const values = await source.field(id, t)
    renderer.setValues('nodal', values)
    const lohi = range === 'auto' ? extent(values) : range
    renderer.setColormap(colormap, lohi)
    await renderer.draw()
    return lohi
  },
  async cells(name, t, colormap, range) {
    const { renderer, source } = ready()
    const index = cellIndexOfTriangles(source.mesh.element, source.cellElement)
    const values = perTriangle(index, await source.cells(name, t))
    renderer.setValues('element', values)
    const lohi = range === 'auto' ? extent(values) : range
    renderer.setColormap(colormap, lohi)
    await renderer.draw()
    return lohi
  },
  async zoom(px, factor) {
    const { renderer } = ready()
    renderer.view.zoomAt(px, factor)
    await renderer.draw()
  },
  async layers({ edges, tags, opacity }) {
    const { renderer } = ready()
    if (edges !== undefined) renderer.setEdges(edges)
    if (tags !== undefined) renderer.setTags(tags)
    if (opacity !== undefined) renderer.setOpacity(opacity)
    await renderer.draw()
  },
  toPx(um) {
    return ready().renderer.view.toPx(um)
  },
  loseDevice() {
    if (!device) throw new Error('no device yet')
    device.destroy()
  },
  restored() {
    return new Promise((done) => waiting.push(done))
  },
}

/** The smallest and largest finite value. */
function extent(values: Float64Array): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    lo = Math.min(lo, v)
    hi = Math.max(hi, v)
  }
  return lo <= hi ? [lo, hi] : [0, 1]
}
