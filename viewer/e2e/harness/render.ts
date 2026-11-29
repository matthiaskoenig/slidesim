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
  /**
   * Tells the resolution media queries that the ratio changed, as a browser does when a window
   * moves to another screen. Chromium's emulated ratio (CDP) changes `devicePixelRatio` but
   * neither fires their change event nor a ResizeObserver.
   */
  resolutionChanged(): void
  /** From now on no adapter is found: a lost device cannot be restored. */
  failAdapters(): void
  /** Draws, and tells how the draw settled. */
  draw(): Promise<'resolved' | `rejected: ${string}`>
  /**
   * Destroys the renderer, then draws once more; how that draw settled, the reason of the
   * device's loss, and whether the canvas is still configured.
   */
  destroy(): Promise<{ draw: string; lost: string; configured: boolean }>
  /**
   * The page background: `sentinel`, which no colormap entry has, for the pixel checks, or
   * `neutral`, a surface colour for the screenshots reviewed by eye.
   */
  background(kind: 'sentinel' | 'neutral'): void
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

// The resolution media queries of the page, for `resolutionChanged`.
const resolutions: MediaQueryList[] = []
const matchMedia = window.matchMedia.bind(window)
window.matchMedia = (query: string) => {
  const list = matchMedia(query)
  if (query.includes('resolution')) resolutions.push(list)
  return list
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
    if (!renderer) {
      renderer = await createRenderer(canvas)
      renderer.on('lost', () => window.harness.events.push('lost'))
      renderer.on('restored', () => {
        window.harness.events.push('restored')
        for (const done of waiting.splice(0)) done()
      })
    }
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
  resolutionChanged() {
    for (const list of resolutions.splice(0)) list.dispatchEvent(new Event('change'))
  },
  failAdapters() {
    navigator.gpu.requestAdapter = () => Promise.resolve(null)
  },
  draw() {
    return ready()
      .renderer.draw()
      .then(
        () => 'resolved' as const,
        (error: unknown) => `rejected: ${String(error)}` as const,
      )
  },
  async destroy() {
    const { renderer } = ready()
    const lostDevice = device
    if (!lostDevice) throw new Error('no device yet')
    renderer.destroy()
    renderer.destroy()
    const draw = await window.harness.draw()
    const lost = (await lostDevice.lost).reason
    let configured = true
    try {
      canvas.getContext('webgpu')?.getCurrentTexture()
    } catch {
      configured = false
    }
    return { draw, lost, configured }
  },
  background(kind) {
    document.documentElement.dataset.background = kind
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
