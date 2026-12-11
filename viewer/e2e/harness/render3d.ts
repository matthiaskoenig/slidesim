// The page of the 3D renderer's end-to-end tests: the mesh of a result/2 store drawn by the 3D
// renderer, and its 2D slice by the 2D renderer on a second canvas (the reference of the cut
// face), driven by the tests through `window.harness`. The tests send the values themselves.
import type { ColormapName } from '../../src/gpu/colormap'
import { createRenderer, type Renderer, type ValueKind } from '../../src/gpu/renderer'
import { projMatrix, unproject, viewMatrix, type Orbit, type Vec3 } from '../../src/gpu3d/orbit'
import {
  createRenderer3d,
  type Clip,
  type Mode3d,
  type Renderer3d,
} from '../../src/gpu3d/renderer3d'
import { box3, inPlane, type Box3, type SlicePlane } from '../../src/slice/plane'
import type { Mesh } from '../../src/source/types'
import { openZarrResult } from '../../src/source/zarr'

/** What the tests call. */
export interface Harness3d {
  /** Opens the store at `url` and gives its mesh to the 3D renderer; the mesh's box. */
  open(url: string): Promise<Box3>
  /** Sets the camera, then draws. */
  look(orbit: Orbit): Promise<void>
  /** The values (NaN: missing), the colormap and its range, linear or `log`, then draws. */
  values(
    kind: ValueKind,
    values: number[],
    colormap: ColormapName,
    range: [number, number],
    log?: boolean,
  ): Promise<void>
  /** The clip plane and its state, then draws; the planes the renderer told `sliced` of. */
  clip(plane: SlicePlane, clip: Clip): Promise<number>
  /** Draws again. */
  draw(): Promise<void>
  /** The edges on or off and the tags drawn, then draws. */
  lines(edges: boolean, tags: string[]): Promise<void>
  /** The point the renderer picks under the CSS px `px` of the 3D canvas. */
  pick(px: [number, number]): Promise<Vec3 | undefined>
  /** The points of picks of all of `pxs` asked for at once. */
  picks(pxs: [number, number][]): Promise<(Vec3 | undefined)[]>
  /** The opacity of the surface and cut face, then draws. */
  opacity(value: number): Promise<void>
  /** The mode and the levels of the iso-surfaces, then draws. */
  mode(mode: Mode3d, levels: number[]): Promise<void>
  /** The renderer's `notices()` joined, and the `notice` events so far. */
  notice(): { text: string; events: number }
  /** The bind groups of the 3D lines made so far (one per style of a layer). */
  lineGroups(): number
  /**
   * A pick whose frame was drawn and its read-back under way when the device is lost; the pick,
   * and the read-backs which failed (a buffer's `mapAsync` rejected) on the way.
   */
  pickThroughLoss(px: [number, number]): Promise<{ point: Vec3 | undefined; failed: number }>
  /**
   * Gives the renderer the store's mesh, then at once another copy of it, so that the first
   * one's surface is superseded while its worker runs; the workers alive right after the second
   * (both resolve).
   */
  supersede(url: string): Promise<number>
  /** The CSS px of the 3D canvas where each point (um) is drawn. */
  toPx(points: Vec3[]): [number, number][]
  /** The point of `plane` (um) under each CSS px of the 3D canvas. */
  onPlane(pxs: [number, number][], plane: SlicePlane): Vec3[]
  /** The 2D renderer of the same mesh on its slice at `plane`, with these values, drawn. */
  slice2d(
    plane: SlicePlane,
    kind: ValueKind,
    values: number[],
    colormap: ColormapName,
    range: [number, number],
  ): Promise<void>
  /** The CSS px of the 2D canvas where each point (um) of its slice across `axis` is drawn. */
  toPx2d(points: Vec3[], axis: 0 | 1 | 2): [number, number][]
  /**
   * A second panel of the mesh in the volume mode with the nodal `values` (on a small canvas of
   * its own), drawn; or, `undefined`, none.
   */
  second(values: number[] | undefined): Promise<void>
  /** Loses the device, as a driver reset would (`GPUDevice.destroy()`). */
  loseDevice(): void
  /** Resolves on the 3D renderer's next `restored`. */
  restored(): Promise<void>
  /** The 3D renderer's `lost` and `restored` events so far. */
  events: string[]
  /**
   * The page background: `sentinel`, which no colormap entry has, for the pixel checks, or
   * `neutral`, a surface colour for the screenshots reviewed by eye.
   */
  background(kind: 'sentinel' | 'neutral'): void
}

declare global {
  interface Window {
    harness3d: Harness3d
  }
}

// The device of the renderers, captured where it is created: the tests destroy it as the browser
// would on a loss, without an API for that on the renderer.
let device: GPUDevice | undefined
const requestDevice = Object.getOwnPropertyDescriptor(GPUAdapter.prototype, 'requestDevice')
  ?.value as (this: GPUAdapter, descriptor?: GPUDeviceDescriptor) => Promise<GPUDevice>
GPUAdapter.prototype.requestDevice = async function (this: GPUAdapter, descriptor) {
  device = await requestDevice.call(this, descriptor)
  return device
}
const waiting: (() => void)[] = []

// The bind groups of the 3D lines made: one per style of each layer.
let lineGroups = 0
const createBindGroup = Object.getOwnPropertyDescriptor(GPUDevice.prototype, 'createBindGroup')
  ?.value as (this: GPUDevice, descriptor: GPUBindGroupDescriptor) => GPUBindGroup
GPUDevice.prototype.createBindGroup = function (this: GPUDevice, descriptor) {
  if (descriptor.label === 'line 3d') lineGroups++
  return createBindGroup.call(this, descriptor)
}
let notices = 0

// The read-backs which failed, and the workers alive: wrapped where the browser makes them.
let failedReads = 0
const mapAsync = Object.getOwnPropertyDescriptor(GPUBuffer.prototype, 'mapAsync')?.value as (
  this: GPUBuffer,
  ...args: Parameters<GPUBuffer['mapAsync']>
) => Promise<undefined>
GPUBuffer.prototype.mapAsync = function (this: GPUBuffer, ...args) {
  return mapAsync.apply(this, args).catch((error: unknown) => {
    failedReads++
    throw error
  })
}
let workers = 0
const NativeWorker = window.Worker
window.Worker = class extends NativeWorker {
  private alive = true
  constructor(...args: ConstructorParameters<typeof Worker>) {
    super(...args)
    workers++
  }
  override terminate(): void {
    if (this.alive) workers--
    this.alive = false
    super.terminate()
  }
}

const canvas3d = document.querySelector<HTMLCanvasElement>('#view3d')
const canvas2d = document.querySelector<HTMLCanvasElement>('#view2d')
if (!canvas3d || !canvas2d) throw new Error('the harness has no canvases')
let renderer: Renderer3d | undefined
let reference: Renderer | undefined
let mesh: Mesh | undefined
let box: Box3 | undefined
let sliced = 0
/** The second panel of `second`, and its canvas. */
let second: { renderer: Renderer3d; canvas: HTMLCanvasElement } | undefined

function ready(): { renderer: Renderer3d; mesh: Mesh; box: Box3 } {
  if (!renderer || !mesh || !box) throw new Error('open a store first')
  return { renderer, mesh, box }
}

/** The 3D canvas's aspect, width over height. */
function aspect(canvas: HTMLCanvasElement): number {
  return canvas.clientWidth / canvas.clientHeight
}

window.harness3d = {
  events: [],
  async open(url) {
    const source = await openZarrResult(url)
    mesh = source.mesh
    box = box3(mesh.vertices)
    if (!renderer) {
      // `?isoLimit=`: the most triangles of the iso-surfaces; `?volumeBudget=`: the GPU memory
      // of the volume
      const query = new URLSearchParams(location.search)
      const limit = query.get('isoLimit')
      const budget = query.get('volumeBudget')
      renderer = await createRenderer3d(canvas3d, {
        ...(limit === null ? {} : { maxIsoTriangles: Number(limit) }),
        ...(budget === null ? {} : { volumeBudget: Number(budget) }),
      })
      renderer.on('sliced', () => sliced++)
      renderer.on('notice', () => notices++)
      renderer.on('lost', () => window.harness3d.events.push('lost'))
      renderer.on('restored', () => {
        window.harness3d.events.push('restored')
        for (const done of waiting.splice(0)) done()
      })
    }
    await renderer.setMesh(mesh)
    await renderer.draw()
    return box
  },
  async look(orbit) {
    const { renderer } = ready()
    renderer.setOrbit(orbit)
    await renderer.draw()
  },
  async values(kind, values, colormap, range, log = false) {
    const { renderer } = ready()
    renderer.setValues(kind, Float64Array.from(values))
    renderer.setColormap(colormap, range, log)
    await renderer.draw()
  },
  async clip(plane, clip) {
    const { renderer } = ready()
    renderer.setSlice(plane)
    renderer.setClip(clip)
    await renderer.draw()
    return sliced
  },
  async draw() {
    await ready().renderer.draw()
  },
  async lines(edges, tags) {
    const { renderer } = ready()
    renderer.setEdges(edges)
    renderer.setTags(tags)
    await renderer.draw()
  },
  pick(px) {
    return ready().renderer.pick(px)
  },
  picks(pxs) {
    const { renderer } = ready()
    return Promise.all(pxs.map((px) => renderer.pick(px)))
  },
  async opacity(value) {
    const { renderer } = ready()
    renderer.setOpacity(value)
    await renderer.draw()
  },
  async mode(mode, levels) {
    const { renderer } = ready()
    renderer.setMode(mode)
    renderer.setIso(levels)
    await renderer.draw()
  },
  notice() {
    return { text: ready().renderer.notices().join(' '), events: notices }
  },
  lineGroups() {
    return lineGroups
  },
  async pickThroughLoss(px) {
    const { renderer } = ready()
    if (!device) throw new Error('no device yet')
    const lost = device
    const before = failedReads
    const point = renderer.pick(px)
    // after the renderer's frame (its animation frame was asked for first): the read-back is
    // under way
    await new Promise((done) => requestAnimationFrame(done))
    lost.destroy()
    return { point: await point, failed: failedReads - before }
  },
  async supersede(url) {
    const { renderer } = ready()
    const first = (await openZarrResult(url)).mesh
    const second = (await openZarrResult(url)).mesh
    const superseded = renderer.setMesh(first)
    const current = renderer.setMesh(second)
    // the worker of the first mesh ended, that of the second at work
    const alive = workers
    await Promise.all([superseded, current])
    mesh = second
    await renderer.draw()
    return alive
  },
  toPx(points) {
    const { renderer, box } = ready()
    const o = renderer.orbit()
    const view = viewMatrix(o)
    const proj = projMatrix(o, aspect(canvas3d), box)
    const at = (m: Float32Array, k: number) => m[k] ?? 0
    const mul = (m: Float32Array, v: readonly number[]) =>
      [0, 1, 2, 3].map((r) => [0, 1, 2, 3].reduce((s, c) => s + at(m, 4 * c + r) * (v[c] ?? 0), 0))
    return points.map((p) => {
      const [x = 0, y = 0, , w = 1] = mul(proj, mul(view, [...p, 1]))
      return [((x / w + 1) / 2) * canvas3d.clientWidth, ((1 - y / w) / 2) * canvas3d.clientHeight]
    })
  },
  onPlane(pxs, plane) {
    const { renderer, box } = ready()
    const o = renderer.orbit()
    return pxs.map((px) => {
      const ndc = (z: number): Vec3 => [
        (2 * px[0]) / canvas3d.clientWidth - 1,
        1 - (2 * px[1]) / canvas3d.clientHeight,
        z,
      ]
      const near = unproject(o, aspect(canvas3d), box, ndc(0))
      const far = unproject(o, aspect(canvas3d), box, ndc(1))
      const a = plane.axis
      const s = (plane.position - near[a]) / (far[a] - near[a])
      return [0, 1, 2].map((k) => near[k as 0] + s * (far[k as 0] - near[k as 0])) as Vec3
    })
  },
  async slice2d(plane, kind, values, colormap, range) {
    const { mesh } = ready()
    if (!reference) {
      reference = await createRenderer(canvas2d)
      reference.setMesh(mesh)
    }
    reference.setSlice(plane)
    reference.view.fit()
    reference.setValues(kind, Float64Array.from(values))
    reference.setColormap(colormap, range, false)
    await reference.draw()
  },
  toPx2d(points, axis) {
    const view = reference?.view
    if (!view) throw new Error('draw the 2D slice first')
    return points.map((p) => view.toPx(inPlane(p, axis)))
  },
  loseDevice() {
    if (!device) throw new Error('no device yet')
    device.destroy()
  },
  restored() {
    return new Promise((done) => waiting.push(done))
  },
  background(kind) {
    document.documentElement.dataset.background = kind
  },
  async second(values) {
    const { mesh } = ready()
    if (!values) {
      second?.renderer.destroy()
      second?.canvas.remove()
      second = undefined
      return
    }
    if (!second) {
      const canvas = document.createElement('canvas')
      canvas.style.width = '200px'
      canvas.style.height = '150px'
      document.body.append(canvas)
      second = { renderer: await createRenderer3d(canvas), canvas }
      await second.renderer.setMesh(mesh)
      second.renderer.setMode('volume')
    }
    second.renderer.setValues('nodal', Float64Array.from(values))
    await second.renderer.draw()
  },
}
