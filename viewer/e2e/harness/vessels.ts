// The page of the vessels' end-to-end tests: the mesh of a result/2 store and its vessel trees
// drawn by the 3D renderer, driven by the tests through `window.vessels`. The tests send the
// values themselves; the trees are the store's, or others the tests give.
import type { ColormapName } from '../../src/gpu/colormap'
import type { ValueKind } from '../../src/gpu/renderer'
import { projMatrix, viewMatrix, type Orbit, type Vec3 } from '../../src/gpu3d/orbit'
import {
  createRenderer3d,
  renderer3dStats,
  type Clip,
  type Mode3d,
  type Renderer3d,
  type Seen,
} from '../../src/gpu3d/renderer3d'
import type { Box3, SlicePlane } from '../../src/slice/plane'
import { box3 } from '../../src/slice/plane'
import type { Flow, Mesh, Vessels } from '../../src/source/types'
import { openZarrResult } from '../../src/source/zarr'

/** Vessels as a test sends them: plain arrays. */
export interface PlainVessels {
  start: number[]
  end: number[]
  radius: number[]
  tree: number[]
  trees: string[]
}

/** What the tests call. */
export interface VesselsHarness {
  /** Opens the store at `url`: its mesh and its trees to the renderer; the mesh's box. */
  open(url: string): Promise<Box3>
  /** Other trees than the store's (none: no tubes), then draws. */
  trees(vessels: PlainVessels | undefined): Promise<void>
  /** The camera, then draws. */
  look(orbit: Orbit): Promise<void>
  /** The values, the colormap and its range, then draws. */
  values(
    kind: ValueKind,
    values: number[],
    colormap: ColormapName,
    range: [number, number],
  ): Promise<void>
  /** The clip plane and its state, then draws. */
  clip(plane: SlicePlane, clip: Clip): Promise<void>
  /** The tissue's opacity, then draws. */
  opacity(value: number): Promise<void>
  /** The trees shown and the vessels' opacity, then draws. */
  vessels(shown: string[], opacity: number): Promise<void>
  /** The edges on or off, then draws. */
  edges(on: boolean): Promise<void>
  /** The whole trees on or off, then draws. */
  whole(on: boolean): Promise<void>
  /** The renderer's notices, joined. */
  notices(): string
  /** The mode and the levels of the iso-surfaces, then draws. */
  mode(mode: Mode3d, levels: number[]): Promise<void>
  /** What the renderer picks under the CSS px `px`: the point and the vessel there. */
  pick(px: [number, number]): Promise<Omit<Seen, 'orbit'> | undefined>
  /** The CSS px of the canvas where each point (um) is drawn. */
  toPx(points: Vec3[]): [number, number][]
  /** Turns the camera by `step` radians of yaw `frames` times, a frame each; the frames' ms. */
  turn(frames: number, step: number): Promise<number[]>
  /** The page background: `sentinel` for the pixel checks, `neutral` for the screenshots. */
  background(kind: 'sentinel' | 'neutral'): void
  /** The store's perfusion: its pressure lines and its flow arrows on or off. */
  flow(lines: boolean, arrows: boolean): Promise<void>
}

declare global {
  interface Window {
    vessels: VesselsHarness
  }
}

const canvas = document.querySelector<HTMLCanvasElement>('#view3d')
if (!canvas) throw new Error('the harness has no canvas')
const view: HTMLCanvasElement = canvas
let renderer: Renderer3d | undefined
let mesh: Mesh | undefined
let box: Box3 | undefined
let flow: Flow | undefined

function ready(): { renderer: Renderer3d; mesh: Mesh; box: Box3 } {
  if (!renderer || !mesh || !box) throw new Error('open a store first')
  return { renderer, mesh, box }
}

/** Plain arrays as the source's typed ones. */
function typed(v: PlainVessels): Vessels {
  return {
    start: Float64Array.from(v.start),
    end: Float64Array.from(v.end),
    radius: Float64Array.from(v.radius),
    tree: Uint32Array.from(v.tree),
    trees: v.trees,
  }
}

window.vessels = {
  async open(url) {
    const source = await openZarrResult(url)
    mesh = source.mesh
    box = box3(mesh.vertices)
    // `?boxes=1`: every tube in its box, no quad
    const boxes = new URLSearchParams(location.search).get('boxes') === '1'
    renderer ??= await createRenderer3d(view, { tubeBoxes: boxes })
    await renderer.setMesh(mesh)
    renderer.setVessels(source.vessels)
    flow = source.flow
    await renderer.draw()
    return box
  },
  async flow(lines, arrows) {
    const { renderer } = ready()
    renderer.setFlow(flow)
    renderer.setPressureLines(lines)
    renderer.setFlowArrows(arrows)
    await renderer.draw()
  },
  async trees(vessels) {
    const { renderer } = ready()
    renderer.setVessels(vessels && typed(vessels))
    await renderer.draw()
  },
  async look(orbit) {
    const { renderer } = ready()
    renderer.setOrbit(orbit)
    await renderer.draw()
  },
  async values(kind, values, colormap, range) {
    const { renderer } = ready()
    renderer.setValues(kind, Float64Array.from(values))
    renderer.setColormap(colormap, range, false)
    await renderer.draw()
  },
  async clip(plane, clip) {
    const { renderer } = ready()
    renderer.setSlice(plane)
    renderer.setClip(clip)
    await renderer.draw()
  },
  async opacity(value) {
    const { renderer } = ready()
    renderer.setOpacity(value)
    await renderer.draw()
  },
  async vessels(shown, opacity) {
    const { renderer } = ready()
    renderer.setTrees(shown)
    renderer.setVesselOpacity(opacity)
    await renderer.draw()
  },
  async edges(on) {
    const { renderer } = ready()
    renderer.setEdges(on)
    await renderer.draw()
  },
  async whole(on) {
    const { renderer } = ready()
    renderer.setWholeTrees(on)
    await renderer.draw()
  },
  notices() {
    return ready().renderer.notices().join(' ')
  },
  async mode(mode, levels) {
    const { renderer } = ready()
    renderer.setMode(mode)
    renderer.setIso(levels)
    await renderer.draw()
  },
  async pick(px) {
    const seen = await ready().renderer.pickSeen(px)
    return seen && { point: seen.point, vessel: seen.vessel }
  },
  toPx(points) {
    const { renderer, box } = ready()
    const o = renderer.orbit()
    const viewM = viewMatrix(o)
    const proj = projMatrix(o, view.clientWidth / view.clientHeight, box)
    const at = (m: Float32Array, k: number) => m[k] ?? 0
    const mul = (m: Float32Array, v: readonly number[]) =>
      [0, 1, 2, 3].map((r) => [0, 1, 2, 3].reduce((s, c) => s + at(m, 4 * c + r) * (v[c] ?? 0), 0))
    return points.map((p) => {
      const [x = 0, y = 0, , w = 1] = mul(proj, mul(viewM, [...p, 1]))
      return [((x / w + 1) / 2) * view.clientWidth, ((1 - y / w) / 2) * view.clientHeight]
    })
  },
  async turn(frames, step) {
    const { renderer } = ready()
    const before = renderer3dStats().timed
    for (let k = 0; k < frames; k++) {
      const o = renderer.orbit()
      renderer.setOrbit({ ...o, yaw: o.yaw + step })
      await renderer.draw()
    }
    const stats = renderer3dStats()
    return stats.frameMs.slice(-(stats.timed - before))
  },
  background(kind) {
    document.documentElement.dataset.background = kind
  },
}
