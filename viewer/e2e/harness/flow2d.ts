// The page of the end-to-end tests of the pressure lines and flow arrows of the 2D renderer
// (flow2d.spec.ts): a result/2 store with its perfusion drawn by the renderer, driven by the
// tests through `window.flowHarness`, beside the CPU's geometry (flow2d.ts), the oracle.
import { flowGeometry } from '../../src/gpu/flow2d'
import { createRenderer, type FlowKey, type Renderer } from '../../src/gpu/renderer'
import { locateTet } from '../../src/slice/locate3d'
import type { SlicePlane } from '../../src/slice/plane'
import type { MeshSource } from '../../src/source/types'
import { openZarrResult } from '../../src/source/zarr'

/** What the tests call. */
export interface FlowHarness {
  /** Opens the store at `url` and draws its mesh, fitted, with its perfusion (none on). */
  open(url: string): Promise<void>
  /** Draws field `id` at time index `t` in viridis over `range`. */
  field(id: string, t: number, range: [number, number]): Promise<void>
  /** The slice of a 3D store at `x[axis] = position` um, drawn. */
  slice(axis: 0 | 1 | 2, position: number): Promise<void>
  /** Sets the layers, then draws. */
  layers(options: {
    lines?: boolean
    arrows?: boolean
    arrowOpacity?: number
    edges?: boolean
    tags?: string[]
    opacity?: number
    flow?: boolean
  }): Promise<void>
  /** Centres the view on `um` at `scale` CSS px per um, then draws. */
  lookAt(um: [number, number], scale: number): Promise<void>
  /** CSS px of the canvas of a point in um. */
  toPx(um: [number, number]): [number, number]
  /** What the legend says of what is drawn. */
  key(): FlowKey | undefined
  /** The CPU's geometry of the picture drawn: the lines' segments and the arrows' feet. */
  geometry(plane?: SlicePlane): {
    lines: number[]
    levels: number[]
    step: number
    feet: number[]
    /** Per foot: its speed and its reach. */
    extra: number[]
    counts: number[]
    spacing: number
    vmax: number
  }
  /**
   * The velocity of the cell of a 3D store at `point` (um); none off it or on a face between two
   * cells (the cells about it differ).
   */
  velocityAt(point: [number, number, number]): number[] | undefined
  /** Draws, and tells how the draw settled. */
  draw(): Promise<string>
  /** `sentinel` (no colormap entry has it) for the pixel checks, `neutral` for a look by eye. */
  background(kind: 'sentinel' | 'neutral'): void
}

declare global {
  interface Window {
    flowHarness: FlowHarness
  }
}

const canvas = document.querySelector('canvas')
if (!canvas) throw new Error('the harness has no canvas')
let renderer: Renderer | undefined
let source: MeshSource | undefined

function ready(): { renderer: Renderer; source: MeshSource } {
  if (!renderer || !source) throw new Error('open a store first')
  return { renderer, source }
}

window.flowHarness = {
  async open(url) {
    source = await openZarrResult(url)
    renderer ??= await createRenderer(canvas)
    renderer.setMesh(source.mesh)
    renderer.setFlow(source.flow)
    renderer.view.fit()
    await renderer.draw()
  },
  async field(id, t, range) {
    const { renderer, source } = ready()
    renderer.setValues('nodal', await source.field(id, t))
    renderer.setColormap('viridis', range, false)
    await renderer.draw()
  },
  async slice(axis, position) {
    const { renderer } = ready()
    renderer.setSlice({ axis, position })
    await renderer.draw()
  },
  async layers({ lines, arrows, arrowOpacity, edges, tags, opacity, flow }) {
    const { renderer, source } = ready()
    if (flow !== undefined) renderer.setFlow(flow ? source.flow : undefined)
    if (lines !== undefined) renderer.setPressureLines(lines)
    if (arrows !== undefined) renderer.setFlowArrows(arrows)
    if (arrowOpacity !== undefined) renderer.setArrowOpacity(arrowOpacity)
    if (edges !== undefined) renderer.setEdges(edges)
    if (tags !== undefined) renderer.setTags(tags)
    if (opacity !== undefined) renderer.setOpacity(opacity)
    await renderer.draw()
  },
  async lookAt(um, scale) {
    const { renderer } = ready()
    renderer.view.lookAt(um, scale)
    await renderer.draw()
  },
  toPx(um) {
    return ready().renderer.view.toPx(um)
  },
  key() {
    return ready().renderer.flowKey()
  },
  geometry(plane) {
    const { source } = ready()
    if (!source.flow) throw new Error('the store has no perfusion')
    const g = flowGeometry(source.mesh, source.flow, plane)
    return {
      lines: Array.from(g.lines),
      levels: g.levels,
      step: g.step,
      feet: Array.from(g.arrows.feet),
      // an unbounded reach as the JSON of the page's reply takes it
      extra: Array.from(g.arrows.extra, (v) => (Number.isFinite(v) ? v : 1e30)),
      counts: Array.from(g.arrows.counts),
      spacing: g.arrows.spacing,
      vmax: g.vmax,
    }
  },
  velocityAt(point) {
    const { source } = ready()
    const nudges = [0, 1e-3, -1e-3]
    const cells = new Set(
      nudges.flatMap((d) =>
        [0, 1, 2].map((k) => {
          const p: [number, number, number] = [...point]
          p[k] = (p[k] ?? 0) + d
          return locateTet(source.mesh, p)?.tet ?? -1
        }),
      ),
    )
    const [c = -1] = cells
    if (cells.size !== 1 || c < 0) return undefined
    return [0, 1, 2].map((k) => source.flow?.velocity[3 * c + k] ?? NaN)
  },
  draw() {
    return ready()
      .renderer.draw()
      .then(
        () => 'resolved',
        (error: unknown) => `rejected: ${String(error)}`,
      )
  },
  background(kind) {
    document.documentElement.dataset.background = kind
  },
}
