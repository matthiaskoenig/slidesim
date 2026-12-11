// The vessel trees of a voxel store as tubes of their radii in the 3D views: the 3D viewer's tubes
// (src/gpu3d/tubes.ts), lit round cones of their radii joined without a gap, cut by the grid's box
// and the cutaway's (with caps where they cut). A store's pieces are short beside their radii
// (about 200 um long, up to some mm wide): a run of them along one straight vessel is drawn as one
// tube (`vesselChains`), coloured along it piece by piece (`pieceColours`: by the lumen
// concentration, or the tree; a piece's value is one, as the lines show it); a tube of each piece
// would draw the same pixels tens of times over. They are drawn with `ISO_SAMPLES` samples, as their
// outline is: into the iso view's pass among its surfaces, and in the volume view into a pass of
// their own before the volume, whose rays end at that pass's depth (`VolumeFrame.depth`). A pick
// (pick-pass.ts) draws them as the 3D viewer's picks do (`TubePass.encodePicks`): the depth of the
// tube under the pixel and its run's id, which `hit` turns into the store's piece there.
import { eye, invertMatrix, type Orbit, type Vec3 } from '../../src/gpu3d/orbit'
import {
  TubePass,
  tubesWithin,
  VesselState,
  type Bands,
  type TubeFrame,
  type VesselHit,
} from '../../src/gpu3d/tubes'
import type { Box3 } from '../../src/slice/plane'
import type { Vessels } from '../../src/source/types'
import { ISO_SAMPLES } from './iso-pass'
import { multiply } from './plane'

/** What a frame draws the tubes with. */
export interface TubesView {
  /** World (um) to clip, column-major. */
  viewProj: Float32Array
  /** The camera of `viewProj`. */
  orbit: Orbit
  /** The target's size, device px. */
  viewport: [number, number]
  /** The cutaway's box kept, um; none: the grid's. */
  clip?: { min: Vec3; max: Vec3 }
}

/** The runs of a store's pieces along straight vessels (`vesselChains`). */
export interface VesselChains {
  /** A segment per run: from the start of its first piece to the end of its last. */
  vessels: Vessels
  /** The pieces of run k in their order: `pieces[first[k]]` to `pieces[first[k + 1] - 1]`. */
  first: Uint32Array
  pieces: Uint32Array
  /** The start of each piece of `pieces` along its run (0 the run's start, 1 its end). */
  at: Float32Array
}

/**
 * The runs of `vessels`' pieces along straight vessels: a piece and the next one are of the same
 * run where it is the only piece of its tree starting where it ends and the next the only one
 * ending there, of the same radius, and in the same direction (to a part in 1e9), and the next is
 * no cone: `tubeSet` makes a piece a cone to the widest piece starting at its end, so that one which
 * ends where the radius changes or the tree branches is a run of its own. So a run's tube has the
 * radii of its pieces' tubes everywhere: a cylinder where they are, the cone where one is.
 */
export function vesselChains(vessels: Vessels): VesselChains {
  const { start, end, radius, tree } = vessels
  const n = radius.length
  const key = (points: Float64Array, k: number) =>
    `${String(tree[k])},${String(points[3 * k])},${String(points[3 * k + 1])},${String(points[3 * k + 2])}`
  const starting = new Map<string, number[]>()
  const ending = new Map<string, number>()
  for (let k = 0; k < n; k++) {
    const at = key(start, k)
    const list = starting.get(at)
    if (list) list.push(k)
    else starting.set(at, [k])
    const to = key(end, k)
    ending.set(to, (ending.get(to) ?? 0) + 1)
  }
  const axis = (k: number) => [0, 1, 2].map((a) => (end[3 * k + a] ?? 0) - (start[3 * k + a] ?? 0))
  /** The widest radius of the pieces starting at each point of each tree (as `tubeSet`'s). */
  const widest = new Map<string, number>()
  for (let k = 0; k < n; k++) {
    const at = key(start, k)
    if ((radius[k] ?? 0) > (widest.get(at) ?? 0)) widest.set(at, radius[k] ?? 0)
  }
  /** Whether piece k's tube is a cone: the widest piece at its end is of another radius. */
  const cone = (k: number) => (widest.get(key(end, k)) ?? radius[k]) !== radius[k]
  /** The next piece of each piece's run, or -1. */
  const next = new Int32Array(n).fill(-1)
  const follows = new Uint8Array(n)
  for (let k = 0; k < n; k++) {
    const to = key(end, k)
    const after = starting.get(to)
    const j = after?.length === 1 && ending.get(to) === 1 ? (after[0] ?? -1) : -1
    if (j < 0 || j === k || radius[j] !== radius[k] || cone(j)) continue
    const [u, v] = [axis(k), axis(j)]
    const dot = (u[0] ?? 0) * (v[0] ?? 0) + (u[1] ?? 0) * (v[1] ?? 0) + (u[2] ?? 0) * (v[2] ?? 0)
    const lengths = Math.hypot(...u) * Math.hypot(...v)
    if (!(lengths > 0) || dot < lengths * (1 - 1e-9)) continue
    next[k] = j
    follows[j] = 1
  }
  const first: number[] = []
  const pieces: number[] = []
  const at: number[] = []
  const seen = new Uint8Array(n)
  const run = (head: number) => {
    first.push(pieces.length)
    const from = pieces.length
    const along: number[] = []
    let total = 0
    for (let k = head; k >= 0 && !seen[k]; k = next[k] ?? -1) {
      seen[k] = 1
      along.push(total)
      total += Math.hypot(...axis(k))
      pieces.push(k)
    }
    for (const where of along) at.push(total > 0 ? where / total : 0)
    return from
  }
  for (let k = 0; k < n; k++) if (!follows[k]) run(k)
  // a ring of pieces (none in a tree): each run from where it is first met
  for (let k = 0; k < n; k++) if (!seen[k]) run(k)
  first.push(pieces.length)
  const runs = first.length - 1
  const out: Vessels = {
    start: new Float64Array(3 * runs),
    end: new Float64Array(3 * runs),
    radius: new Float64Array(runs),
    tree: new Uint32Array(runs),
    trees: vessels.trees,
  }
  for (let r = 0; r < runs; r++) {
    const head = pieces[first[r] ?? 0] ?? 0
    const tail = pieces[(first[r + 1] ?? 0) - 1] ?? 0
    out.start.set(start.subarray(3 * head, 3 * head + 3), 3 * r)
    out.end.set(end.subarray(3 * tail, 3 * tail + 3), 3 * r)
    out.radius[r] = radius[head] ?? NaN
    out.tree[r] = tree[head] ?? 0
  }
  return {
    vessels: out,
    first: Uint32Array.from(first),
    pieces: Uint32Array.from(pieces),
    at: Float32Array.from(at),
  }
}

/**
 * The piece of `vessels` that point `um` of run `run` of `chains` (`vesselChains(vessels)`) lies
 * on: the piece whose stretch along the run holds the point's place along it (beyond the run's
 * ends, a cap, its end piece); its tree's name and its radius. None for no such run.
 */
export function chainHit(
  chains: VesselChains,
  vessels: Vessels,
  run: number,
  um: Vec3,
): VesselHit | undefined {
  const runs = chains.vessels
  if (run < 0 || run >= runs.radius.length) return undefined
  const { first, pieces, at } = chains
  const a = ([0, 1, 2] as const).map((k) => runs.start[3 * run + k] ?? 0)
  const d = ([0, 1, 2] as const).map((k) => (runs.end[3 * run + k] ?? 0) - (a[k] ?? 0))
  const length2 = (d[0] ?? 0) ** 2 + (d[1] ?? 0) ** 2 + (d[2] ?? 0) ** 2
  // the point's place along the run, 0 at its start, 1 at its end
  const along =
    length2 > 0
      ? ([0, 1, 2] as const).reduce<number>((s, k) => s + (um[k] - (a[k] ?? 0)) * (d[k] ?? 0), 0) /
        length2
      : 0
  let j = first[run] ?? 0
  const end = first[run + 1] ?? j + 1
  while (j + 1 < end && (at[j + 1] ?? Infinity) <= along) j++
  const piece = pieces[j] ?? 0
  const tree = vessels.trees[vessels.tree[piece] ?? 0]
  const radius = vessels.radius[piece]
  if (tree === undefined || radius === undefined) return undefined
  return { segment: piece, tree, radius }
}

export class VesselTubes {
  readonly #state = new VesselState()
  readonly #pass: TubePass
  /** The grid's box (um) and its centre, which the tubes are drawn relative to. */
  #grid: Box3 = { min: [0, 0, 0], max: [0, 0, 0] }
  #centre: Vec3 = [0, 0, 0]
  /** The store's vessels and their runs. */
  #chains: { of: Vessels; chains: VesselChains } | undefined
  /** The pieces of the store's vessels whose tubes reach into the grid, and what they are of. */
  #pieces = 0
  #piecesOf: { vessels: Vessels; grid: Box3 } | undefined

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.#pass = new TubePass(device, format, ISO_SAMPLES)
  }

  /**
   * The pieces of `vessels` in the order of the tubes' bands (their runs'): `pieceColours` in this
   * order is what `set` takes.
   */
  order(vessels: Vessels): Uint32Array {
    if (this.#chains?.of !== vessels) {
      this.#chains = { of: vessels, chains: vesselChains(vessels) }
    }
    return this.#chains.chains.pieces
  }

  /**
   * The store's `vessels` within the grid's box `grid` (um), each piece in its colour of
   * `colours` (`pieceColours` in the bands' order, `order`; none: by its tree): new colours of
   * the same vessels only write the colours.
   */
  set(vessels: Vessels | undefined, grid: Box3, colours: Uint32Array | undefined): void {
    const same =
      grid.min.every((v, a) => v === this.#grid.min[a]) &&
      grid.max.every((v, a) => v === this.#grid.max[a])
    if (!same) {
      this.#grid = { min: [...grid.min], max: [...grid.max] }
      this.#centre = [0, 1, 2].map((a) => (grid.min[a as 0] + grid.max[a as 0]) / 2) as Vec3
      this.#state.setBox(this.#grid)
    }
    if (vessels && this.#chains?.of !== vessels) {
      this.#chains = { of: vessels, chains: vesselChains(vessels) }
    }
    const chains = vessels && this.#chains?.chains
    this.#state.setVessels(chains?.vessels)
    // counted again only for other vessels or another grid (not for new colours)
    if (this.#piecesOf?.vessels !== vessels || this.#piecesOf?.grid !== this.#grid) {
      this.#pieces = vessels ? tubesWithin(vessels, this.#grid) : 0
      this.#piecesOf = vessels ? { vessels, grid: this.#grid } : undefined
    }
    // the same runs (`first`, `at`): only the colours change, the tubes stay (`TubePass`)
    const bands: Bands | undefined =
      chains && colours?.length === chains.pieces.length
        ? { first: chains.first, at: chains.at, colour: colours }
        : undefined
    this.#state.bands = bands
    this.#pass.upload(this.#state, this.#centre)
  }

  /** No tubes: their buffers given back. */
  clear(): void {
    this.#state.setVessels(undefined)
    this.#state.bands = undefined
    this.#pieces = 0
    this.#piecesOf = undefined
    this.#pass.upload(this.#state, this.#centre)
  }

  /** The tubes drawn: the runs of pieces which reach into the grid. */
  get count(): number {
    return this.#state.tubes?.count ?? 0
  }

  /** The pieces of the tubes drawn: those whose tubes reach into the grid (`tubesWithin`). */
  get pieces(): number {
    return this.#pieces
  }

  /** Writes the uniforms of a frame of `view`: call it before its draws. */
  prepare(view: TubesView): void {
    const c = this.#centre
    const translate = Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, c[0], c[1], c[2], 1])
    const viewProj = multiply(view.viewProj, translate)
    const e = eye(view.orbit)
    const { target, distance } = view.orbit
    const kept = view.clip ?? this.#grid
    const box: Box3 = {
      min: [0, 1, 2].map(
        (a) => Math.max(kept.min[a as 0], this.#grid.min[a as 0]) - c[a as 0],
      ) as Vec3,
      max: [0, 1, 2].map(
        (a) => Math.min(kept.max[a as 0], this.#grid.max[a as 0]) - c[a as 0],
      ) as Vec3,
    }
    const frame: TubeFrame = {
      viewProj,
      eye: [e[0] - c[0], e[1] - c[1], e[2] - c[2]],
      toEye: [0, 1, 2].map((a) => (e[a as 0] - target[a as 0]) / distance) as Vec3,
      box,
      clip: undefined,
      // nothing of the views lies in the planes of the cuts to win over: the caps where they are
      lift: 0,
      invViewProj: invertMatrix(viewProj),
      viewport: view.viewport,
      capsRedrawn: false,
    }
    this.#pass.prepare(frame, this.#state)
  }

  /** Draws the tubes into `pass` (`ISO_SAMPLES` samples, an `ISO_DEPTH` depth), after `prepare`. */
  encode(pass: GPURenderPassEncoder): void {
    this.#pass.encode(pass)
  }

  /**
   * Draws the tubes for a pick of `texel` (device px of a canvas of `size`), after `prepare` (and
   * `PickPass.ready`): the one texel of `pass` (`PICK_FORMAT`, an `ISO_DEPTH` depth, one sample)
   * gets the depth of the tube it shows nearest and `PICKED.vessel` plus its run (`hit`).
   */
  encodePick(
    pass: GPURenderPassEncoder,
    texel: readonly [number, number],
    size: readonly [number, number],
  ): void {
    this.#pass.encodePicks(pass, [texel], size, 0)
  }

  /**
   * The store's piece of run `run` (the index a pick reads) at the point `um` on its tube: the
   * piece whose stretch of the run the point's place along the run falls in; its tree's name and
   * its radius.
   */
  hit(run: number, um: Vec3): VesselHit | undefined {
    const chains = this.#chains
    return chains ? chainHit(chains.chains, chains.of, run, um) : undefined
  }

  destroy(): void {
    this.#pass.destroy()
  }
}
