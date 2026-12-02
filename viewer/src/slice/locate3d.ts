// The tetrahedron at a 3D point, for the probe and the pinned points of a 3D result: a uniform
// grid of buckets over the mesh's box, each holding the tetrahedra whose box meets it, so that a
// lookup tests some dozens of tetrahedra whatever the size of the mesh. Buckets of about 24
// tetrahedra's volume: a tetrahedron's box then meets about 4 of them (its index 4 to 5 entries
// per tetrahedron, 35 MB at 2 x 10^6). Built once per mesh, at the first lookup.
import type { Mesh } from '../source/types'

/** A point of a tetrahedral mesh: its tetrahedron and the barycentric weights of its corners. */
export interface TetHit {
  tet: number
  weights: [number, number, number, number]
}

/** Relative slack of the inside test: a point on a face belongs to both tetrahedra. */
const SLACK = 1e-9

/** The volume of a bucket in tetrahedra of the mean volume. */
const PER_BUCKET = 24

export class TetLocator {
  private readonly origin: [number, number, number]
  private readonly cell: number
  private readonly dims: [number, number, number]
  /** The tetrahedra of bucket b: `items[starts[b] .. starts[b + 1]]`. */
  private readonly starts: Uint32Array
  private readonly items: Uint32Array

  constructor(private readonly mesh: Pick<Mesh, 'vertices' | 'cells'>) {
    const { vertices, cells } = mesh
    const N = cells.length / 4
    const min = [Infinity, Infinity, Infinity]
    const max = [-Infinity, -Infinity, -Infinity]
    for (let k = 0; k + 2 < vertices.length; k += 3) {
      for (let a = 0; a < 3; a++) {
        const x = vertices[k + a] ?? 0
        if (x < (min[a] ?? 0)) min[a] = x
        if (x > (max[a] ?? 0)) max[a] = x
      }
    }
    if (!((min[0] ?? 0) <= (max[0] ?? 0))) {
      min.fill(0)
      max.fill(0)
    }
    const size = [0, 1, 2].map((a) => Math.max((max[a] ?? 0) - (min[a] ?? 0), 1e-9))
    const volume = (size[0] ?? 1) * (size[1] ?? 1) * (size[2] ?? 1)
    this.cell = Math.cbrt((PER_BUCKET * volume) / Math.max(N, 1))
    this.dims = [0, 1, 2].map((a) => Math.max(1, Math.ceil((size[a] ?? 1) / this.cell))) as [
      number,
      number,
      number,
    ]
    this.origin = [min[0] ?? 0, min[1] ?? 0, min[2] ?? 0]

    const [nx, ny, nz] = this.dims
    const buckets = nx * ny * nz
    const counts = new Uint32Array(buckets + 1)
    const span = new Int32Array(6)
    const visit = (c: number, fn: (b: number) => void) => {
      this.span(c, span)
      for (let k = span[2] ?? 0; k <= (span[5] ?? 0); k++) {
        for (let j = span[1] ?? 0; j <= (span[4] ?? 0); j++) {
          for (let i = span[0] ?? 0; i <= (span[3] ?? 0); i++) fn(i + nx * (j + ny * k))
        }
      }
    }
    for (let c = 0; c < N; c++) visit(c, (b) => (counts[b + 1] = (counts[b + 1] ?? 0) + 1))
    for (let b = 0; b < buckets; b++) counts[b + 1] = (counts[b + 1] ?? 0) + (counts[b] ?? 0)
    this.starts = counts
    this.items = new Uint32Array(counts[buckets] ?? 0)
    const fill = counts.slice(0, buckets)
    for (let c = 0; c < N; c++) {
      visit(c, (b) => {
        this.items[fill[b] ?? 0] = c
        fill[b] = (fill[b] ?? 0) + 1
      })
    }
  }

  /**
   * The tetrahedron at `p` (um), or undefined off the mesh. A point on a face, an edge or a
   * vertex lies in several: the first which `prefer` is true of, else the first.
   */
  find(
    p: readonly [number, number, number],
    prefer?: (tet: number) => boolean,
  ): TetHit | undefined {
    const [nx, ny, nz] = this.dims
    const index = (a: number, n: number) => {
      const i = Math.floor(((p[a] ?? 0) - (this.origin[a] ?? 0)) / this.cell)
      // a point on the box's far side belongs to the last bucket
      return i === n ? n - 1 : i
    }
    const i = index(0, nx)
    const j = index(1, ny)
    const k = index(2, nz)
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return undefined
    const b = i + nx * (j + ny * k)
    let first: TetHit | undefined
    for (let s = this.starts[b] ?? 0; s < (this.starts[b + 1] ?? 0); s++) {
      const hit = this.test(this.items[s] ?? 0, p)
      if (!hit) continue
      if (!prefer || prefer(hit.tet)) return hit
      first ??= hit
    }
    return first
  }

  private test(c: number, p: readonly [number, number, number]): TetHit | undefined {
    const { vertices, cells } = this.mesh
    const corner = (k: number) => cells[4 * c + k] ?? 0
    const a = corner(0)
    // relative to corner a: precise at slide-frame magnitudes
    const rel = (v: number, x: number) => (vertices[3 * v + x] ?? 0) - (vertices[3 * a + x] ?? 0)
    const [b, cc, d] = [corner(1), corner(2), corner(3)]
    const e1 = [rel(b, 0), rel(b, 1), rel(b, 2)] as const
    const e2 = [rel(cc, 0), rel(cc, 1), rel(cc, 2)] as const
    const e3 = [rel(d, 0), rel(d, 1), rel(d, 2)] as const
    const q = [0, 1, 2].map((x) => (p[x] ?? 0) - (vertices[3 * a + x] ?? 0)) as [
      number,
      number,
      number,
    ]
    const det = triple(e1, e2, e3)
    if (det === 0) return undefined
    // Cramer's rule: q = wb e1 + wc e2 + wd e3
    const wb = triple(q, e2, e3) / det
    const wc = triple(e1, q, e3) / det
    const wd = triple(e1, e2, q) / det
    const wa = 1 - wb - wc - wd
    if (wa < -SLACK || wb < -SLACK || wc < -SLACK || wd < -SLACK) return undefined
    return { tet: c, weights: [wa, wb, wc, wd] }
  }

  /** The buckets of tetrahedron c's box, inclusive, into `out`: [i0, j0, k0, i1, j1, k1]. */
  private span(c: number, out: Int32Array): void {
    const { vertices, cells } = this.mesh
    // a little beyond the box, so that a point on a face finds the tetrahedron from either side
    const pad = this.cell * 1e-6
    for (let a = 0; a < 3; a++) {
      let lo = Infinity
      let hi = -Infinity
      for (let k = 0; k < 4; k++) {
        const x = vertices[3 * (cells[4 * c + k] ?? 0) + a] ?? 0
        if (x < lo) lo = x
        if (x > hi) hi = x
      }
      const n = this.dims[a] ?? 1
      const clamp = (v: number) => Math.min(Math.max(v, 0), n - 1)
      const o = this.origin[a] ?? 0
      out[a] = clamp(Math.floor((lo - pad - o) / this.cell))
      out[a + 3] = clamp(Math.floor((hi + pad - o) / this.cell))
    }
  }
}

/** The determinant of the rows `a`, `b`, `c`: `a . (b x c)`. */
function triple(a: readonly number[], b: readonly number[], c: readonly number[]): number {
  const [a0 = 0, a1 = 0, a2 = 0] = a
  const [b0 = 0, b1 = 0, b2 = 0] = b
  const [c0 = 0, c1 = 0, c2 = 0] = c
  return a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0)
}

const locators = new WeakMap<Pick<Mesh, 'vertices' | 'cells'>, TetLocator>()

/** The locator of `mesh`, built at the first call. */
export function tetLocator(mesh: Pick<Mesh, 'vertices' | 'cells'>): TetLocator {
  let locator = locators.get(mesh)
  if (!locator) {
    locator = new TetLocator(mesh)
    locators.set(mesh, locator)
  }
  return locator
}

/** The tetrahedron of `mesh` at `point` (um) and its barycentric weights; undefined off it. */
export function locateTet(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  point: [number, number, number],
): TetHit | undefined {
  return tetLocator(mesh).find(point)
}
