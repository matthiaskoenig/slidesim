// The triangle under a point of the mesh, for the probe: a uniform grid of buckets over the
// mesh's box, each holding the triangles whose box meets it, so that a lookup tests a few
// triangles whatever the size of the mesh. (The tetrahedron at a point of a 3D mesh:
// slice/locate3d.ts.)
import type { Mesh } from '../source/types'

/**
 * A point of the mesh: its cell (a triangle, or a tetrahedron in 3D), and its barycentric
 * weights of the cell's corners.
 */
export interface Hit {
  cell: number
  /** The corners' vertex indices. */
  corners: readonly number[]
  weights: readonly number[]
}

/** Relative slack of the inside test: a point on an edge belongs to both triangles. */
const SLACK = 1e-9

export class Locator {
  private readonly x0: number
  private readonly y0: number
  private readonly cell: number
  private readonly cols: number
  private readonly rows: number
  /** The triangles of bucket b: `items[starts[b] .. starts[b + 1]]`. */
  private readonly starts: Uint32Array
  private readonly items: Uint32Array

  constructor(private readonly mesh: Pick<Mesh, 'vertices' | 'cells'>) {
    const { vertices, cells: triangles } = mesh
    const N = triangles.length / 3
    let minX = Infinity
    let minY = Infinity
    let maxX = -Infinity
    let maxY = -Infinity
    for (let k = 0; k + 1 < vertices.length; k += 2) {
      const x = vertices[k] ?? 0
      const y = vertices[k + 1] ?? 0
      minX = Math.min(minX, x)
      maxX = Math.max(maxX, x)
      minY = Math.min(minY, y)
      maxY = Math.max(maxY, y)
    }
    if (!(minX <= maxX)) minX = maxX = minY = maxY = 0
    const w = Math.max(maxX - minX, 1e-9)
    const h = Math.max(maxY - minY, 1e-9)
    // about one triangle per bucket
    this.cell = Math.sqrt((w * h) / Math.max(N, 1))
    this.cols = Math.max(1, Math.ceil(w / this.cell))
    this.rows = Math.max(1, Math.ceil(h / this.cell))
    this.x0 = minX
    this.y0 = minY

    const buckets = this.cols * this.rows
    const counts = new Uint32Array(buckets + 1)
    const visit = (k: number, fn: (b: number) => void) => {
      const [c0, r0, c1, r1] = this.span(k)
      for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) fn(r * this.cols + c)
    }
    for (let k = 0; k < N; k++) visit(k, (b) => (counts[b + 1] = (counts[b + 1] ?? 0) + 1))
    for (let b = 0; b < buckets; b++) counts[b + 1] = (counts[b + 1] ?? 0) + (counts[b] ?? 0)
    this.starts = counts
    this.items = new Uint32Array(counts[buckets] ?? 0)
    const fill = counts.slice(0, buckets)
    for (let k = 0; k < N; k++) {
      visit(k, (b) => {
        this.items[fill[b] ?? 0] = k
        fill[b] = (fill[b] ?? 0) + 1
      })
    }
  }

  /** The triangle under (x, y) um, or undefined off the mesh. */
  find(x: number, y: number): Hit | undefined {
    const c = Math.floor((x - this.x0) / this.cell)
    const r = Math.floor((y - this.y0) / this.cell)
    // a point on the box's far border belongs to the last bucket
    const col = c === this.cols ? c - 1 : c
    const row = r === this.rows ? r - 1 : r
    if (col < 0 || row < 0 || col >= this.cols || row >= this.rows) return undefined
    const b = row * this.cols + col
    for (let i = this.starts[b] ?? 0; i < (this.starts[b + 1] ?? 0); i++) {
      const hit = this.test(this.items[i] ?? 0, x, y)
      if (hit) return hit
    }
    return undefined
  }

  private test(k: number, x: number, y: number): Hit | undefined {
    const { vertices, cells: triangles } = this.mesh
    const a = triangles[3 * k] ?? 0
    const b = triangles[3 * k + 1] ?? 0
    const c = triangles[3 * k + 2] ?? 0
    const ax = vertices[2 * a] ?? 0
    const ay = vertices[2 * a + 1] ?? 0
    // relative to corner a: precise at slide-frame magnitudes
    const bx = (vertices[2 * b] ?? 0) - ax
    const by = (vertices[2 * b + 1] ?? 0) - ay
    const cx = (vertices[2 * c] ?? 0) - ax
    const cy = (vertices[2 * c + 1] ?? 0) - ay
    const px = x - ax
    const py = y - ay
    const det = bx * cy - by * cx
    if (det === 0) return undefined
    const wb = (px * cy - py * cx) / det
    const wc = (bx * py - by * px) / det
    const wa = 1 - wb - wc
    if (wa < -SLACK || wb < -SLACK || wc < -SLACK) return undefined
    return { cell: k, corners: [a, b, c], weights: [wa, wb, wc] }
  }

  /** The buckets of triangle k's box: [c0, r0, c1, r1], inclusive. */
  private span(k: number): [number, number, number, number] {
    const { vertices, cells: triangles } = this.mesh
    let minX = Infinity
    let minY = Infinity
    let maxX = -Infinity
    let maxY = -Infinity
    for (let i = 0; i < 3; i++) {
      const v = triangles[3 * k + i] ?? 0
      const x = vertices[2 * v] ?? 0
      const y = vertices[2 * v + 1] ?? 0
      minX = Math.min(minX, x)
      maxX = Math.max(maxX, x)
      minY = Math.min(minY, y)
      maxY = Math.max(maxY, y)
    }
    const clamp = (n: number, size: number) => Math.min(Math.max(n, 0), size - 1)
    // a little beyond the box, so that a point on an edge finds the triangle from either side
    const pad = this.cell * 1e-6
    return [
      clamp(Math.floor((minX - pad - this.x0) / this.cell), this.cols),
      clamp(Math.floor((minY - pad - this.y0) / this.cell), this.rows),
      clamp(Math.floor((maxX + pad - this.x0) / this.cell), this.cols),
      clamp(Math.floor((maxY + pad - this.y0) / this.cell), this.rows),
    ]
  }
}

/** The P1 value of nodal `values` at `hit`. */
export function interpolate(hit: Hit, values: Float64Array): number {
  let sum = 0
  hit.corners.forEach((v, k) => (sum += (hit.weights[k] ?? NaN) * (values[v] ?? NaN)))
  return sum
}
