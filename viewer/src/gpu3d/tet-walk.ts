// Walks through the tetrahedra of a mesh, for the flow arrows (arrows.ts) on their worker: the
// tetrahedron across each face (`neighbours`), the tetrahedron at a point found by walking from a
// tetrahedron near it (the feet of a grid lie a spacing apart: a walk of a few steps) and else by
// the mesh's locator (slice/locate3d.ts), and the distance from a point along a direction to the
// border of the mesh (`toBorder`: the ray walks from tetrahedron to tetrahedron across the faces
// it leaves by, until a face without a neighbour: the boundary, a hole's or a lumen's wall).
import type { Mesh } from '../source/types'
import { TetLocator } from '../slice/locate3d'

/** Relative slack of the inside test, as the locator's. */
const SLACK = 1e-9
/** The most steps of a walk to a point before the locator takes over. */
const WALK_STEPS = 64

type Vec3 = readonly [number, number, number]

/**
 * The tetrahedron across each face of `cells` (`[N, 4]`): `[N, 4]`, that across the face
 * opposite corner k, -1 on the border. The faces are matched by their three vertices, bucketed by
 * the smallest.
 */
export function neighbours(cells: Uint32Array, vertices: number): Int32Array {
  const N = cells.length / 4
  const across = new Int32Array(4 * N).fill(-1)
  const lo = new Uint32Array(4 * N)
  const key = new Float64Array(4 * N)
  const starts = new Uint32Array(vertices + 1)
  for (let f = 0; f < 4 * N; f++) {
    const c = f >> 2
    const k = f & 3
    // the three corners but k, sorted
    const x = cells[4 * c + (k === 0 ? 1 : 0)] ?? 0
    const y = cells[4 * c + (k <= 1 ? 2 : 1)] ?? 0
    const z = cells[4 * c + (k <= 2 ? 3 : 2)] ?? 0
    const a = Math.min(x, y, z)
    const m = Math.max(x, y, z)
    const b = x + y + z - a - m
    lo[f] = a
    key[f] = b * vertices + m
    starts[a + 1] = (starts[a + 1] ?? 0) + 1
  }
  for (let v = 0; v < vertices; v++) starts[v + 1] = (starts[v + 1] ?? 0) + (starts[v] ?? 0)
  const order = new Uint32Array(4 * N)
  const fill = starts.slice(0, vertices)
  for (let f = 0; f < 4 * N; f++) {
    const a = lo[f] ?? 0
    order[fill[a] ?? 0] = f
    fill[a] = (fill[a] ?? 0) + 1
  }
  for (let v = 0; v < vertices; v++) {
    const end = starts[v + 1] ?? 0
    for (let i = starts[v] ?? 0; i < end; i++) {
      const f = order[i] ?? 0
      if ((across[f] ?? -1) >= 0) continue
      for (let j = i + 1; j < end; j++) {
        const g = order[j] ?? 0
        if (key[g] !== key[f] || (across[g] ?? -1) >= 0) continue
        across[f] = g >> 2
        across[g] = f >> 2
        break
      }
    }
  }
  return across
}

/** The walks of a mesh: its neighbours and locator, built once. */
export class TetWalker {
  readonly across: Int32Array
  private locator: TetLocator | undefined
  /** The barycentric weights of the last tetrahedron tested, and their rates along a direction. */
  private readonly w = new Float64Array(4)
  private readonly dw = new Float64Array(4)

  constructor(private readonly mesh: Pick<Mesh, 'vertices' | 'cells'>) {
    this.across = neighbours(mesh.cells, mesh.vertices.length / 3)
  }

  /**
   * The tetrahedron at `p` (um), walking from `from` where given (across the face of the most
   * negative weight), else, or where the walk leaves the mesh, by the locator; undefined off the
   * mesh.
   */
  locate(p: Vec3, from?: number): number | undefined {
    if (from !== undefined && from >= 0) {
      let t = from
      for (let step = 0; step < WALK_STEPS; step++) {
        this.weights(t, p)
        let worst = 0
        let k = -1
        for (let i = 0; i < 4; i++) {
          const v = this.w[i] ?? 0
          if (v < -SLACK && v < worst) {
            worst = v
            k = i
          }
        }
        if (k < 0) return t
        const next = this.across[4 * t + k] ?? -1
        if (next < 0) break
        t = next
      }
    }
    this.locator ??= new TetLocator(this.mesh)
    return this.locator.find(p)?.tet
  }

  /**
   * The distance (um) from `p`, in tetrahedron `start`, along the unit direction `d` to the
   * border of the mesh, walking across the faces the ray leaves by; Infinity once it passes
   * `cap`.
   */
  toBorder(start: number, p: Vec3, d: Vec3, cap: number): number {
    let t = start
    let travelled = 0
    // a walk crosses each tetrahedron once; the bound only guards against a broken mesh
    for (let step = 0; step <= this.across.length; step++) {
      this.weights(t, p, d)
      let exit = Infinity
      let face = -1
      for (let k = 0; k < 4; k++) {
        const rate = this.dw[k] ?? 0
        // the ray leaves through the faces whose weight falls along it
        if (!(rate < 0)) continue
        const s = -(this.w[k] ?? 0) / rate
        if (s < exit) {
          exit = s
          face = k
        }
      }
      if (face < 0) return travelled
      travelled = Math.max(exit, travelled)
      if (travelled >= cap) return Infinity
      const next = this.across[4 * t + face] ?? -1
      if (next < 0) return travelled
      t = next
    }
    return travelled
  }

  /** The barycentric weights of `p` in tetrahedron `c` into `w`, and their rates along `d`. */
  private weights(c: number, p: Vec3, d?: Vec3): void {
    const { vertices, cells } = this.mesh
    const a = cells[4 * c] ?? 0
    const at = (v: number, x: number) => (vertices[3 * v + x] ?? 0) - (vertices[3 * a + x] ?? 0)
    const [b, cc, e] = [cells[4 * c + 1] ?? 0, cells[4 * c + 2] ?? 0, cells[4 * c + 3] ?? 0]
    const e1: Vec3 = [at(b, 0), at(b, 1), at(b, 2)]
    const e2: Vec3 = [at(cc, 0), at(cc, 1), at(cc, 2)]
    const e3: Vec3 = [at(e, 0), at(e, 1), at(e, 2)]
    const q: Vec3 = [
      p[0] - (vertices[3 * a] ?? 0),
      p[1] - (vertices[3 * a + 1] ?? 0),
      p[2] - (vertices[3 * a + 2] ?? 0),
    ]
    const det = triple(e1, e2, e3)
    const wb = triple(q, e2, e3) / det
    const wc = triple(e1, q, e3) / det
    const wd = triple(e1, e2, q) / det
    this.w[0] = 1 - wb - wc - wd
    this.w[1] = wb
    this.w[2] = wc
    this.w[3] = wd
    if (!d) return
    const rb = triple(d, e2, e3) / det
    const rc = triple(e1, d, e3) / det
    const rd = triple(e1, e2, d) / det
    this.dw[0] = -(rb + rc + rd)
    this.dw[1] = rb
    this.dw[2] = rc
    this.dw[3] = rd
  }
}

/** The determinant of the rows `a`, `b`, `c`: `a . (b x c)`. */
function triple(a: Vec3, b: Vec3, c: Vec3): number {
  return (
    a[0] * (b[1] * c[2] - b[2] * c[1]) -
    a[1] * (b[0] * c[2] - b[2] * c[0]) +
    a[2] * (b[0] * c[1] - b[1] * c[0])
  )
}
