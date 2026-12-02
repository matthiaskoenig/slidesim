// The slice of a tetrahedral mesh by an axis-aligned plane, on the CPU: the triangles of the cut
// with the edge and the weight of each of their points, so that the P1 values of any time are
// interpolated on the plane exactly (`sliceValues`) without slicing again, and the tetrahedron of
// each triangle for the cell values.
//
// A vertex lies on the plane when it is within `tol` of it (`planeRule`: a millionth of the
// mesh's extent on the axis, far above the rounding of f32 on the GPU and of a mesher's
// coordinates, far below a cell), else below or above. On it counts as above. A tetrahedron with
// vertices on both sides is cut: each edge from a vertex below to one above gives a point, at the
// vertex above when that one lies on the plane. Points are shared between the tetrahedra (one per
// edge, or per vertex on the plane), and a tetrahedron whose cut has fewer than three distinct
// points (an edge or a vertex in the plane) or no area gives nothing; a quad is split along the
// diagonal which leaves the larger smallest triangle. A face in the plane is cut once: by its
// tetrahedron below (three vertices on the plane, one below), while the one above has no vertex
// below. So a plane through vertices, edges or whole faces gives no zero-area and no duplicate
// triangle.
//
// At the mesh's lowest coordinate (within `tol`) a vertex on the plane counts as below instead,
// and the point of an edge lies at its vertex below when that one is on the plane: the mirror of
// the rule. So the slice at the lowest bound shows the boundary face there, as the slice at the
// highest bound does (where every vertex on the plane has its tetrahedron below).

/** The cut of a tetrahedral mesh by the plane `x[axis] = position`. */
export interface Slice {
  /** `[p, 2]` the points in the plane, um: of axis z (x, y), of y (x, z), of x (y, z). */
  points: Float64Array
  /** `[q, 3]` point indices, counterclockwise in the plane. */
  triangles: Uint32Array
  /** `[p, 2]` the edge `a`-`b` of each point (`a == b` for a vertex on the plane). */
  edge: Uint32Array
  /** `[p]` the point at `(1 - t) a + t b`. */
  t: Float64Array
  /** `[q]` the tetrahedron of each triangle. */
  tet: Uint32Array
}

/** How the vertices are classified on a plane (see above). */
export interface PlaneRule {
  /** Within this of the plane, um, a vertex lies on it. */
  tol: number
  /** On the plane counts as below (at the mesh's lowest coordinate). */
  mirror: boolean
}

/** A vertex within this share of the mesh's extent on the axis lies on the plane. */
export const PLANE_TOL = 1e-6

/** The rule of the plane at `position` on an axis where the mesh spans `lo` to `hi`, um. */
export function planeRule(lo: number, hi: number, position: number): PlaneRule {
  const tol = PLANE_TOL * Math.max(hi - lo, 0)
  return { tol, mirror: position - lo <= tol }
}

/** The two axes of the plane of `axis`, in increasing order. */
export function planeAxes(axis: 0 | 1 | 2): [number, number] {
  return axis === 0 ? [1, 2] : axis === 1 ? [0, 2] : [0, 1]
}

/**
 * The local edges (below, above) of each pattern of a tetrahedron's vertices below the plane
 * (bit k: vertex k below), in the order around the cut: three for a triangle, four for a quad.
 */
const PATTERNS: (readonly (readonly [number, number])[])[] = Array.from(
  { length: 16 },
  (_, mask) => {
    const below = [0, 1, 2, 3].filter((k) => mask & (1 << k))
    const above = [0, 1, 2, 3].filter((k) => !(mask & (1 << k)))
    if (below.length === 0 || above.length === 0) return []
    if (below.length === 1 || above.length === 1) {
      return below.flatMap((a) => above.map((b) => [a, b] as const))
    }
    const [a1 = 0, a2 = 0] = below
    const [b1 = 0, b2 = 0] = above
    // around the quad: each consecutive pair shares a vertex
    return [
      [a1, b1],
      [a1, b2],
      [a2, b2],
      [a2, b1],
    ]
  },
)

/** A growable typed array. */
class Grow<T extends Float64Array | Uint32Array> {
  length = 0
  data: T

  constructor(data: T) {
    this.data = data
  }

  reserve(more: number): T {
    if (this.length + more > this.data.length) {
      const next = new (this.data.constructor as new (n: number) => T)(
        Math.max(2 * this.data.length, this.length + more),
      )
      next.set(this.data)
      this.data = next
    }
    return this.data
  }

  done(): T {
    return this.data.slice(0, this.length) as T
  }
}

/**
 * The points of a slice by their edge `(a, b)`: open addressing on typed arrays (a `Map` of
 * numeric keys beyond the small integers hashes each as a heap number, several times slower).
 */
class PointTable {
  private keys = new Uint32Array(2 * 4096)
  private values = new Int32Array(4096).fill(-1)
  private size = 0

  /** The point of `(a, b)`; `next` (and so its point) when it has none yet. */
  find(a: number, b: number, next: number): number {
    if (2 * (this.size + 1) > this.values.length) this.grow()
    const mask = this.values.length - 1
    let h = (Math.imul(a, 0x9e3779b1) ^ Math.imul(b, 0x85ebca6b)) & mask
    for (;;) {
      const p = this.values[h] ?? -1
      if (p < 0) {
        this.keys[2 * h] = a
        this.keys[2 * h + 1] = b
        this.values[h] = next
        this.size++
        return next
      }
      if (this.keys[2 * h] === a && this.keys[2 * h + 1] === b) return p
      h = (h + 1) & mask
    }
  }

  private grow(): void {
    const { keys, values } = this
    this.keys = new Uint32Array(2 * keys.length)
    this.values = new Int32Array(2 * values.length).fill(-1)
    this.size = 0
    for (let h = 0; h < values.length; h++) {
      const p = values[h] ?? -1
      if (p >= 0) this.find(keys[2 * h] ?? 0, keys[2 * h + 1] ?? 0, p)
    }
  }
}

/**
 * The cut of the tetrahedra `cells` (`[N, 4]`) on `vertices` (`[V, 3]` um) by the plane
 * `x[axis] = position` um.
 */
export function sliceTets(
  vertices: Float64Array,
  cells: Uint32Array,
  axis: 0 | 1 | 2,
  position: number,
): Slice {
  const V = vertices.length / 3
  const N = cells.length / 4
  const [u, w] = planeAxes(axis)
  const guess = 1024
  const points = new Grow(new Float64Array(2 * guess))
  const edge = new Grow(new Uint32Array(2 * guess))
  const t = new Grow(new Float64Array(guess))
  const triangles = new Grow(new Uint32Array(3 * guess))
  const tet = new Grow(new Uint32Array(guess))
  // the point of each edge (below, above) or vertex on the plane (vertex, vertex)
  const ids = new PointTable()
  const id = [0, 0, 0, 0]
  const index = [0, 0, 0, 0]
  const d = [0, 0, 0, 0]
  // the signed distance of each vertex to the plane, contiguous: most tetrahedra are not cut,
  // and are passed over after reading four of these
  const dist = new Float64Array(V)
  let lo = Infinity
  let hi = -Infinity
  for (let v = 0; v < V; v++) {
    const x = vertices[3 * v + axis] ?? 0
    if (x < lo) lo = x
    if (x > hi) hi = x
  }
  const { tol, mirror } = planeRule(lo, hi, position)
  for (let v = 0; v < V; v++) {
    const d = (vertices[3 * v + axis] ?? 0) - position
    dist[v] = Math.abs(d) <= tol ? 0 : d
  }
  // at the lowest bound: on the plane counts as below (the mirror rule)
  const below = mirror ? (x: number) => x <= 0 : (x: number) => x < 0
  const xy = [0, 0, 0, 0, 0, 0, 0, 0]
  for (let c = 0; c < N; c++) {
    const i0 = cells[4 * c] ?? 0
    const i1 = cells[4 * c + 1] ?? 0
    const i2 = cells[4 * c + 2] ?? 0
    const i3 = cells[4 * c + 3] ?? 0
    const d0 = dist[i0] ?? 0
    const d1 = dist[i1] ?? 0
    const d2 = dist[i2] ?? 0
    const d3 = dist[i3] ?? 0
    const mask =
      (below(d0) ? 1 : 0) | (below(d1) ? 2 : 0) | (below(d2) ? 4 : 0) | (below(d3) ? 8 : 0)
    if (mask === 0 || mask === 15) continue
    index[0] = i0
    index[1] = i1
    index[2] = i2
    index[3] = i3
    d[0] = d0
    d[1] = d1
    d[2] = d2
    d[3] = d3
    const pattern = PATTERNS[mask] ?? []
    let distinct = 0
    for (const [la, lb] of pattern) {
      const a = index[la] ?? 0
      const b = index[lb] ?? 0
      const da = d[la] ?? 0
      const db = d[lb] ?? 0
      // the vertex on the plane, if one is: above by the rule, below by the mirror rule
      const on = db === 0 ? b : da === 0 ? a : -1
      const p = on >= 0 ? ids.find(on, on, t.length) : ids.find(a, b, t.length)
      if (p === t.length) {
        // two entries per point of `points` and `edge`, one of `t`
        const pd = points.reserve(2)
        const ed = edge.reserve(2)
        const td = t.reserve(1)
        if (on >= 0) {
          ed[2 * p] = on
          ed[2 * p + 1] = on
          td[p] = 0
          pd[2 * p] = vertices[3 * on + u] ?? 0
          pd[2 * p + 1] = vertices[3 * on + w] ?? 0
        } else {
          const s = da / (da - db)
          ed[2 * p] = a
          ed[2 * p + 1] = b
          td[p] = s
          const au = vertices[3 * a + u] ?? 0
          const aw = vertices[3 * a + w] ?? 0
          pd[2 * p] = au + s * ((vertices[3 * b + u] ?? 0) - au)
          pd[2 * p + 1] = aw + s * ((vertices[3 * b + w] ?? 0) - aw)
        }
        points.length += 2
        edge.length += 2
        t.length += 1
      }
      // a point repeated within the tetrahedron (its vertex on the plane) counts once
      let seen = false
      for (let k = 0; k < distinct; k++) if (id[k] === p) seen = true
      if (!seen) id[distinct++] = p
    }
    if (distinct < 3) continue
    const P = points.data
    for (let k = 0; k < distinct; k++) {
      const p = id[k] ?? 0
      xy[2 * k] = P[2 * p] ?? 0
      xy[2 * k + 1] = P[2 * p + 1] ?? 0
    }
    // the polygon's area (twice, signed) decides: none, or which way round
    let area = 0
    for (let k = 0; k < distinct; k++) {
      const j = (k + 1) % distinct
      area += (xy[2 * k] ?? 0) * (xy[2 * j + 1] ?? 0) - (xy[2 * j] ?? 0) * (xy[2 * k + 1] ?? 0)
    }
    if (area === 0) continue
    const flip = area < 0
    // a quad from its point `s`: (s, s+1, s+2) and (s, s+2, s+3), along the diagonal whose
    // triangles' smaller one is the larger
    const s0 = distinct === 4 && quadStart(xy) === 1 ? 1 : 0
    const corner = (k: number) => id[(s0 + k) % distinct] ?? 0
    const count = distinct === 4 ? 2 : 1
    const tri = triangles.reserve(3 * count)
    const te = tet.reserve(count)
    let q = triangles.length
    for (let n = 0; n < count; n++) {
      tri[q] = corner(0)
      tri[q + 1] = corner(flip ? n + 2 : n + 1)
      tri[q + 2] = corner(flip ? n + 1 : n + 2)
      q += 3
    }
    triangles.length += 3 * count
    te[tet.length] = c
    if (count === 2) te[tet.length + 1] = c
    tet.length += count
  }
  return {
    points: points.done(),
    triangles: triangles.done(),
    edge: edge.done(),
    t: t.done(),
    tet: tet.done(),
  }
}

/**
 * The point a convex quad of `xy` (`[4, 2]`, in order) is split from: 0 along the diagonal 0-2, 1
 * along 1-3, whichever leaves the larger smallest triangle (0 when alike).
 */
export function quadStart(xy: readonly number[]): 0 | 1 {
  const cross = (a: number, b: number, c: number) => {
    const ax = xy[2 * a] ?? 0
    const ay = xy[2 * a + 1] ?? 0
    return Math.abs(
      ((xy[2 * b] ?? 0) - ax) * ((xy[2 * c + 1] ?? 0) - ay) -
        ((xy[2 * c] ?? 0) - ax) * ((xy[2 * b + 1] ?? 0) - ay),
    )
  }
  const along02 = Math.min(cross(0, 1, 2), cross(0, 2, 3))
  const along13 = Math.min(cross(1, 2, 3), cross(1, 3, 0))
  return along13 > along02 ? 1 : 0
}

/** The P1 values `nodal` (`[V]`) at the points of `slice`. */
export function sliceValues(slice: Slice, nodal: Float64Array): Float64Array {
  const { edge, t } = slice
  const out = new Float64Array(t.length)
  for (let p = 0; p < t.length; p++) {
    const s = t[p] ?? 0
    const a = nodal[edge[2 * p] ?? 0] ?? NaN
    out[p] = s === 0 ? a : a + s * ((nodal[edge[2 * p + 1] ?? 0] ?? NaN) - a)
  }
  return out
}

/**
 * Whether the slice by `x[axis] = position` draws tetrahedron `c`: as `sliceTets` decides, by
 * `rule` (`planeRule` of the mesh's extent on `axis`), its cut has three distinct points or more
 * and an area. A point of the plane on a face between two tetrahedra lies in the cut of the one
 * this is true of (a tetrahedron which only touches the plane, in a vertex or an edge, has none).
 */
export function cutsTet(
  vertices: Float64Array,
  cells: Uint32Array,
  c: number,
  axis: 0 | 1 | 2,
  position: number,
  rule: PlaneRule,
): boolean {
  const [u, w] = planeAxes(axis)
  const index = [0, 1, 2, 3].map((k) => cells[4 * c + k] ?? 0)
  const d = index.map((v) => {
    const raw = (vertices[3 * v + axis] ?? 0) - position
    return Math.abs(raw) <= rule.tol ? 0 : raw
  })
  let mask = 0
  d.forEach((x, k) => {
    if (rule.mirror ? x <= 0 : x < 0) mask |= 1 << k
  })
  // the distinct points around the cut, by their keys, and where they are
  const keys: string[] = []
  const xy: number[] = []
  for (const [la, lb] of PATTERNS[mask] ?? []) {
    const a = index[la] ?? 0
    const b = index[lb] ?? 0
    const da = d[la] ?? 0
    const db = d[lb] ?? 0
    const on = db === 0 ? b : da === 0 ? a : -1
    const key = on >= 0 ? String(on) : `${String(a)},${String(b)}`
    if (keys.includes(key)) continue
    keys.push(key)
    const s = on >= 0 ? 0 : da / (da - db)
    const from = on >= 0 ? on : a
    const to = on >= 0 ? on : b
    for (const x of [u, w]) {
      const va = vertices[3 * from + x] ?? 0
      xy.push(va + s * ((vertices[3 * to + x] ?? 0) - va))
    }
  }
  if (keys.length < 3) return false
  let area = 0
  for (let k = 0; k < keys.length; k++) {
    const j = (k + 1) % keys.length
    area += (xy[2 * k] ?? 0) * (xy[2 * j + 1] ?? 0) - (xy[2 * j] ?? 0) * (xy[2 * k + 1] ?? 0)
  }
  return area !== 0
}
