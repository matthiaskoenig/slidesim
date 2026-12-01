// The slice of a tetrahedral mesh by an axis-aligned plane, on the CPU: the triangles of the cut
// with the edge and the weight of each of their points, so that the P1 values of any time are
// interpolated on the plane exactly (`sliceValues`) without slicing again, and the tetrahedron of
// each triangle for the cell values.
//
// A vertex is below the plane when its coordinate is less than the position, else above (on it
// counts as above). A tetrahedron with vertices on both sides is cut: each edge from a vertex
// below to one above gives a point, at the vertex above when that one lies on the plane. Points
// are shared between the tetrahedra (one per edge, or per vertex on the plane), and a
// tetrahedron whose cut has fewer than three distinct points (an edge or a vertex in the plane)
// gives nothing. A face in the plane is cut once: by its tetrahedron below (three vertices on the
// plane, one below), while the one above has no vertex below. So a plane through vertices, edges
// or whole faces gives no zero-area and no duplicate triangle.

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
  for (let v = 0; v < V; v++) dist[v] = (vertices[3 * v + axis] ?? 0) - position
  for (let c = 0; c < N; c++) {
    const i0 = cells[4 * c] ?? 0
    const i1 = cells[4 * c + 1] ?? 0
    const i2 = cells[4 * c + 2] ?? 0
    const i3 = cells[4 * c + 3] ?? 0
    const d0 = dist[i0] ?? 0
    const d1 = dist[i1] ?? 0
    const d2 = dist[i2] ?? 0
    const d3 = dist[i3] ?? 0
    const mask = (d0 < 0 ? 1 : 0) | (d1 < 0 ? 2 : 0) | (d2 < 0 ? 4 : 0) | (d3 < 0 ? 8 : 0)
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
      const db = d[lb] ?? 0
      const onPlane = db === 0
      const p = ids.find(onPlane ? b : a, b, t.length)
      if (p === t.length) {
        const pd = points.reserve(1)
        const ed = edge.reserve(1)
        const td = t.reserve(1)
        if (onPlane) {
          ed[2 * p] = b
          ed[2 * p + 1] = b
          td[p] = 0
          pd[2 * p] = vertices[3 * b + u] ?? 0
          pd[2 * p + 1] = vertices[3 * b + w] ?? 0
        } else {
          const da = d[la] ?? 0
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
    const p0 = id[0] ?? 0
    const p1 = id[1] ?? 0
    const p2 = id[2] ?? 0
    const p3 = id[3] ?? 0
    const x0 = P[2 * p0] ?? 0
    const y0 = P[2 * p0 + 1] ?? 0
    const a0 =
      ((P[2 * p1] ?? 0) - x0) * ((P[2 * p2 + 1] ?? 0) - y0) -
      ((P[2 * p2] ?? 0) - x0) * ((P[2 * p1 + 1] ?? 0) - y0)
    if (a0 === 0) continue
    const flip = a0 < 0
    const count = distinct === 4 ? 2 : 1
    const tri = triangles.reserve(3 * count)
    const te = tet.reserve(count)
    let q = triangles.length
    tri[q] = p0
    tri[q + 1] = flip ? p2 : p1
    tri[q + 2] = flip ? p1 : p2
    q += 3
    if (count === 2) {
      tri[q] = p0
      tri[q + 1] = flip ? p3 : p2
      tri[q + 2] = flip ? p2 : p3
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
