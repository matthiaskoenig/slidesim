// The cut of a tag of the facets (the triangles of a wall) by an axis-aligned plane, on the CPU:
// the reference of the GPU's cut (slice.wgsl `facet_keys`, `facet_emit`), which the viewer draws.
//
// The vertices are classified as `sliceTets` classifies them (`planeRule`: on the plane within a
// millionth of the mesh's extent, else below or above; at the mesh's lowest coordinate, on the
// plane counts as below). A facet with vertices on both
// sides gives the segment where it crosses the plane, from its lone vertex's two edges (a point
// on the plane where an edge ends there). A facet lying in the plane (its three vertices on it)
// gives its edges which no other facet in the plane shares: a wall in the plane is outlined. A
// segment given twice (two facets crossing along an edge in the plane, or a crossing which is
// also the border of a wall in the plane) counts once.
import type { Mesh } from '../source/types'
import type { SlicePlane } from './plane'
import { planeAxes, planeRule } from './slice'

/** The candidate segments of a facet: its crossing, or the edges of a facet in the plane. */
interface Candidate {
  /** The points by key: `a,b` the point on edge a-b, `v,v` the vertex v on the plane. */
  p: [number, number]
  q: [number, number]
  /** A crossing (drawn) or an edge of a facet in the plane (drawn when only one has it). */
  crossing: boolean
}

/**
 * `[k, 4]` the segments of the cut of facet tag `name` of `mesh` by `plane`, in the plane's
 * axes (`planeAxes`), um: `(u1, w1, u2, w2)` each.
 */
export function cutFacets(mesh: Mesh, plane: SlicePlane, name: string): Float64Array {
  const tag = mesh.facets.find((t) => t.name === name)
  if (!tag) throw new Error(`the mesh has no facet tag ${name}`)
  const { vertices } = mesh
  const { axis, position } = plane
  let lo = Infinity
  let hi = -Infinity
  for (let k = axis; k < vertices.length; k += 3) {
    lo = Math.min(lo, vertices[k] ?? 0)
    hi = Math.max(hi, vertices[k] ?? 0)
  }
  const { tol, mirror } = planeRule(lo, hi, position)
  const dist = (v: number) => {
    const d = (vertices[3 * v + axis] ?? 0) - position
    return Math.abs(d) <= tol ? 0 : d
  }
  const below = (d: number) => (mirror ? d <= 0 : d < 0)
  /** The point of the edge from `a` (below) to `b` (above). */
  const point = (a: number, b: number): [number, number] => {
    if (dist(b) === 0) return [b, b]
    if (dist(a) === 0) return [a, a]
    return [a, b]
  }

  const candidates: Candidate[] = []
  const F = tag.vertices.length / 3
  for (let f = 0; f < F; f++) {
    const index = [0, 1, 2].map((k) => tag.vertices[3 * f + k] ?? 0)
    const d = index.map(dist)
    if (d.every((x) => x === 0)) {
      for (let k = 0; k < 3; k++) {
        const a = index[k] ?? 0
        const b = index[(k + 1) % 3] ?? 0
        candidates.push({ p: [a, a], q: [b, b], crossing: false })
      }
      continue
    }
    const side = d.map(below)
    const count = side.filter(Boolean).length
    if (count === 0 || count === 3) continue
    // the lone vertex: alone on its side
    const lone = side.findIndex((s) => s === (count === 1))
    const o1 = index[(lone + 1) % 3] ?? 0
    const o2 = index[(lone + 2) % 3] ?? 0
    const l = index[lone] ?? 0
    const [p, q] = count === 1 ? [point(l, o1), point(l, o2)] : [point(o1, l), point(o2, l)]
    if (p[0] === q[0] && p[1] === q[1]) continue
    candidates.push({ p, q, crossing: true })
  }

  // by the segment's points, whichever way round
  const key = (c: Candidate) => {
    const [x, y] = [c.p.join(','), c.q.join(',')].sort()
    return `${x ?? ''};${y ?? ''}`
  }
  const seen = new Map<string, { crossing: boolean; edges: number; first: Candidate }>()
  for (const c of candidates) {
    const k = key(c)
    const entry = seen.get(k) ?? { crossing: false, edges: 0, first: c }
    if (c.crossing) entry.crossing = true
    else entry.edges++
    seen.set(k, entry)
  }

  const [u, w] = planeAxes(axis)
  const at = ([a, b]: [number, number]): [number, number] => {
    const da = dist(a)
    const s = a === b ? 0 : da / (da - dist(b))
    const coord = (x: number) => {
      const va = vertices[3 * a + x] ?? 0
      return va + s * ((vertices[3 * b + x] ?? 0) - va)
    }
    return [coord(u), coord(w)]
  }
  const out: number[] = []
  for (const { crossing, edges, first } of seen.values()) {
    if (!crossing && edges !== 1) continue
    out.push(...at(first.p), ...at(first.q))
  }
  return Float64Array.from(out)
}
