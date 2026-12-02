// The iso-surface of a nodal field (P1 on tetrahedra) by marching tetrahedra on the CPU: the
// exact reference of the GPU's (iso-pass.ts, shaders/iso.wgsl), which follows it step by step.
//
// A vertex is below the level when its value is less than the level, else above; above it may
// be on the level (equal). A tetrahedron with vertices on both sides is cut by the plane of the
// level (the field is linear in it): one vertex apart (below or above) gives a triangle, two
// apart a quad of two triangles, its points on the edges from below to above at
// `t = (level - fu) / (fw - fu)` (the vertex `w` itself when it is on the level). The quad's
// points go round its edges (ac, ad, bd, bc for a and b below, c and d above), split on the
// diagonal (ac, bd). A triangle with a point twice (vertices on the level make them: the same
// vertex from two edges) has no area and is dropped; the others all have some.
//
// A face whose three vertices are on the level, of a tetrahedron whose fourth is not, lies on
// the level: it is drawn once, by the tetrahedron of the smallest index which has it. Either
// tetrahedron of the face may have it, whichever side its fourth vertex is: the plane between
// below and above, as well as a ridge or a valley of the field on the level. A tetrahedron with
// all four vertices on the level draws nothing (its faces are inside the level's region, or drawn
// as above).
//
// Each triangle is turned towards the larger values: counterclockwise seen from the side the
// field grows to in its tetrahedron. A tetrahedron with a missing value (NaN or infinite) draws
// nothing.
import type { Mesh } from '../source/types'

type Vec3 = [number, number, number]

/**
 * The triangles of the iso-surface of `nodal` (`[V]`) at `level`: `[3k, 3]` xyz um per vertex,
 * f64, in the order of the tetrahedra.
 */
export function isoPoints(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  nodal: Float64Array,
  level: number,
): Float64Array {
  const { vertices, cells } = mesh
  const N = cells.length / 4
  const values = (c: number): number[] | undefined => {
    const f: number[] = []
    for (let k = 0; k < 4; k++) {
      const value = nodal[cells[4 * c + k] ?? 0] ?? NaN
      if (!Number.isFinite(value)) return undefined
      f.push(value)
    }
    return f
  }
  // the faces on the level and the smallest tetrahedron which has each
  const owners = new Map<string, number>()
  for (let c = 0; c < N; c++) {
    const f = values(c)
    const key = f && faceKey(cells, c, f, level)
    if (key !== undefined && !owners.has(key)) owners.set(key, c)
  }
  const out: number[] = []
  for (let c = 0; c < N; c++) {
    const f = values(c)
    if (!f) continue
    const p = [0, 1, 2, 3].map((k): Vec3 => {
      const v = cells[4 * c + k] ?? 0
      return [vertices[3 * v] ?? 0, vertices[3 * v + 1] ?? 0, vertices[3 * v + 2] ?? 0]
    })
    const pk = (k: number): Vec3 => p[k] ?? [0, 0, 0]
    const fk = (k: number): number => f[k] ?? 0
    let below = 0
    let on = 0
    for (let k = 0; k < 4; k++) {
      if (fk(k) < level) below |= 1 << k
      if (fk(k) === level) on |= 1 << k
    }
    const key = faceKey(cells, c, f, level)
    if (key !== undefined) {
      if (owners.get(key) !== c) continue
      // the face, towards the larger values: away from the fourth vertex when it is below
      const fourth = [0, 1, 2, 3].find((k) => (on & (1 << k)) === 0) ?? 0
      const [q0, q1, q2] = [0, 1, 2, 3].filter((k) => k !== fourth).map(pk) as [Vec3, Vec3, Vec3]
      const centre = scale(add(add(q0, q1), q2), 1 / 3)
      const dir = scale(sub(pk(fourth), centre), Math.sign(fk(fourth) - level))
      push(out, [q0, q1, q2], dot(cross(sub(q1, q0), sub(q2, q0)), dir) < 0)
      continue
    }
    if (below === 0 || below === 15) continue
    const lo = [0, 1, 2, 3].filter((k) => (below & (1 << k)) !== 0)
    const hi = [0, 1, 2, 3].filter((k) => (below & (1 << k)) === 0)
    // the edges (below, above) of the cut's points, round it
    let edges: [number, number][]
    if (lo.length === 2) {
      const [a = 0, b = 0] = lo
      const [cc = 0, d = 0] = hi
      edges = [
        [a, cc],
        [a, d],
        [b, d],
        [b, cc],
      ]
    } else if (lo.length === 1) {
      const s = lo[0] ?? 0
      edges = hi.map((o) => [s, o])
    } else {
      const s = hi[0] ?? 0
      edges = lo.map((o) => [o, s])
    }
    // a point is its vertex above when that is on the level, else a point of its edge
    const ids = edges.map(([u, w]) => ((on & (1 << w)) !== 0 ? w : 4 + 4 * u + w))
    const q = edges.map(([u, w]): Vec3 => {
      if ((on & (1 << w)) !== 0) return pk(w)
      const t = (level - fk(u)) / (fk(w) - fk(u))
      return add(pk(u), scale(sub(pk(w), pk(u)), t))
    })
    // from the mean of those below to the mean of those above: where the field grows
    const mean = (ks: number[]) => scale(ks.map(pk).reduce<Vec3>(add, [0, 0, 0]), 1 / ks.length)
    const dir = sub(mean(hi), mean(lo))
    const [q0 = pk(0), q1 = q0, q2 = q0, q3 = q0] = q
    const normal =
      q.length === 4 ? cross(sub(q2, q0), sub(q3, q1)) : cross(sub(q1, q0), sub(q2, q0))
    const flip = dot(normal, dir) < 0
    const [i0 = 0, i1 = 0, i2 = 0, i3 = 0] = ids
    if (distinct(i0, i1, i2)) push(out, [q0, q1, q2], flip)
    if (q.length === 4 && distinct(i0, i2, i3)) push(out, [q0, q2, q3], flip)
  }
  return Float64Array.from(out)
}

/** The triangles of `isoPoints` in f32, as the GPU's (`[3k, 3]` xyz um per vertex). */
export function isoTriangles(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  nodal: Float64Array,
  level: number,
): Float32Array {
  return Float32Array.from(isoPoints(mesh, nodal, level))
}

/**
 * The key of the face of tetrahedron `c` on the level (`f` its values): its three vertices
 * sorted, when exactly three are on the level; else none.
 */
function faceKey(
  cells: Uint32Array,
  c: number,
  f: readonly number[],
  level: number,
): string | undefined {
  const face: number[] = []
  for (let k = 0; k < 4; k++) if (f[k] === level) face.push(cells[4 * c + k] ?? 0)
  return face.length === 3 ? face.sort((a, b) => a - b).join(',') : undefined
}

/** Appends the triangle, its last two points swapped when `flip`. */
function push(out: number[], [a, b, c]: [Vec3, Vec3, Vec3], flip: boolean): void {
  if (flip) out.push(...a, ...c, ...b)
  else out.push(...a, ...b, ...c)
}

function distinct(a: number, b: number, c: number): boolean {
  return a !== b && b !== c && a !== c
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s]
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
