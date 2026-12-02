// The iso-surface of a nodal field (P1 on tetrahedra) by marching tetrahedra on the CPU: the
// exact reference of the GPU's (iso-pass.ts, shaders/iso.wgsl), which follows it step by step.
//
// A vertex is below the level when its value is less than the level, else above (on the level
// counts as above). A tetrahedron with vertices on both sides is cut by the plane of the level
// (the field is linear in it): one vertex apart (below or above) gives a triangle, two apart a
// quad of two triangles, its points on the edges from below to above at `t = (level - fu) / (fw
// - fu)`. The quad's points go round its edges (ac, ad, bd, bc for a and b below), split on the
// diagonal (ac, bd). Each triangle is turned towards the larger values: counterclockwise seen
// from the side the field grows to. A tetrahedron with a missing value (NaN or infinite) draws
// nothing.
import type { Mesh } from '../source/types'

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
  const out: number[] = []
  const index = [0, 0, 0, 0]
  const f = [0, 0, 0, 0]
  const p: [number, number, number][] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ]
  const crossing = (u: number, w: number): [number, number, number] => {
    const fu = f[u] ?? 0
    const t = (level - fu) / ((f[w] ?? 0) - fu)
    const a = p[u] ?? [0, 0, 0]
    const b = p[w] ?? [0, 0, 0]
    return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])]
  }
  tets: for (let c = 0; c < N; c++) {
    let below = 0
    for (let k = 0; k < 4; k++) {
      const v = cells[4 * c + k] ?? 0
      const value = nodal[v] ?? NaN
      if (!Number.isFinite(value)) continue tets
      index[k] = v
      f[k] = value
      if (value < level) below |= 1 << k
    }
    if (below === 0 || below === 15) continue
    const lo: number[] = []
    const hi: number[] = []
    const dir: [number, number, number] = [0, 0, 0]
    for (let k = 0; k < 4; k++) {
      const v = index[k] ?? 0
      const q = p[k] ?? [0, 0, 0]
      for (let x = 0; x < 3; x++) q[x] = vertices[3 * v + x] ?? 0
      const isBelow = (below & (1 << k)) !== 0
      ;(isBelow ? lo : hi).push(k)
    }
    // from the mean of those below to the mean of those above: where the field grows
    for (let x = 0; x < 3; x++) {
      let sumHi = 0
      let sumLo = 0
      for (const k of hi) sumHi += p[k]?.[x] ?? 0
      for (const k of lo) sumLo += p[k]?.[x] ?? 0
      dir[x] = sumHi / hi.length - sumLo / lo.length
    }
    if (lo.length === 2) {
      const [a = 0, b = 0] = lo
      const [cc = 0, d = 0] = hi
      const ac = crossing(a, cc)
      const ad = crossing(a, d)
      const bd = crossing(b, d)
      const bc = crossing(b, cc)
      if (dot(cross(sub(bd, ac), sub(bc, ad)), dir) < 0) {
        out.push(...ac, ...bc, ...bd, ...ac, ...bd, ...ad)
      } else {
        out.push(...ac, ...ad, ...bd, ...ac, ...bd, ...bc)
      }
      continue
    }
    const one = lo.length === 1
    const lone = (one ? lo[0] : hi[0]) ?? 0
    const [q0, q1, q2] = (one ? hi : lo).map((k) => (one ? crossing(lone, k) : crossing(k, lone)))
    if (!q0 || !q1 || !q2) continue
    if (dot(cross(sub(q1, q0), sub(q2, q0)), dir) < 0) out.push(...q0, ...q2, ...q1)
    else out.push(...q0, ...q1, ...q2)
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

type Vec3 = readonly [number, number, number]

function sub(a: Vec3, b: Vec3): [number, number, number] {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

function cross(a: Vec3, b: Vec3): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
