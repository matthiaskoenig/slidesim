// The cell values of a tetrahedral mesh averaged to its vertices: the continuous field which the
// iso-surfaces and the volume of the 3D view take of a cell-valued variable (one value per
// tetrahedron; the cutaway keeps those flat). Each vertex takes the mean of the tetrahedra around
// it weighted by their volumes; missing cells (NaN or infinite) are skipped, and a vertex of
// missing cells only is missing (NaN). A vertex whose cells all have no volume takes their plain
// mean.
import type { Mesh } from '../source/types'

/** The cell values `cells` (`[N]`) of `mesh` averaged to its vertices: `[V]`. */
export function vertexAverage(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  cells: Float64Array,
): Float64Array {
  const { vertices, cells: tets } = mesh
  const V = vertices.length / 3
  const N = tets.length / 4
  if (cells.length !== N) {
    throw new Error(`${String(cells.length)} cell values for ${String(N)} tetrahedra`)
  }
  const volumes = tetVolumes(mesh)
  const sum = new Float64Array(V)
  const weight = new Float64Array(V)
  // the plain sum and count of the cells around each vertex: its mean when they have no volume
  const plainSum = new Float64Array(V)
  const plainCount = new Uint32Array(V)
  for (let c = 0; c < N; c++) {
    const value = cells[c] ?? NaN
    if (!Number.isFinite(value)) continue
    const volume = volumes[c] ?? 0
    for (let k = 0; k < 4; k++) {
      const v = tets[4 * c + k] ?? 0
      sum[v] = (sum[v] ?? 0) + volume * value
      weight[v] = (weight[v] ?? 0) + volume
      plainSum[v] = (plainSum[v] ?? 0) + value
      plainCount[v] = (plainCount[v] ?? 0) + 1
    }
  }
  const out = new Float64Array(V)
  for (let v = 0; v < V; v++) {
    const w = weight[v] ?? 0
    const count = plainCount[v] ?? 0
    if (w > 0) out[v] = (sum[v] ?? 0) / w
    else out[v] = count > 0 ? (plainSum[v] ?? 0) / count : NaN
  }
  return out
}

/** The volume of each tetrahedron of `mesh`, um^3 (`[N]`, of either orientation). */
export function tetVolumes(mesh: Pick<Mesh, 'vertices' | 'cells'>): Float64Array {
  const { vertices, cells } = mesh
  const volumes = new Float64Array(cells.length / 4)
  for (let c = 0; c < volumes.length; c++) {
    const [a = 0, b = 0, d = 0, e = 0] = cells.subarray(4 * c, 4 * c + 4)
    volumes[c] = Math.abs(volume6(vertices, a, b, d, e)) / 6
  }
  return volumes
}

/** Six times the signed volume of the tetrahedron `(a, b, d, e)`. */
function volume6(vertices: Float64Array, a: number, b: number, d: number, e: number): number {
  const at = (v: number, x: number) => (vertices[3 * v + x] ?? 0) - (vertices[3 * a + x] ?? 0)
  const [ux, uy, uz] = [at(b, 0), at(b, 1), at(b, 2)]
  const [vx, vy, vz] = [at(d, 0), at(d, 1), at(d, 2)]
  const [wx, wy, wz] = [at(e, 0), at(e, 1), at(e, 2)]
  return ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx)
}
