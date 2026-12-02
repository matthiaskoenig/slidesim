// The volume of the 3D view: a field on the tetrahedra resampled into a regular grid of voxels
// over the mesh's box, which the volume mode ray marches. `gridFor` picks the grid within a
// memory budget; `resample` is the CPU's resampling, the exact reference of the GPU's
// (volume-pass.ts, shaders/resample.wgsl), which follows the same rules:
//
// - The grid spans the box of the mesh's vertices (`box3`); voxel `(i, j, k)` stands for the
//   value at its centre, `min + (i + 0.5, j + 0.5, k + 0.5) * (max - min) / grid`, and has the
//   index `i + nx (j + ny k)` (x fastest, as a 3D texture's texels).
// - A tetrahedron contains a point when each of its 4 barycentric weights is at least
//   `-CONTAIN_EPS` (a tolerance, so that a point on a face shared by two tetrahedra is in both,
//   whatever the rounding). Of the tetrahedra which contain a voxel's centre, the one of the
//   smallest index is the voxel's own: the voxel's value is the linear interpolation of its
//   vertices' values there, NaN when one of them is missing (NaN or infinite). A voxel whose
//   centre no tetrahedron contains is NaN (outside the mesh). The rule picks the same tetrahedron
//   for a voxel whatever the order the GPU's threads run in.
import type { Mesh } from '../source/types'
import { box3, type Box3 } from '../slice/plane'

/** The GPU memory of the volume mode, all of it: the voxels and the ray march's targets. */
export const VOLUME_BUDGET = 256 * 2 ** 20
/**
 * Of a budget, what the voxels leave to the ray march's render targets (Task 9): 64 MiB, room for
 * an rgba16float colour and a depth32float target of 2560 x 1600 device pixels (49 MB) and more.
 */
export const TARGET_MARGIN = 64 * 2 ** 20
/**
 * The GPU memory of a voxel: its value (an r32float texel, volume-pass.ts) and the index of its
 * tetrahedron (a u32, found once per mesh).
 */
export const BYTES_PER_VOXEL = 8
/** The largest side of a 3D texture WebGPU guarantees (`maxTextureDimension3D`). */
export const MAX_DIMENSION = 2048
/**
 * The GPU's voxels below this are missing (outside the mesh, or of a tetrahedron with a missing
 * vertex): the slicer's rule (slice.wgsl `MISSING_BELOW`; volume-pass.ts stores -3e38).
 */
export const MISSING_BELOW = -1e37
/**
 * The most voxels of a grid: their tetrahedra (u32) in one storage buffer of WebGPU's default
 * `maxStorageBufferBindingSize`, 128 MiB.
 */
export const MAX_VOXELS = 2 ** 25
/** The tolerance of a barycentric weight below 0 of a point a tetrahedron contains. */
export const CONTAIN_EPS = 1e-4

export type Grid = [number, number, number]

/** Element `a` of `v` (0 out of range, which does not occur). */
const get = (v: ArrayLike<number>, a: number): number => v[a] ?? 0

/** The GPU memory of the voxels of `grid`, bytes (`BYTES_PER_VOXEL` each). */
export function volumeBytes(grid: readonly [number, number, number]): number {
  return BYTES_PER_VOXEL * grid[0] * grid[1] * grid[2]
}

/**
 * The voxel counts of the grid over `box` within `maxBytes` of GPU memory in all (the voxels'
 * `volumeBytes` and the ray march's `TARGET_MARGIN`): as many voxels as fit, near-cubic in um,
 * so the counts follow the box's aspect (a thin slab is as many voxels thick as its height
 * allows). At most `MAX_VOXELS` in all and `MAX_DIMENSION` on an axis (the voxels left go to
 * the other axes), one on an axis without extent.
 */
export function gridFor(box: Box3, maxBytes: number): Grid {
  const voxels = Math.min(Math.floor((maxBytes - TARGET_MARGIN) / BYTES_PER_VOXEL), MAX_VOXELS)
  if (voxels < 1) {
    throw new Error(`a budget of ${String(maxBytes)} bytes leaves no voxel beside the margin`)
  }
  const extent = [0, 1, 2].map((a) => Math.max((box.max[a] ?? 0) - (box.min[a] ?? 0), 0))
  const grid: Grid = [1, 1, 1]
  // the axes whose count is still free: those of an extent, until one reaches MAX_DIMENSION
  let free = [0, 1, 2].filter((a) => (extent[a] ?? 0) > 0)
  for (;;) {
    const fixed = grid.reduce((p, c, a) => (free.includes(a) ? p : p * c), 1)
    const share = voxels / fixed
    const volume = free.reduce((p, a) => p * (extent[a] ?? 0), 1)
    // the voxel's edge, um, of `share` voxels over the free axes
    const edge = (volume / share) ** (1 / free.length)
    let capped = false
    for (const a of free) {
      // a little above 1 so that an exact ratio (30.000000001 or 29.99999999) is not one less
      const count = Math.max(1, Math.floor(((extent[a] ?? 0) / edge) * (1 + 1e-9)))
      grid[a] = Math.min(count, MAX_DIMENSION)
      capped ||= count > MAX_DIMENSION
    }
    if (!capped) break
    free = free.filter((a) => grid[a] !== MAX_DIMENSION)
    if (free.length === 0) break
  }
  // the margin above may give one voxel too many: one less on the axis of the finest voxels (of
  // those above one) until they fit
  while (grid[0] * grid[1] * grid[2] > voxels) {
    const edge = (a: number) => get(extent, a) / get(grid, a)
    const a = [0, 1, 2]
      .filter((x) => get(grid, x) > 1)
      .reduce((best, x) => (edge(x) < edge(best) ? x : best))
    grid[a] = get(grid, a) - 1
  }
  return grid
}

/** The centre of voxel `(i, j, k)` of `grid` over `box`, um. */
export function voxelCentre(
  box: Box3,
  grid: readonly [number, number, number],
  i: number,
  j: number,
  k: number,
): [number, number, number] {
  const at = (a: number, index: number) =>
    get(box.min, a) + ((index + 0.5) * (get(box.max, a) - get(box.min, a))) / get(grid, a)
  return [at(0, i), at(1, j), at(2, k)]
}

/**
 * The first and last voxel index on axis `a` whose centre may lie in a tetrahedron spanning
 * `[lo, hi]` um there (its box widened by what `CONTAIN_EPS` lets a point lie outside), clamped
 * to the grid; the first above the last for none. The GPU's `voxel_range` does the same in f32.
 */
function voxelRange(
  lo: number,
  hi: number,
  min: number,
  step: number,
  count: number,
): [number, number] {
  const slack = 4 * CONTAIN_EPS * (hi - lo)
  const first = Math.max(Math.ceil((lo - slack - min) / step - 0.5), 0)
  const last = Math.min(Math.floor((hi + slack - min) / step - 0.5), count - 1)
  return [first, last]
}

/** `u x w`. */
function cross(u: ArrayLike<number>, w: ArrayLike<number>): [number, number, number] {
  const [u0, u1, u2] = [get(u, 0), get(u, 1), get(u, 2)]
  const [w0, w1, w2] = [get(w, 0), get(w, 1), get(w, 2)]
  return [u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0]
}

/**
 * `nodal` (`[V]`, NaN or infinite: missing) resampled at the voxel centres of `grid` over the
 * box of `mesh`'s vertices: `[nx ny nz]`, x fastest, NaN outside the mesh and where the voxel's
 * tetrahedron has a missing vertex (the rules above).
 */
export function resample(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  nodal: Float64Array,
  grid: readonly [number, number, number],
): Float32Array {
  const { vertices, cells } = mesh
  const [nx, ny, nz] = grid
  const { min, max } = box3(vertices)
  const step = [0, 1, 2].map((a) => (get(max, a) - get(min, a)) / get(grid, a))
  const [sx, sy, sz] = [get(step, 0), get(step, 1), get(step, 2)]
  const out = new Float32Array(nx * ny * nz).fill(NaN)
  // whether a voxel has its tetrahedron: in order of index, the first is the smallest
  const owned = new Uint8Array(nx * ny * nz)
  const N = cells.length / 4
  // the 4 vertices of a tetrahedron, xyz each, and their values
  const p = new Float64Array(12)
  const f = new Float64Array(4)
  for (let t = 0; t < N; t++) {
    let missing = false
    for (let c = 0; c < 4; c++) {
      const v = get(cells, 4 * t + c)
      for (let a = 0; a < 3; a++) p[3 * c + a] = get(vertices, 3 * v + a)
      const value = nodal[v] ?? NaN
      f[c] = value
      missing ||= !Number.isFinite(value)
    }
    // the rows of the inverse of [p1 - p0, p2 - p0, p3 - p0]: b_k = r_k . (x - p0)
    const edge = (c: number) => [0, 1, 2].map((a) => get(p, 3 * c + a) - get(p, a))
    const [e1, e2, e3] = [edge(1), edge(2), edge(3)]
    const c23 = cross(e2, e3)
    const det = get(e1, 0) * c23[0] + get(e1, 1) * c23[1] + get(e1, 2) * c23[2]
    if (det === 0) continue
    const [r1, r2, r3] = [c23, cross(e3, e1), cross(e1, e2)].map((r) => r.map((x) => x / det))
    const range = [0, 1, 2].map((a) => {
      const xs = [0, 1, 2, 3].map((c) => get(p, 3 * c + a))
      return voxelRange(Math.min(...xs), Math.max(...xs), get(min, a), get(step, a), get(grid, a))
    })
    const [[i0, i1] = [0, -1], [j0, j1] = [0, -1], [k0, k1] = [0, -1]] = range
    const [px, py, pz] = [get(p, 0), get(p, 1), get(p, 2)]
    const [f0, f1, f2, f3] = [get(f, 0), get(f, 1), get(f, 2), get(f, 3)]
    const weight = (r: ArrayLike<number> | undefined, dx: number, dy: number, dz: number) =>
      r ? get(r, 0) * dx + get(r, 1) * dy + get(r, 2) * dz : NaN
    for (let k = k0; k <= k1; k++) {
      const dz = get(min, 2) + (k + 0.5) * sz - pz
      for (let j = j0; j <= j1; j++) {
        const dy = get(min, 1) + (j + 0.5) * sy - py
        for (let i = i0; i <= i1; i++) {
          const v = i + nx * (j + ny * k)
          if (owned[v]) continue
          const dx = get(min, 0) + (i + 0.5) * sx - px
          const b1 = weight(r1, dx, dy, dz)
          const b2 = weight(r2, dx, dy, dz)
          const b3 = weight(r3, dx, dy, dz)
          const b0 = 1 - b1 - b2 - b3
          if (!(Math.min(b0, b1, b2, b3) >= -CONTAIN_EPS)) continue
          owned[v] = 1
          out[v] = missing ? NaN : b0 * f0 + b1 * f1 + b2 * f2 + b3 * f3
        }
      }
    }
  }
  return out
}
