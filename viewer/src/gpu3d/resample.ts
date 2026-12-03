// The volume of the 3D view: a field on the tetrahedra resampled into a regular grid of voxels
// over the mesh's box, which the volume mode ray marches. `gridFor` picks the grid within a
// memory budget; `voxelOwners` and `resample` are the CPU's resampling, the exact reference of
// the GPU's (volume-pass.ts, shaders/resample.wgsl), which follows the same rules:
//
// - The grid spans the box of the mesh's vertices (`box3`); voxel `(i, j, k)` stands for the
//   value at its centre, `min + (i + 0.5, j + 0.5, k + 0.5) * (max - min) / grid`, and has the
//   index `i + nx (j + ny k)` (x fastest, as a 3D texture's texels).
// - A tetrahedron contains a point when each of its 4 barycentric weights is at least
//   `-CONTAIN_EPS` (a tolerance, so that a point on a face shared by two tetrahedra is in both,
//   whatever the rounding). Of the tetrahedra which contain a voxel's centre, the one of the
//   smallest index is the voxel's own (whatever the order the GPU's threads run in); a voxel
//   whose centre no tetrahedron contains is NaN (outside the mesh).
// - The values are nodal (a cell value averaged to the vertices first, as the spec settles for
//   the volume): a voxel's value is the linear interpolation of its tetrahedron's vertices' values
//   at its centre, NaN when one of them is missing (NaN or infinite).
import type { Mesh } from '../source/types'
import { box3, type Box3 } from '../slice/plane'

/**
 * The density of the cloud of the highest value at full opacity, per mean chord of the mesh's
 * whole box (`4 V / S`, its volume over its surface: Cauchy's mean length of a line through it;
 * volume-draw.ts `extinctionOf`): light crossing a mean chord through it keeps e^-3 (5 %),
 * through values half way up the range (t^2 = 1/4) e^-0.75 (47 %). So the cloud reads through its
 * whole depth at 100 %, whatever its grid or step, and is about as dense through a cube as
 * through a thin slab (a vertical line through the kept half at the range's top: 89 % in a cube,
 * 61 % in a slab of 75 um of a lobule). Of the whole box, not the part the clip keeps: the
 * density does not change with the clip.
 */
export const VOLUME_EXTINCTION = 3

/**
 * The GPU memory of the volume mode's own, all of it: the voxels of all panels and the extras of
 * `TARGET_MARGIN` (the frames' own attachments are the 3D view's, in every mode).
 */
export const VOLUME_BUDGET = 256 * 2 ** 20
/**
 * Of a budget, what the voxels leave to the volume's other memory: per panel the targets of its
 * cloud (volume-draw.ts: a moving view's, rgba16float at half the canvas's size, and the one at
 * rest, rgba8unorm at its size, twice with see-through vessels: 24 MB for 2560 x 1600 device
 * pixels, 40 MB with them) and the cell values averaged to the vertices (4 bytes a vertex):
 * 64 MiB, room for those of the panels which share such a screen.
 */
export const TARGET_MARGIN = 64 * 2 ** 20
/** The GPU memory of a voxel's tetrahedron (a u32, once per mesh: volume-pass.ts `VolumeGrid`). */
export const OWNER_BYTES = 4
/**
 * The GPU memory of a voxel's value, per panel (an r32float texel: volume-pass.ts `VolumePass`).
 */
export const TEXEL_BYTES = 4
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

/** The GPU memory of the voxels of `grid` for `panels` panels, bytes: one owner, a texel each. */
export function volumeBytes(grid: readonly [number, number, number], panels = 1): number {
  return (OWNER_BYTES + panels * TEXEL_BYTES) * grid[0] * grid[1] * grid[2]
}

/**
 * The fewest voxels of a grid (within the budget): 2^23, 203^3 for a cube (64 MiB for one panel),
 * so that the border of a coarse mesh's cloud, which fades out over a voxel, stays sharp at the
 * view which fits it: the live 75 um slab (32,035 tetrahedra, 600 x 520 x 75 um) gets voxels of
 * 1.4 um, about a device pixel at 1280 px, where 128^3 gave 2.2 um and a wider, grainy fade at
 * its outer walls.
 */
export const MIN_VOXELS = 2 ** 23
/**
 * The voxels of a grid per tetrahedron of its mesh, above `MIN_VOXELS` and within the budget: 64,
 * a voxel's edge about an eighth of a tetrahedron's of the mean size, so that the finer
 * tetrahedra of an adaptive mesh are still a few voxels across; the lobules and the vessels'
 * block (450,000 to 550,000 tetrahedra) and larger meshes take the whole budget.
 */
export const VOXELS_PER_TETRAHEDRON = 64

/**
 * The voxel counts of the grid over `box` of a mesh of `tetrahedra` for `panels` panels: voxels
 * in proportion to the mesh, `VOXELS_PER_TETRAHEDRON` per tetrahedron but at least `MIN_VOXELS`,
 * as many as fit within `maxBytes` of GPU memory in all (the voxels' `volumeBytes` and, once,
 * the `TARGET_MARGIN`): a small mesh takes little memory and little time to resample, a large
 * one the whole budget. Near-cubic voxels in um, so the counts follow the box's aspect (a thin
 * slab is as many voxels thick as its height allows). At most `MAX_VOXELS` in all and
 * `MAX_DIMENSION` on an axis (the voxels left go to the other axes), one on an axis without
 * extent. The panels share the grid.
 */
export function gridFor(box: Box3, tetrahedra: number, maxBytes: number, panels = 1): Grid {
  if (!Number.isInteger(panels) || panels < 1)
    throw new Error(`a volume of ${String(panels)} panels`)
  const fit = Math.min(
    Math.floor((maxBytes - TARGET_MARGIN) / (OWNER_BYTES + panels * TEXEL_BYTES)),
    MAX_VOXELS,
  )
  if (fit < 1) {
    throw new Error(`a budget of ${String(maxBytes)} bytes leaves no voxel beside the margin`)
  }
  const voxels = Math.min(fit, Math.max(MIN_VOXELS, VOXELS_PER_TETRAHEDRON * tetrahedra))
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

/** A tetrahedron's first vertex and the rows of the inverse of its edges from it. */
interface Inverse {
  p0: [number, number, number]
  rows: [number, number, number][]
}

/**
 * Tetrahedron `t`'s inverse: its barycentric weights at x are `1 - b1 - b2 - b3, b1, b2, b3`,
 * `b_k = rows[k - 1] . (x - p0)`; undefined for a flat one.
 */
function inverseOf(mesh: Pick<Mesh, 'vertices' | 'cells'>, t: number): Inverse | undefined {
  const { vertices, cells } = mesh
  const at = (c: number): [number, number, number] => {
    const v = get(cells, 4 * t + c)
    return [get(vertices, 3 * v), get(vertices, 3 * v + 1), get(vertices, 3 * v + 2)]
  }
  const p0 = at(0)
  const [e1, e2, e3] = [at(1), at(2), at(3)].map((q) => q.map((x, a) => x - get(p0, a)))
  if (!e1 || !e2 || !e3) return undefined
  const c23 = cross(e2, e3)
  const det = get(e1, 0) * c23[0] + get(e1, 1) * c23[1] + get(e1, 2) * c23[2]
  if (det === 0) return undefined
  const rows = [c23, cross(e3, e1), cross(e1, e2)].map(
    (r) => r.map((x) => x / det) as [number, number, number],
  )
  return { p0, rows }
}

/** The barycentric weights of `x` in the tetrahedron of `inverse`. */
function weightsAt(inverse: Inverse, x: readonly number[]): [number, number, number, number] {
  const d = [0, 1, 2].map((a) => get(x, a) - get(inverse.p0, a))
  const [b1, b2, b3] = inverse.rows.map(
    (r) => get(r, 0) * get(d, 0) + get(r, 1) * get(d, 1) + get(r, 2) * get(d, 2),
  )
  const [w1 = NaN, w2 = NaN, w3 = NaN] = [b1, b2, b3]
  return [1 - w1 - w2 - w3, w1, w2, w3]
}

/**
 * The tetrahedron of each voxel of `grid` over the box of `mesh`'s vertices (the rules above):
 * `[nx ny nz]`, x fastest, -1 for a voxel whose centre no tetrahedron contains. As the GPU's
 * `own` pass finds them (volume-pass.ts `VolumeGrid`).
 */
export function voxelOwners(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  grid: readonly [number, number, number],
): Int32Array {
  const { vertices, cells } = mesh
  const [nx, ny, nz] = grid
  const box = box3(vertices)
  const step = [0, 1, 2].map((a) => (get(box.max, a) - get(box.min, a)) / get(grid, a))
  const owners = new Int32Array(nx * ny * nz).fill(-1)
  const N = cells.length / 4
  for (let t = 0; t < N; t++) {
    const inverse = inverseOf(mesh, t)
    if (!inverse) continue
    const range = [0, 1, 2].map((a) => {
      const xs = [0, 1, 2, 3].map((c) => get(vertices, 3 * get(cells, 4 * t + c) + a))
      return voxelRange(
        Math.min(...xs),
        Math.max(...xs),
        get(box.min, a),
        get(step, a),
        get(grid, a),
      )
    })
    const [[i0, i1] = [0, -1], [j0, j1] = [0, -1], [k0, k1] = [0, -1]] = range
    for (let k = k0; k <= k1; k++) {
      for (let j = j0; j <= j1; j++) {
        for (let i = i0; i <= i1; i++) {
          const v = i + nx * (j + ny * k)
          // in order of index: the first which contains it is the smallest
          if (get(owners, v) >= 0) continue
          const w = weightsAt(inverse, voxelCentre(box, grid, i, j, k))
          if (Math.min(...w) >= -CONTAIN_EPS) owners[v] = t
        }
      }
    }
  }
  return owners
}

/**
 * `nodal` (`[V]`, NaN or infinite: missing) resampled at the voxel centres of `grid` over the box
 * of `mesh`'s vertices: `[nx ny nz]`, x fastest, the linear interpolation in the voxel's
 * tetrahedron, NaN where one of its vertices is missing and outside the mesh. A cell value is
 * averaged to the vertices first (the volume of the spec; average.ts `vertexAverage`).
 */
export function resample(
  mesh: Pick<Mesh, 'vertices' | 'cells'>,
  nodal: Float64Array,
  grid: readonly [number, number, number],
): Float32Array {
  const { vertices, cells } = mesh
  if (nodal.length !== vertices.length / 3) {
    const V = vertices.length / 3
    throw new Error(`${String(nodal.length)} nodal values on a mesh of ${String(V)} vertices`)
  }
  const [nx, ny] = grid
  const box = box3(vertices)
  const owners = voxelOwners(mesh, grid)
  const out = new Float32Array(owners.length).fill(NaN)
  for (let v = 0; v < owners.length; v++) {
    const t = get(owners, v)
    if (t < 0) continue
    const f = [0, 1, 2, 3].map((c) => nodal[get(cells, 4 * t + c)] ?? NaN)
    const inverse = inverseOf(mesh, t)
    if (!inverse || f.some((x) => !Number.isFinite(x))) continue
    const [i, j, k] = [v % nx, Math.floor(v / nx) % ny, Math.floor(v / (nx * ny))]
    const w = weightsAt(inverse, voxelCentre(box, grid, i, j, k))
    out[v] = w.reduce((sum, wk, c) => sum + wk * get(f, c), 0)
  }
  return out
}
