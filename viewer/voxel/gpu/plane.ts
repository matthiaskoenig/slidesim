// The geometry of an axis-aligned plane of the voxel grid: its in-plane axes, its corners, the
// orthographic view that shows the whole plane face on (the tests), and that of the 2D slice view,
// the picture of the FEM viewer's slices under its camera.
import { pictureSign } from '../../src/slice/plane'

export type Vec3 = [number, number, number]

/** The two in-plane axes of the plane normal to `axis`: the plane's u (right) and v (up). */
export function planeAxes(axis: 0 | 1 | 2): [number, number] {
  return axis === 0 ? [1, 2] : axis === 1 ? [0, 2] : [0, 1]
}

/**
 * The view-projection (column-major, WebGPU clip space) of an orthographic view of the plane normal
 * to `axis` over the grid's extent: its u from left to right, its v from bottom to top, depth 0.5.
 */
export function orthoForPlane(
  axis: 0 | 1 | 2,
  minUm: Vec3,
  dims: Vec3,
  voxelUm: number,
): Float32Array {
  const [u, v] = planeAxes(axis)
  const u0 = minUm[u] ?? 0
  const v0 = minUm[v] ?? 0
  const su = 2 / ((dims[u] ?? 1) * voxelUm)
  const sv = 2 / ((dims[v] ?? 1) * voxelUm)
  const m = new Float32Array(16)
  // clip.x = su (p_u - u0) - 1, clip.y = sv (p_v - v0) - 1, clip.z = 0.5, clip.w = 1
  m[u * 4 + 0] = su
  m[v * 4 + 1] = sv
  m[12] = -su * u0 - 1
  m[13] = -sv * v0 - 1
  m[14] = 0.5
  m[15] = 1
  return m
}

/**
 * An orthographic view of the whole grid seen from above (+z towards the viewer): x right, y up,
 * clip depth 0 at the grid's top (z max) and 1 at its bottom, so a ray from depth 0 to 1 crosses
 * the grid along -z.
 */
export function orthoFromAbove(minUm: Vec3, dims: Vec3, voxelUm: number): Float32Array {
  const m = orthoForPlane(2, minUm, dims, voxelUm)
  const z0 = minUm[2]
  const depth = dims[2] * voxelUm
  // clip.z = (z0 + depth - z) / depth
  m[10] = -1 / depth
  m[14] = (z0 + depth) / depth
  return m
}

/**
 * The view-projection of a 2D slice view as the FEM viewer draws its slices (src/slice/plane.ts
 * `toPicture`): the plane normal to `axis` with the picture's point `centre` (um) at the target's
 * centre, `pxPerUm` target px per um, on a target of `width` x `height` px, depth 0.5. The
 * picture's second axis runs downwards: y on a slice across z, minus z (z upwards) across x or y.
 */
export function orthoForCamera(
  axis: 0 | 1 | 2,
  centre: readonly [number, number],
  pxPerUm: number,
  width: number,
  height: number,
): Float32Array {
  const [u, v] = planeAxes(axis)
  const su = (2 * pxPerUm) / width
  const sv = (2 * pxPerUm) / height
  // the picture's y is sign * v (pictureSign): clip.y = -sv (sign p_v - centre_y)
  const sign = pictureSign(axis)
  const m = new Float32Array(16)
  m[u * 4 + 0] = su
  m[v * 4 + 1] = -sign * sv
  m[12] = -su * centre[0]
  m[13] = sv * centre[1]
  m[14] = 0.5
  m[15] = 1
  return m
}

/** `a b` of two column-major 4 x 4 matrices. */
export function multiply(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16)
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) {
      let s = 0
      for (let k = 0; k < 4; k++) s += (a[k * 4 + r] ?? 0) * (b[c * 4 + k] ?? 0)
      out[c * 4 + r] = s
    }
  return out
}
