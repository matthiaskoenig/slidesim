// The geometry of an axis-aligned plane of the voxel grid: its in-plane axes, its corners, and the
// orthographic view that shows the whole plane face on (the 2D slice view, and the tests).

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
