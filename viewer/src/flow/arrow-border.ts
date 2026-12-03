// The flow arrows at the mesh's border, the one rule of the 2D view (gpu/flow2d.ts, on triangles)
// and the 3D view (gpu3d/arrows.ts, on tetrahedra), so that the 2D slice and the 3D cut of one
// result show the same arrows (ruling R18). An arrow is centred on its foot and kept inside the
// mesh: no longer than twice its reach, the distance from its foot to the border along it,
// forwards or backwards, whichever is nearer. A foot on the border has none: its reach is about
// 0 (`onBorder`), or its arrow runs along the border (`alongBorder`): a small step across it, a
// little before or after the foot, leaves the mesh. Such an arrow would lie on the outline of the
// mesh, or of a hole or a lumen, half outside it.

/** A foot within this share of the arrows' spacing of the border lies on it. */
export const BORDER_SHARE = 1e-9

/** How far ahead and back of the foot `alongBorder` looks across the arrow, in steps. */
const LOOK = 1e3

/** The mesh as an arrow's border sees it: its cells, and the distance to its border in them. */
export interface BorderWalk<V extends readonly number[]> {
  /** The cell the point `q` lies in; none off the mesh. */
  locate(q: V): number | undefined
  /** The distance from `q` in `cell` along the unit `dir` to the border; Infinity past `cap`. */
  toBorder(cell: number, q: V, dir: V, cap: number): number
}

/** Whether a foot of `reach` lies on the border, for arrows `spacing` apart (at the finest). */
export function onBorder(reach: number, spacing: number): boolean {
  return !(reach > BORDER_SHARE * spacing)
}

/**
 * Whether the arrow from `p` along the unit `dir` runs along the border: from a point a thousand
 * steps (`BORDER_SHARE` of `spacing`) before or after `p`, a step of twice that along one of the
 * unit directions `across` it leaves the mesh. A point ahead or back which is off the mesh tells
 * nothing: the foot is then within that of the border along the arrow, its reach about 0.
 */
export function alongBorder<V extends readonly number[]>(
  walk: BorderWalk<V>,
  p: V,
  dir: V,
  across: readonly V[],
  spacing: number,
): boolean {
  const offset = LOOK * BORDER_SHARE * spacing
  for (const sign of [1, -1]) {
    const q = p.map((x, k) => x + sign * offset * (dir[k] ?? 0)) as unknown as V
    const cell = walk.locate(q)
    if (cell === undefined) continue
    for (const d of across) {
      if (walk.toBorder(cell, q, d, 2 * offset) <= 2 * offset) return true
    }
  }
  return false
}
