// The table of marching cubes for the voxel viewer's iso-surfaces (shaders/marching-cubes.wgsl),
// made here rather than typed in: for each of the 256 cases of a cube's corners above the level,
// the iso-lines on its six faces chained into loops and each loop cut into a fan of triangles.
//
// A corner `c` (0..7) of a cube lies at (c & 1, c >> 1 & 1, c >> 2 & 1); an edge joins two corners
// one bit apart ([`CUBE_EDGES`]). On each face, walked counterclockwise as seen from outside the
// cube, an iso-line runs from an edge where the walk enters the corners above the level to the next
// edge, where it leaves them: a face with two corners above the level on a diagonal (the ambiguous
// face) so cuts off each of them, a rule of the face's corners alone, so that the two cubes of a
// face agree on it and the surface is closed. Each crossed edge is where one face's line ends and
// its neighbour's begins, so the lines chain into loops, oriented alike in every cube.

/** The corners of each of the cube's 12 edges: x edges, then y, then z. */
export const CUBE_EDGES: readonly (readonly [number, number])[] = (() => {
  const edges: [number, number][] = []
  for (let axis = 0; axis < 3; axis++) {
    for (let c = 0; c < 8; c++) {
      if (((c >> axis) & 1) === 0) edges.push([c, c | (1 << axis)])
    }
  }
  return edges
})()

/** The entries per case of [`marchingTable`]: up to 5 triangles of 3 edges (the most a case
 * has), then -1s. */
export const MAX_CASE_ENTRIES = 16

function edgeOf(a: number, b: number): number {
  const e = CUBE_EDGES.findIndex(([p, q]) => (p === a && q === b) || (p === b && q === a))
  if (e < 0) throw new Error(`no edge from corner ${String(a)} to ${String(b)}`)
  return e
}

/** The corners of each face in order, counterclockwise as seen from outside the cube. */
function faces(): number[][] {
  const out: number[][] = []
  for (let a = 0; a < 3; a++) {
    const u = (a + 1) % 3
    const v = (a + 2) % 3
    for (const side of [0, 1]) {
      const corner = (bu: number, bv: number) => (side << a) | (bu << u) | (bv << v)
      const cycle = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)]
      // counterclockwise about +a; the face at the low side looks along -a
      out.push(side === 1 ? cycle : cycle.reverse())
    }
  }
  return out
}

/** The triangles of case `index` (bit `c` set: corner `c` above the level), as edge indices. */
function triangulate(index: number): number[] {
  const above = (c: number) => ((index >> c) & 1) === 1
  // each iso-line on a face: from the edge entering the corners above to the next crossed edge
  const next = new Map<number, number>()
  for (const cycle of faces()) {
    const crossings: { edge: number; entering: boolean }[] = []
    for (let i = 0; i < 4; i++) {
      const a = cycle[i] ?? 0
      const b = cycle[(i + 1) % 4] ?? 0
      if (above(a) !== above(b)) crossings.push({ edge: edgeOf(a, b), entering: above(b) })
    }
    crossings.forEach((c, i) => {
      if (!c.entering) return
      const end = crossings[(i + 1) % crossings.length]
      if (!end) return
      next.set(c.edge, end.edge)
    })
  }
  const triangles: number[] = []
  const used = new Set<number>()
  for (const start of next.keys()) {
    if (used.has(start)) continue
    const loop: number[] = []
    for (let e: number | undefined = start; e !== undefined && !used.has(e); e = next.get(e)) {
      used.add(e)
      loop.push(e)
    }
    for (let k = 1; k + 1 < loop.length; k++) {
      triangles.push(loop[0] ?? 0, loop[k] ?? 0, loop[k + 1] ?? 0)
    }
  }
  return triangles
}

let made: Int32Array<ArrayBuffer> | undefined

/** The table: [`MAX_CASE_ENTRIES`] edge indices per case, its triangles' then -1s. */
export function marchingTable(): Int32Array<ArrayBuffer> {
  if (made) return made
  const table = new Int32Array(256 * MAX_CASE_ENTRIES).fill(-1)
  for (let index = 0; index < 256; index++) {
    const t = triangulate(index)
    if (t.length > MAX_CASE_ENTRIES) {
      throw new Error(`case ${String(index)} has ${String(t.length / 3)} triangles`)
    }
    table.set(t, index * MAX_CASE_ENTRIES)
  }
  made = table
  return table
}
