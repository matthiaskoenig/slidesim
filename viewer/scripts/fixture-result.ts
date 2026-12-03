// Small synthetic result/2 stores for the tests, written with zarrita as docs/contracts.md lays
// them out (Zarr v3, zstd): the mesh, two fields, cell values, their extents and the tags.
// `writeFixtureResult` writes a 2D store (triangles, one cell value per triangle, a tag of the
// triangles and one of edges), `fixtureBox3d` a 3D one (the tetrahedra of a cube, the tags of
// two of its faces). The values are `fixtureField` (or the test's own) and `fixtureCells` in 2D,
// `box3dField` and `box3dCells` in 3D, so a test knows what it should read.
// Times from `written` on have no chunks, as in a store whose run is still going on.
// A store has the steady perfusion (`flow/`) and the vessel trees (`vessels/`) when asked for:
// `fixtureFlow` and `fixtureVessels` make them.
import { mkdir, rm } from 'node:fs/promises'
import { join } from 'node:path'
import FileSystemStore from '@zarrita/storage/fs'
import * as zarr from 'zarrita'
import type { Flow, ResultMeta, SlideMeta, Vessels } from '../src/source/types'

export interface FixtureOptions {
  /** `[V, 2]` row-major, um. */
  vertices: Float64Array
  /** `[N, 3]` row-major vertex indices, counterclockwise. */
  triangles: Uint32Array
  /** The output times in s. */
  times: number[]
  /** The number of times written. */
  written: number
  /** Whether the triangles hold cells (default true); without, as a study without cells. */
  cells?: boolean
  /** The coarse id of triangle 0 (default 0n): triangle i has `firstId + i`. */
  firstId?: bigint
  /** `[V]` the values of field `id` at time index `t` (default `fixtureField`). */
  field?: (id: string, t: number) => Float64Array
  /** The slide whose frame the scene lies in (default: none). */
  slide?: SlideMeta
  /** The cell values (default `[FIXTURE_CELL_VALUE]`), each `fixtureCells` of its name. */
  cellValues?: readonly string[]
  /** The steady perfusion `flow/` (default: none). */
  flow?: Flow
  /** The vessel trees `vessels/` (default: none), the tree of each segment as `treeType`. */
  vessels?: Vessels & { treeType?: 'uint8' | 'uint16' | 'uint32' }
}

/**
 * The pressure of `fixtureFlow` at (`dx`, `dy`, `dz`) um from the first vertex of the mesh, Pa:
 * linear, so that a test knows it anywhere.
 */
export function flowPressure(dx: number, dy: number, dz = 0): number {
  return 2000 - 1.5 * dx + 0.75 * dy - 0.5 * dz
}

/** The velocity of `fixtureFlow` in cell `c`, um/s: its first `dimension` components. */
export function flowVelocity(c: number, dimension: 2 | 3): number[] {
  return [1.5 + c / 100, -0.75 + c / 200, 0.5 - c / 400].slice(0, dimension)
}

/**
 * The steady perfusion of a mesh (`[V, dimension]` vertices, `[N, dimension + 1]` cells):
 * `flowPressure` at the vertices and `flowVelocity` in the cells.
 */
export function fixtureFlow(dimension: 2 | 3, vertices: Float64Array, cells: Uint32Array): Flow {
  const V = vertices.length / dimension
  const N = cells.length / (dimension + 1)
  const origin = Array.from(vertices.subarray(0, dimension))
  const pressure = Float64Array.from({ length: V }, (_, v) => {
    const [dx = 0, dy = 0, dz = 0] = origin.map((o, k) => (vertices[dimension * v + k] ?? 0) - o)
    return flowPressure(dx, dy, dz)
  })
  const velocity = new Float64Array(N * dimension)
  for (let c = 0; c < N; c++) velocity.set(flowVelocity(c, dimension), dimension * c)
  return { pressure, velocity }
}

/**
 * Vessel trees about the box `[0, side]^3`: an arterial, a portal, a venous and a biliary tree of
 * two segments each, the venous one reaching beyond the box; their trees `A`, `P`, `V`, `B`.
 */
export function fixtureVessels(side: number = BOX3D_SIDE): Vessels {
  const h = side / 2
  const segments: [number[], number[], number, number][] = [
    [[0, h, h], [h, h, h], 30, 0],
    [[h, h, h], [h, side, h], 20, 0],
    [[h, 0, 0], [h, h, 0.2 * side], 25, 1],
    [[h, h, 0.2 * side], [side, h, 0.2 * side], 15, 1],
    [[-h, h, 0.8 * side], [h, h, 0.8 * side], 40, 2],
    [[h, h, 0.8 * side], [2 * side, 0.5 * h, 0.8 * side], 35, 2],
    [[0.2 * side, 0.2 * side, h], [0.8 * side, 0.2 * side, h], 8, 3],
    [[0.8 * side, 0.2 * side, h], [0.8 * side, 0.8 * side, h], 6, 3],
  ]
  return {
    start: Float64Array.from(segments.flatMap(([a]) => a)),
    end: Float64Array.from(segments.flatMap(([, b]) => b)),
    radius: Float64Array.from(segments.map(([, , r]) => r)),
    tree: Uint32Array.from(segments.map(([, , , t]) => t)),
    trees: ['A', 'P', 'V', 'B'],
  }
}

/**
 * Four branching trees (A, P, V, B) of `count` segments in all about the box `[0, side]^3`, the
 * same for the same arguments: each grows from a root on a face of the box inwards, every segment
 * splitting into two shorter and narrower ones (radii from `side / 30` down, as Murray's law
 * gives them) until the tree has its share of the segments; a branch may leave the box. A load of
 * many segments for the vessel trees of the 3D view.
 */
export function fixtureTrees(count: number, side: number = BOX3D_SIDE): Vessels {
  let seed = 12345
  /** A number in [0, 1), the same sequence every time. */
  const random = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648
    return seed / 2147483648
  }
  const start: number[] = []
  const end: number[] = []
  const radius: number[] = []
  const tree: number[] = []
  const roots: [number[], number[]][] = [
    [
      [0, side / 2, side / 2],
      [1, 0, 0],
    ],
    [
      [side / 2, 0, side / 2],
      [0, 1, 0],
    ],
    [
      [side, side / 2, side / 2],
      [-1, 0, 0],
    ],
    [
      [side / 2, side / 2, 0],
      [0, 0, 1],
    ],
  ]
  roots.forEach(([root, heading], t) => {
    const share = Math.floor(count / 4) + (t < count % 4 ? 1 : 0)
    // breadth first: the segments of a level before those of the next
    let level: { at: number[]; dir: number[]; length: number; r: number }[] = [
      { at: root, dir: heading, length: side / 4, r: side / 30 },
    ]
    let made = 0
    while (made < share && level.length > 0) {
      const next: typeof level = []
      for (const branch of level) {
        if (made >= share) break
        const to = branch.at.map((x, a) => x + (branch.dir[a] ?? 0) * branch.length)
        start.push(...branch.at)
        end.push(...to)
        radius.push(branch.r)
        tree.push(t)
        made++
        for (const turn of [-1, 1]) {
          // a direction turned off the branch's by about 35 degrees, about a random axis
          const d = branch.dir.map((x) => x + turn * 0.7 * (random() - 0.5) * 2)
          const norm = Math.hypot(...d) || 1
          next.push({
            at: to,
            dir: d.map((x) => x / norm),
            length: branch.length * (0.7 + 0.1 * random()),
            r: branch.r * 0.79,
          })
        }
      }
      level = next
    }
  })
  return {
    start: Float64Array.from(start),
    end: Float64Array.from(end),
    radius: Float64Array.from(radius),
    tree: Uint32Array.from(tree),
    trees: ['A', 'P', 'V', 'B'],
  }
}

/** The fields of the fixture. */
export const FIXTURE_FIELDS = ['S', 'P'] as const

/** The cell value of the fixture: one cell per triangle (refinements 0). */
export const FIXTURE_CELL_VALUE = 'protein'

/** `[V]` the values of field `id` at time index `t`: none of them a short binary fraction. */
export function fixtureField(id: string, t: number, vertices: number): Float64Array {
  const offset = id === 'S' ? 0 : 100
  return Float64Array.from(
    { length: vertices },
    (_, v) => offset + (Math.sqrt(v + 2) * (t + 1)) / 3,
  )
}

/** `[C]` the cell value `name` at time index `t`. */
export function fixtureCells(name: string, t: number, cells: number): Float64Array {
  const offset = name === FIXTURE_CELL_VALUE ? 0.5 : 0
  return Float64Array.from({ length: cells }, (_, c) => offset + Math.log(c + 2) * (t + 1))
}

/** The grid of `fixtureGrid`: its first vertex in um, its vertices per row and column, their spacing. */
export const GRID = { x0: 30_000, y0: 20_000, cols: 9, rows: 5, spacing: 100 } as const

/**
 * The scene of the end-to-end tests, 800 x 400 um at slide-frame magnitudes: a grid of
 * `GRID.cols` x `GRID.rows` vertices `GRID.spacing` um apart from (`GRID.x0`, `GRID.y0`), the
 * interior ones moved off the grid, two triangles per square with alternating diagonals.
 */
export function fixtureGrid(): { vertices: Float64Array; triangles: Uint32Array } {
  const { x0, y0, cols, rows, spacing } = GRID
  const vertices: number[] = []
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const inside = i > 0 && i < rows - 1 && j > 0 && j < cols - 1
      vertices.push(
        x0 + spacing * j + (inside ? 23 * Math.sin(1.7 * i + 0.3 * j) : 0),
        y0 + spacing * i + (inside ? 19 * Math.cos(1.1 * i + 2.3 * j) : 0),
      )
    }
  }
  const triangles: number[] = []
  for (let i = 0; i + 1 < rows; i++) {
    for (let j = 0; j + 1 < cols; j++) {
      const a = i * cols + j
      if ((i + j) % 2 === 0) triangles.push(a, a + 1, a + cols + 1, a, a + cols + 1, a + cols)
      else triangles.push(a, a + 1, a + cols, a + 1, a + cols + 1, a + cols)
    }
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
}

const ZSTD: zarr.CodecMetadata[] = [
  { name: 'bytes', configuration: { endian: 'little' } },
  { name: 'zstd', configuration: { level: 3, checksum: false } },
]

/** What a store holds; `writeStore` lays it out. */
interface StoreContent {
  dimension: 2 | 3
  /** `[V, dimension]` row-major, um. */
  vertices: Float64Array
  /** `[N, dimension + 1]` row-major. */
  cells: Uint32Array
  /** `[N]` the coarse element of each cell. */
  element: BigUint64Array
  /** The tags of the cells and of the facets, sorted by name as `slidesim run` writes them. */
  tags: ({ name: string; cells: Uint32Array } | { name: string; facets: Uint32Array })[]
  times: number[]
  written: number
  /** `[C]` the elements which hold cells. */
  cellElement: BigUint64Array
  cellValues: readonly string[]
  /** `[V]` the values of field `id` at time index `t`. */
  field: (id: string, t: number) => Float64Array
  /** `[C]` the cell value `name` at time index `t`. */
  cellRow: (name: string, t: number) => Float64Array
  slide?: SlideMeta
  flow?: Flow
  vessels?: Vessels & { treeType?: 'uint8' | 'uint16' | 'uint32' }
}

/**
 * Writes the fixture store `<dir>/result.zarr` (replacing one there) and returns its path. The
 * edge tag `wall` holds the edges of triangle 0, the area tag `tissue` every triangle.
 */
export async function writeFixtureResult(dir: string, options: FixtureOptions): Promise<string> {
  const { vertices, triangles, times, written, cells = true, firstId = 0n } = options
  const V = vertices.length / 2
  const N = triangles.length / 3
  if (!Number.isInteger(V) || !Number.isInteger(N) || written < 0 || written > times.length) {
    throw new Error('the fixture needs [V, 2] vertices, [N, 3] triangles and written <= times')
  }
  const element = BigUint64Array.from({ length: N }, (_, i) => firstId + BigInt(i))
  return writeStore(dir, {
    dimension: 2,
    vertices,
    cells: triangles,
    element,
    tags: [
      { name: 'tissue', cells: Uint32Array.from({ length: N }, (_, i) => i) },
      { name: 'wall', facets: edgesOfTriangle(triangles, 0) },
    ],
    times,
    written,
    cellElement: cells ? element : new BigUint64Array(),
    cellValues: cells ? (options.cellValues ?? [FIXTURE_CELL_VALUE]) : [],
    field: options.field ?? ((id, t) => fixtureField(id, t, V)),
    cellRow: (name, t) => fixtureCells(name, t, N),
    ...(options.slide ? { slide: options.slide } : {}),
    ...(options.flow ? { flow: options.flow } : {}),
    ...(options.vessels ? { vessels: options.vessels } : {}),
  })
}

/** The side of the cube of `fixtureBox3d`, um. */
export const BOX3D_SIDE = 600

/** `S` and `P` of `fixtureBox3d` at (x, y, z) um and time index `t`: linear in each. */
export function box3dField(id: string, x: number, y: number, z: number, t: number): number {
  return id === 'S' ? (x + 2 * y + 3 * z) / 1000 + t : 100 + (3 * x - y + 2 * z) / 1000 + t / 2
}

/** The cell value `protein` of `fixtureBox3d` of the tetrahedron of centroid (x, y, z) at `t`. */
export function box3dCells(x: number, y: number, z: number, t: number): number {
  return (x + y + z) / 1800 + t
}

export interface Box3dOptions {
  /** Cubes per side: `6 n^3` tetrahedra on `(n + 1)^3` vertices. */
  n: number
  /** Cubes along z instead of `n`: a slab of `6 n^2 nz` tetrahedra, `nz side / n` high. */
  nz?: number
  /** Turned about the vertical axis through the box's centre by this angle, radians. */
  turn?: number
  /** The side of the box along x and y, um (`BOX3D_SIDE`, else). */
  side?: number
  /**
   * The cubes left out, a cavity: those of indices `from[a] <= index < to[a]` on each axis `a`
   * (the cube `(i, j, k)` spans `[i, i + 1] side / n` along x, and so on).
   */
  hollow?: { from: [number, number, number]; to: [number, number, number] }
  /** The output times in s. */
  times: number[]
  /** The number of times written. */
  written: number
  /**
   * More tags of the faces, each `box3dWall` at its plane `x = i L / n` (`i` 0 to `n`; inside
   * the cube for 0 < i < n), with the others sorted by name.
   */
  walls?: { name: string; i: number }[]
  /**
   * The cell value `protein` of the tetrahedron `c` of centroid (x, y, z) at time index `t`
   * (`box3dCells`, else).
   */
  cellValue?: (c: number, x: number, y: number, z: number, t: number) => number
  /** The fields `S` and `P` at (x, y, z) um and time index `t` (`box3dField`, else). */
  field?: (id: string, x: number, y: number, z: number, t: number) => number
  /** The steady perfusion `fixtureFlow` of the box (default: none). */
  flow?: boolean
  /** The vessel trees `vessels/` (default: none). */
  vessels?: Vessels
}

/**
 * The tetrahedra of `fixtureBox3d`: the cube `[0, BOX3D_SIDE]^3` um in `n^3` cubes of 6 Kuhn
 * tetrahedra each (`nz` layers of them: a slab), the vertex `(i, j, k)` numbered
 * `i + (n + 1) (j + (n + 1) k)`, turned by `turn` about the vertical axis through the centre;
 * `[V, 3]` vertices, `[N, 4]` cells and the `[N, 3]` centroids of the cells.
 */
export function box3dMesh(
  n: number,
  nz = n,
  turn = 0,
  side = BOX3D_SIDE,
): {
  vertices: Float64Array
  cells: Uint32Array
  centroids: Float64Array
} {
  const m = n + 1
  const h = side / n
  const V = m * m * (nz + 1)
  const N = 6 * n * n * nz
  const vertices = new Float64Array(3 * V)
  const [cos, sin, c0] = [Math.cos(turn), Math.sin(turn), side / 2]
  for (let k = 0; k <= nz; k++) {
    for (let j = 0; j < m; j++) {
      for (let i = 0; i < m; i++) {
        const v = 3 * (i + m * (j + m * k))
        const [x, y] = [i * h - c0, j * h - c0]
        vertices[v] = turn === 0 ? i * h : c0 + cos * x - sin * y
        vertices[v + 1] = turn === 0 ? j * h : c0 + sin * x + cos * y
        vertices[v + 2] = k * h
      }
    }
  }
  // The six orders of the axes; an odd one gives a tetrahedron of negative volume, whose last
  // two vertices are swapped.
  const orders = [
    [0, 1, 2, false],
    [0, 2, 1, true],
    [1, 0, 2, true],
    [1, 2, 0, false],
    [2, 0, 1, false],
    [2, 1, 0, true],
  ] as const
  const step = [1, m, m * m]
  const cells = new Uint32Array(4 * N)
  const centroids = new Float64Array(3 * N)
  let c = 0
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const a = i + m * (j + m * k)
        for (const [p, q, r, odd] of orders) {
          const b = a + (step[p] ?? 0)
          const d = b + (step[q] ?? 0)
          const e = d + (step[r] ?? 0)
          cells.set(odd ? [a, b, e, d] : [a, b, d, e], 4 * c)
          for (let x = 0; x < 3; x++) {
            let sum = 0
            for (const v of [a, b, d, e]) sum += vertices[3 * v + x] ?? 0
            centroids[3 * c + x] = sum / 4
          }
          c++
        }
      }
    }
  }
  return { vertices, cells, centroids }
}

/**
 * Writes the store `<dir>/result.zarr` of a 3D result (replacing one there) and returns its
 * path: the cube `[0, BOX3D_SIDE]^3` um (`side` along x and y, `nz side / n` high) in `n^3`
 * cubes (but those of `hollow`), each 6 Kuhn tetrahedra (the paths from
 * its lowest corner to its highest along the axes in each order, of positive volume), the
 * vertex `(i, j, k)` numbered `i + (n + 1) (j + (n + 1) k)`; the fields `S` and `P` (`field`,
 * else `box3dField`, at the vertices), the cell value `protein` per tetrahedron (`box3dCells` at
 * its centroid), the tag of the tetrahedra `tissue` (all) and the tags of the faces `portal_wall`
 * (x = 0) and `central_wall` (x = BOX3D_SIDE), and the `walls` asked for. `n = 70` gives 2,058,000
 * tetrahedra.
 */
/** The tags of every store of `fixtureBox3d`, besides its `walls`. */
export const BOX3D_TAGS: readonly string[] = ['central_wall', 'portal_wall', 'tissue']

export async function fixtureBox3d(dir: string, options: Box3dOptions): Promise<string> {
  const { n, times, written, nz = n, turn = 0, side = BOX3D_SIDE, walls = [], hollow } = options
  const cellValue = options.cellValue ?? ((_c, x, y, z, t) => box3dCells(x, y, z, t))
  const fieldValue = options.field ?? box3dField
  if (!Number.isInteger(n) || n < 1 || written < 0 || written > times.length) {
    throw new Error('fixtureBox3d needs n >= 1 cubes per side and written <= times')
  }
  const box = box3dMesh(n, nz, turn, side)
  const { vertices } = box
  const { cells, centroids } = hollow ? without(box, n, hollow) : box
  const m = n + 1
  const V = m * m * (nz + 1)
  const N = cells.length / 4
  const element = BigUint64Array.from({ length: N }, (_, i) => BigInt(i))
  return writeStore(dir, {
    dimension: 3,
    vertices,
    cells,
    element,
    tags: [
      { name: 'central_wall', facets: box3dWall(n, n, nz) },
      { name: 'portal_wall', facets: box3dWall(n, 0, nz) },
      { name: 'tissue', cells: Uint32Array.from({ length: N }, (_, i) => i) },
      ...walls.map(({ name, i }) => ({ name, facets: box3dWall(n, i, nz) })),
    ].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0)),
    times,
    written,
    cellElement: element,
    cellValues: [FIXTURE_CELL_VALUE],
    field: (id, t) => {
      const out = new Float64Array(V)
      for (let v = 0; v < V; v++) {
        const [x = 0, y = 0, z = 0] = vertices.subarray(3 * v, 3 * v + 3)
        out[v] = fieldValue(id, x, y, z, t)
      }
      return out
    },
    cellRow: (_name, t) => {
      const out = new Float64Array(N)
      for (let i = 0; i < N; i++) {
        const [x = 0, y = 0, z = 0] = centroids.subarray(3 * i, 3 * i + 3)
        out[i] = cellValue(i, x, y, z, t)
      }
      return out
    },
    ...(options.flow ? { flow: fixtureFlow(3, vertices, cells) } : {}),
    ...(options.vessels ? { vessels: options.vessels } : {}),
  })
}

/**
 * The cells of `box3dMesh` (`n` cubes along x and y) and their centroids without those of the
 * cubes of `hollow` (`Box3dOptions`).
 */
function without(
  mesh: { cells: Uint32Array; centroids: Float64Array },
  n: number,
  hollow: NonNullable<Box3dOptions['hollow']>,
): { cells: Uint32Array; centroids: Float64Array } {
  const kept: number[] = []
  for (let c = 0; c < mesh.cells.length / 4; c++) {
    // six tetrahedra per cube, the cubes by i, then j, then k
    const cube = Math.floor(c / 6)
    const at = [cube % n, Math.floor(cube / n) % n, Math.floor(cube / (n * n))]
    const out = at.every((x, a) => x >= (hollow.from[a] ?? 0) && x < (hollow.to[a] ?? 0))
    if (!out) kept.push(c)
  }
  const cells = new Uint32Array(4 * kept.length)
  const centroids = new Float64Array(3 * kept.length)
  kept.forEach((c, k) => {
    cells.set(mesh.cells.subarray(4 * c, 4 * c + 4), 4 * k)
    centroids.set(mesh.centroids.subarray(3 * c, 3 * c + 3), 3 * k)
  })
  return { cells, centroids }
}

/**
 * The faces of `box3dMesh(n, nz)` in the plane x = i L / n: the two triangles of each square,
 * split along the diagonal from its lowest corner to its highest as the tetrahedra split it;
 * `[2 n nz, 3]` vertex indices, each row ascending, the rows ascending.
 */
export function box3dWall(n: number, i: number, nz = n): Uint32Array {
  const m = n + 1
  const out = new Uint32Array(6 * n * nz)
  let f = 0
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < n; j++) {
      const a = i + m * (j + m * k)
      out.set([a, a + m, a + m + m * m], 3 * f++)
      out.set([a, a + m * m, a + m + m * m], 3 * f++)
    }
  }
  return sortTriples(out)
}

/** `[k, 3]` rows each ascending, the rows ascending. */
function sortTriples(triples: Uint32Array): Uint32Array {
  const rows: [number, number, number][] = []
  for (let f = 0; f < triples.length; f += 3) {
    const row = Array.from(triples.subarray(f, f + 3)).sort((p, q) => p - q)
    rows.push([row[0] ?? 0, row[1] ?? 0, row[2] ?? 0])
  }
  rows.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2])
  return Uint32Array.from(rows.flat())
}

/** The smallest and the largest finite value of `values`, NaN without one. */
function extentOf(values: Float64Array): Float64Array {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!Number.isFinite(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return lo <= hi ? Float64Array.of(lo, hi) : Float64Array.of(NaN, NaN)
}

/** Writes `content` as the store `<dir>/result.zarr` (replacing one there); returns its path. */
async function writeStore(dir: string, content: StoreContent): Promise<string> {
  const { dimension: dim, vertices, cells, element, times, written, cellElement } = content
  const V = vertices.length / dim
  const N = cells.length / (dim + 1)
  const C = cellElement.length
  const T = times.length
  const path = join(dir, 'result.zarr')
  await rm(path, { recursive: true, force: true })
  await mkdir(path, { recursive: true })
  const root = zarr.root(new FileSystemStore(path))

  const meta: ResultMeta = {
    version: 'result/2',
    study: 'fixture.study.json',
    scene: 'fixture.scene.json',
    dimension: dim,
    refinements: 0,
    times,
    written,
    complete: written === T,
    fields: FIXTURE_FIELDS.map((id) => ({ id, units: 'mM' })),
    cell_values: [...content.cellValues],
    tags: content.tags.map((tag) => ({
      name: tag.name,
      dim: ('cells' in tag ? dim : dim - 1) as 1 | 2 | 3,
    })),
  }
  if (content.slide) meta.slide = content.slide
  // the root attributes name the groups the store has, so that a reader asks for no other
  if (content.flow) meta.flow = true
  if (content.vessels) meta.vessels = true
  const groups = ['mesh', 'mesh/tags', 'mesh/facets', 'fields', 'cells', 'extents']
  for (const group of [...groups, 'extents/fields', 'extents/cells']) {
    await zarr.create(root.resolve(group))
  }

  await whole(root, 'time', 'float64', [T], Float64Array.from(times))
  await whole(root, 'mesh/vertices', 'float64', [V, dim], vertices)
  await whole(root, 'mesh/cells', 'uint32', [N, dim + 1], cells)
  await whole(root, 'mesh/element', 'uint64', [N], element)
  for (const tag of content.tags) {
    if ('cells' in tag) {
      await whole(root, `mesh/tags/${tag.name}`, 'uint32', [tag.cells.length], tag.cells)
    } else {
      const shape = [tag.facets.length / dim, dim]
      await whole(root, `mesh/facets/${tag.name}`, 'uint32', shape, tag.facets)
    }
  }
  await whole(root, 'cells/element', 'uint64', [C], cellElement)

  for (const id of FIXTURE_FIELDS) {
    await rows(root, `fields/${id}`, T, V, written, (t) => content.field(id, t))
  }
  for (const name of content.cellValues) {
    await rows(root, `cells/${name}`, T, C, written, (t) => content.cellRow(name, t))
  }
  if (content.flow) {
    // as `slidesim run` writes it, once at the setup (docs/contracts.md)
    const { pressure, velocity } = content.flow
    await zarr.create(root.resolve('flow'))
    await whole(root, 'flow/pressure', 'float64', [pressure.length], pressure, { units: 'Pa' })
    const shape = [velocity.length / dim, dim]
    await whole(root, 'flow/velocity', 'float64', shape, velocity, { units: 'um/s' })
  }
  if (content.vessels) {
    const { start, end, radius, tree, trees, treeType = 'uint8' } = content.vessels
    // each array of its own length, so that a test can write them of different lengths
    await zarr.create(root.resolve('vessels'), { attributes: { trees } })
    await whole(root, 'vessels/start', 'float64', [start.length / 3, 3], start, { units: 'um' })
    await whole(root, 'vessels/end', 'float64', [end.length / 3, 3], end, { units: 'um' })
    await whole(root, 'vessels/radius', 'float64', [radius.length], radius, { units: 'um' })
    const typed = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array }[treeType]
    await whole(root, 'vessels/tree', treeType, [tree.length], typed.from(tree))
  }

  // The root attributes last, as `slidesim run` writes `written` after the chunks it counts.
  await zarr.create(root, { attributes: meta as unknown as Record<string, unknown> })
  return path
}

type Root = zarr.Location<FileSystemStore>

/** The array `path` in one chunk, holding `data`, with the attributes `attributes`. */
async function whole<D extends 'float64' | 'uint8' | 'uint16' | 'uint32' | 'uint64'>(
  root: Root,
  path: string,
  dtype: D,
  shape: number[],
  data: zarr.TypedArray<D>,
  attributes: Record<string, unknown> = {},
): Promise<void> {
  const array = await zarr.create(root.resolve(path), {
    shape,
    chunkShape: shape.map((n) => Math.max(n, 1)),
    dtype,
    codecs: ZSTD,
    fillValue: (dtype === 'float64' ? NaN : dtype === 'uint64' ? 0n : 0) as zarr.Scalar<D>,
    attributes,
  })
  // an array of no elements has no chunks (and zarrita cannot set one)
  if (shape.includes(0)) return
  await zarr.set(array, null, { data, shape, stride: strides(shape) })
}

/**
 * The array `path` of `[T, n]` in chunks `[1, n]`, the rows below `written` from `row`, and its
 * extents `extents/<path>` (`[T, 2]` in one chunk, NaN rows below `written`).
 */
async function rows(
  root: Root,
  path: string,
  T: number,
  n: number,
  written: number,
  row: (t: number) => Float64Array,
): Promise<void> {
  const create = (at: string, width: number, chunkRows = 1) =>
    zarr.create(root.resolve(at), {
      shape: [T, width],
      chunkShape: [chunkRows, Math.max(width, 1)],
      dtype: 'float64',
      codecs: ZSTD,
      fillValue: NaN,
    })
  const array = await create(path, n)
  const extents = await create(`extents/${path}`, 2, T)
  const table = new Float64Array(2 * T).fill(NaN)
  for (let t = 0; t < written; t++) {
    const values = row(t)
    await zarr.set(array, [t, null], { data: values, shape: [n], stride: [1] })
    table.set(extentOf(values), 2 * t)
  }
  await zarr.set(extents, null, { data: table, shape: [T, 2], stride: [2, 1] })
}

/** The row-major strides of `shape`. */
function strides(shape: number[]): number[] {
  const out = new Array<number>(shape.length).fill(1)
  for (let i = shape.length - 2; i >= 0; i--) {
    out[i] = (out[i + 1] ?? 1) * (shape[i + 1] ?? 1)
  }
  return out
}

/** The edges of triangle `i` as vertex pairs `[min, max]`, the pairs ascending. */
function edgesOfTriangle(triangles: Uint32Array, i: number): Uint32Array {
  const [a = 0, b = 0, c = 0] = triangles.subarray(3 * i, 3 * i + 3)
  const pairs = [
    [a, b],
    [b, c],
    [c, a],
  ]
    .map(([p = 0, q = 0]) => [Math.min(p, q), Math.max(p, q)] as const)
    .sort((x, y) => x[0] - y[0] || x[1] - y[1])
  return Uint32Array.from(pairs.flat())
}
