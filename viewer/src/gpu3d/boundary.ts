// The boundary of a tetrahedral mesh: the faces which belong to one tetrahedron only, wound so
// that the normal points out of it. The faces are found by sorting, not by a hash map: each of
// the 4 N faces of N tetrahedra gets the key of its sorted vertices, equal keys are the two sides
// of an inner face, and what stands alone is on the boundary.
//
// The surface the 3D view draws (`surfaceOf`) is the boundary and the faces of the facet tags
// (the walls) which lie inside the mesh, with the tags of each triangle, the edges of the boundary
// and those of the walls inside, and the boundary's feature edges (its creases and borders, the
// outline the volume mode draws). The faces inside and their edges are drawn only while one of
// their tags is (renderer3d.ts). It is found on a worker (`surfaceInWorker`), once per mesh
// (shared-surface.ts).
import type { FacetTag, Mesh } from '../source/types'

export interface Boundary {
  /** `[T, 3]` vertex indices, counterclockwise seen from outside. */
  triangles: Uint32Array
  /** `[T]` the tetrahedron which owns each triangle. */
  cell: Uint32Array
}

/**
 * The facet tags a triangle of the surface knows (the bits of a u32): the first ones of the
 * mesh. The one source of the limit: surface-pass.ts gives it to shaders/surface.wgsl.
 */
export const SURFACE_TAGS = 32

/** What the 3D view draws of a mesh: its boundary, the walls inside it, their tags and edges. */
export interface Surface extends Boundary {
  /**
   * `[T, 3]`: the boundary's triangles (the first `boundary`), then each face of a facet tag
   * inside the mesh twice, wound out of each of its two tetrahedra (`cell` of each).
   */
  triangles: Uint32Array
  /** The triangles of the boundary, the first of `triangles`. */
  boundary: number
  /** `[T]` the facet tags of each triangle: bit k for `mesh.facets[k]` (`SURFACE_TAGS` of them). */
  tags: Uint32Array
  /** The edges of the boundary's triangles, each once (`Edges`). */
  edges: Edges
  /**
   * The edges of the walls inside the mesh which are none of the boundary, each once: the
   * triangles on their sides are those of the walls (the first of each wall's two, the one wound
   * out of its first tetrahedron).
   */
  innerEdges: Edges
  /**
   * Of the boundary's edges, its features: those whose two triangles meet at more than
   * `FEATURE_ANGLE` (a crease, as the box's or a prism's edges), and its borders (one triangle).
   */
  features: Edges
}

/** The angle of the faces at a feature edge of the boundary, at least: 30 degrees. */
export const FEATURE_ANGLE = Math.PI / 6

/** Edges of triangles of a `Surface`, each once. */
export interface Edges {
  /** `[E, 2]` the vertices of each edge. */
  segments: Uint32Array
  /** `[E, 2]` two triangles of the surface on its sides (the same one twice on a border). */
  faces: Uint32Array
  /**
   * `[E, 2]` um: the smaller and the larger size of the triangles on the sides of each edge
   * (4 area / perimeter, as the slicer sizes its cuts).
   */
  sizes: Float32Array
}

/** The vertices of the 4 faces of a tetrahedron `[v0 v1 v2 v3]`: face `i` lies opposite `vi`. */
const FACE_OF = [
  [1, 2, 3],
  [0, 2, 3],
  [0, 1, 3],
  [0, 1, 2],
] as const

/** The faces of the tetrahedra, `4 t + i`, sorted by the key of their vertices. */
interface Faces {
  /** The key of each face: its two lowest vertices as one number, its highest alone. */
  low: Float64Array
  high: Uint32Array
  /** The faces in the order of their keys. */
  order: Uint32Array
}

/** The two lowest vertices of `a b c` as one key and the highest, `nv` vertices. */
function faceKey(a: number, b: number, c: number, nv: number): [number, number] {
  if (a > b) [a, b] = [b, a]
  if (b > c) [b, c] = [c, b]
  if (a > b) [a, b] = [b, a]
  return [a * nv + b, c]
}

function sortedFaces(vertices: Float64Array, cells: Uint32Array): Faces {
  const n = Math.floor(cells.length / 4)
  const nv = vertices.length / 3
  if (nv * nv >= 2 ** 53) throw new Error('boundaryFaces: too many vertices to key a face')
  const low = new Float64Array(4 * n)
  const high = new Uint32Array(4 * n)
  for (let t = 0; t < n; t++) {
    for (let i = 0; i < 4; i++) {
      const [p, q, r] = FACE_OF[i] as readonly [number, number, number]
      const [l, h] = faceKey(
        cells[4 * t + p] ?? 0,
        cells[4 * t + q] ?? 0,
        cells[4 * t + r] ?? 0,
        nv,
      )
      low[4 * t + i] = l
      high[4 * t + i] = h
    }
  }
  const order = new Uint32Array(4 * n)
  for (let f = 0; f < order.length; f++) order[f] = f
  order.sort((x, y) => (low[x] ?? 0) - (low[y] ?? 0) || (high[x] ?? 0) - (high[y] ?? 0))
  return { low, high, order }
}

/** Face `f` of the tetrahedra, wound counterclockwise seen from outside its tetrahedron. */
function outward(vertices: Float64Array, cells: Uint32Array, f: number): [number, number, number] {
  const t = f >> 2
  const [p, q, r] = FACE_OF[f & 3] as readonly [number, number, number]
  const [a, b, c] = [p, q, r].map((j) => cells[4 * t + j] ?? 0) as [number, number, number]
  const d = cells[4 * t + (f & 3)] ?? 0
  // Counterclockwise from outside: the normal looks away from the opposite vertex.
  const at = (v: number, x: number) => vertices[3 * v + x] ?? 0
  const e1 = [0, 1, 2].map((x) => at(b, x) - at(a, x))
  const e2 = [0, 1, 2].map((x) => at(c, x) - at(a, x))
  const nx = (e1[1] ?? 0) * (e2[2] ?? 0) - (e1[2] ?? 0) * (e2[1] ?? 0)
  const ny = (e1[2] ?? 0) * (e2[0] ?? 0) - (e1[0] ?? 0) * (e2[2] ?? 0)
  const nz = (e1[0] ?? 0) * (e2[1] ?? 0) - (e1[1] ?? 0) * (e2[0] ?? 0)
  const inward =
    nx * (at(d, 0) - at(a, 0)) + ny * (at(d, 1) - at(a, 1)) + nz * (at(d, 2) - at(a, 2))
  return inward > 0 ? [a, c, b] : [a, b, c]
}

/** The runs of equal keys in `faces.order`: `[start, end)` of each, in order. */
function* runs(faces: Faces): Generator<[number, number]> {
  const { low, high, order } = faces
  const same = (x: number, y: number) => low[x] === low[y] && high[x] === high[y]
  for (let k = 0; k < order.length;) {
    let end = k + 1
    while (end < order.length && same(order[k] ?? 0, order[end] ?? 0)) end++
    yield [k, end]
    k = end
  }
}

export function boundaryFaces(mesh: Pick<Mesh, 'vertices' | 'cells'>): Boundary {
  const { vertices, cells } = mesh
  const faces = sortedFaces(vertices, cells)
  const triangles = new Uint32Array(faces.order.length * 3)
  const cell = new Uint32Array(faces.order.length)
  let count = 0
  for (const [start, end] of runs(faces)) {
    if (end - start !== 1) continue
    const f = faces.order[start] ?? 0
    triangles.set(outward(vertices, cells, f), 3 * count)
    cell[count] = f >> 2
    count++
  }
  return { triangles: triangles.slice(0, 3 * count), cell: cell.slice(0, count) }
}

/**
 * The surface of the 3D view: the boundary (`boundaryFaces`), the faces of the facet tags inside
 * the mesh (a facet which is no face of a tetrahedron is left out), the tags of each triangle and
 * the edges of the boundary.
 */
export function surfaceOf(
  mesh: Pick<Mesh, 'vertices' | 'cells'> & { facets: readonly Pick<FacetTag, 'vertices'>[] },
): Surface {
  const { vertices, cells } = mesh
  const nv = vertices.length / 3
  const faces = sortedFaces(vertices, cells)
  const { low, high, order } = faces
  // the runs of the faces, by the position of their first face in `order`
  const runEnd = new Uint32Array(order.length)
  /** The triangle of the surface of each run: the boundary first, the inner walls after. */
  const runTriangle = new Int32Array(order.length).fill(-1)
  let boundary = 0
  for (const [start, end] of runs(faces)) {
    runEnd[start] = end
    if (end - start === 1) runTriangle[start] = boundary++
  }
  /** The run of the face of key `(l, h)`, or -1: the first of the faces of that key. */
  const find = (l: number, h: number): number => {
    let lo = 0
    let hi = order.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      const f = order[mid] ?? 0
      if ((low[f] ?? 0) < l || ((low[f] ?? 0) === l && (high[f] ?? 0) < h)) lo = mid + 1
      else hi = mid
    }
    const f = order[lo] ?? 0
    return lo < order.length && low[f] === l && high[f] === h ? lo : -1
  }
  // the tags of the faces: of the boundary's triangles, and of the inner faces (in their order)
  const boundaryTags = new Uint32Array(boundary)
  const inner: number[] = []
  const innerTags: number[] = []
  const tags = Math.min(mesh.facets.length, SURFACE_TAGS)
  for (let k = 0; k < tags; k++) {
    const triples = mesh.facets[k]?.vertices ?? new Uint32Array()
    const bit = 2 ** k
    for (let q = 0; q + 2 < triples.length; q += 3) {
      const [l, h] = faceKey(triples[q] ?? 0, triples[q + 1] ?? 0, triples[q + 2] ?? 0, nv)
      const run = find(l, h)
      if (run < 0) continue
      let triangle = runTriangle[run] ?? -1
      if (triangle < 0) {
        // inside the mesh: a triangle of its own, after the boundary
        triangle = boundary + inner.length
        runTriangle[run] = triangle
        inner.push(run)
        innerTags.push(0)
      }
      if (triangle < boundary) boundaryTags[triangle] = (boundaryTags[triangle] ?? 0) | bit
      else innerTags[triangle - boundary] = (innerTags[triangle - boundary] ?? 0) | bit
    }
  }
  const T = boundary + 2 * inner.length
  const triangles = new Uint32Array(3 * T)
  const cell = new Uint32Array(T)
  const triangleTags = new Uint32Array(T)
  let count = 0
  for (const [start, end] of runs(faces)) {
    if (end - start !== 1) continue
    const f = order[start] ?? 0
    triangles.set(outward(vertices, cells, f), 3 * count)
    cell[count] = f >> 2
    triangleTags[count] = boundaryTags[count] ?? 0
    count++
  }
  inner.forEach((run, k) => {
    // seen from either side: wound out of each of its tetrahedra, coloured by that one
    for (const side of [0, 1]) {
      const f = order[run + Math.min(side, (runEnd[run] ?? 0) - run - 1)] ?? 0
      triangles.set(outward(vertices, cells, f), 3 * count)
      cell[count] = f >> 2
      triangleTags[count] = innerTags[k] ?? 0
      count++
    }
  })
  const edges = edgesOf(vertices, triangles.subarray(0, 3 * boundary))
  // the walls inside: one of the two triangles of each face, those after the boundary in turns
  const walls = new Uint32Array(3 * inner.length)
  for (let k = 0; k < inner.length; k++) {
    walls.set(triangles.subarray(3 * (boundary + 2 * k), 3 * (boundary + 2 * k) + 3), 3 * k)
  }
  return {
    triangles,
    cell,
    tags: triangleTags,
    boundary,
    edges,
    innerEdges: edgesOf(vertices, walls, edges.segments, (t) => boundary + 2 * t),
    features: featuresOf(vertices, triangles, edges),
  }
}

/** The unit normal of triangle `t` of `triangles` (none: a degenerate one, zero). */
function normalOf(vertices: Float64Array, triangles: Uint32Array, t: number): number[] {
  const p = [0, 1, 2].map((k) => {
    const v = triangles[3 * t + k] ?? 0
    return [vertices[3 * v] ?? 0, vertices[3 * v + 1] ?? 0, vertices[3 * v + 2] ?? 0]
  }) as [number[], number[], number[]]
  const d = (a: number[], b: number[]) => [0, 1, 2].map((x) => (b[x] ?? 0) - (a[x] ?? 0))
  const [u, w] = [d(p[0], p[1]), d(p[0], p[2])]
  const n = [
    (u[1] ?? 0) * (w[2] ?? 0) - (u[2] ?? 0) * (w[1] ?? 0),
    (u[2] ?? 0) * (w[0] ?? 0) - (u[0] ?? 0) * (w[2] ?? 0),
    (u[0] ?? 0) * (w[1] ?? 0) - (u[1] ?? 0) * (w[0] ?? 0),
  ]
  const length = Math.hypot(...n)
  return length > 0 ? n.map((c) => c / length) : [0, 0, 0]
}

/**
 * The feature edges among `edges` of the boundary's `triangles` (wound outward): the borders,
 * and those whose two triangles' normals differ by more than `FEATURE_ANGLE`.
 */
export function featuresOf(vertices: Float64Array, triangles: Uint32Array, edges: Edges): Edges {
  const cos = Math.cos(FEATURE_ANGLE)
  const kept: number[] = []
  for (let e = 0; e < edges.faces.length / 2; e++) {
    const [a, b] = [edges.faces[2 * e] ?? 0, edges.faces[2 * e + 1] ?? 0]
    if (a !== b) {
      const [n, m] = [normalOf(vertices, triangles, a), normalOf(vertices, triangles, b)]
      const dot = (n[0] ?? 0) * (m[0] ?? 0) + (n[1] ?? 0) * (m[1] ?? 0) + (n[2] ?? 0) * (m[2] ?? 0)
      if (dot >= cos) continue
    }
    kept.push(e)
  }
  const pick = <T extends Uint32Array | Float32Array>(from: T, make: (n: number) => T): T => {
    const out = make(2 * kept.length)
    kept.forEach((e, k) => {
      out[2 * k] = from[2 * e] ?? 0
      out[2 * k + 1] = from[2 * e + 1] ?? 0
    })
    return out
  }
  return {
    segments: pick(edges.segments, (n) => new Uint32Array(n)),
    faces: pick(edges.faces, (n) => new Uint32Array(n)),
    sizes: pick(edges.sizes, (n) => new Float32Array(n)),
  }
}

/** The size of triangle `t` of `triangles`, um: 4 area / perimeter. */
function sizeOf(vertices: Float64Array, triangles: Uint32Array, t: number): number {
  const p = [0, 1, 2].map((k) => {
    const v = triangles[3 * t + k] ?? 0
    return [vertices[3 * v] ?? 0, vertices[3 * v + 1] ?? 0, vertices[3 * v + 2] ?? 0]
  }) as [number[], number[], number[]]
  const d = (a: number[], b: number[]) => [0, 1, 2].map((x) => (b[x] ?? 0) - (a[x] ?? 0))
  const [u, w] = [d(p[0], p[1]), d(p[0], p[2])]
  const cross = [
    (u[1] ?? 0) * (w[2] ?? 0) - (u[2] ?? 0) * (w[1] ?? 0),
    (u[2] ?? 0) * (w[0] ?? 0) - (u[0] ?? 0) * (w[2] ?? 0),
    (u[0] ?? 0) * (w[1] ?? 0) - (u[1] ?? 0) * (w[0] ?? 0),
  ]
  const area = Math.hypot(...cross) / 2
  const perimeter = Math.hypot(...u) + Math.hypot(...w) + Math.hypot(...d(p[1], p[2]))
  return perimeter > 0 ? (4 * area) / perimeter : 0
}

/**
 * The edges of `triangles`, each once, with two triangles on their sides and their sizes; but
 * those of `except` (`[E, 2]` vertex pairs). The triangles are numbered by `triangle` of their
 * index in `triangles`.
 */
function edgesOf(
  vertices: Float64Array,
  triangles: Uint32Array,
  except: Uint32Array = new Uint32Array(),
  triangle: (t: number) => number = (t) => t,
): Edges {
  const nv = vertices.length / 3
  const skip = new Set<number>()
  for (let e = 0; e + 1 < except.length; e += 2) {
    const [a, b] = [except[e] ?? 0, except[e + 1] ?? 0]
    skip.add(Math.min(a, b) * nv + Math.max(a, b))
  }
  const T = triangles.length / 3
  const keys = new Float64Array(3 * T)
  for (let t = 0; t < T; t++) {
    for (let k = 0; k < 3; k++) {
      const a = triangles[3 * t + k] ?? 0
      const b = triangles[3 * t + ((k + 1) % 3)] ?? 0
      keys[3 * t + k] = Math.min(a, b) * nv + Math.max(a, b)
    }
  }
  const order = new Uint32Array(3 * T)
  for (let s = 0; s < order.length; s++) order[s] = s
  order.sort((x, y) => (keys[x] ?? 0) - (keys[y] ?? 0))
  const sizes = new Float64Array(T)
  for (let t = 0; t < T; t++) sizes[t] = sizeOf(vertices, triangles, t)
  const segments: number[] = []
  const faces: number[] = []
  const sizes32: number[] = []
  for (let k = 0; k < order.length;) {
    const key = keys[order[k] ?? 0] ?? 0
    let end = k + 1
    while (end < order.length && keys[order[end] ?? 0] === key) end++
    if (skip.has(key)) {
      k = end
      continue
    }
    const first = Math.floor((order[k] ?? 0) / 3)
    const second = Math.floor((order[Math.min(k + 1, end - 1)] ?? 0) / 3)
    let small = Infinity
    let large = 0
    for (let s = k; s < end; s++) {
      const size = sizes[Math.floor((order[s] ?? 0) / 3)] ?? 0
      small = Math.min(small, size)
      large = Math.max(large, size)
    }
    const b = key % nv
    segments.push((key - b) / nv, b)
    faces.push(triangle(first), triangle(second))
    sizes32.push(small, large)
    k = end
  }
  return {
    segments: Uint32Array.from(segments),
    faces: Uint32Array.from(faces),
    sizes: Float32Array.from(sizes32),
  }
}

/**
 * `surfaceOf` on a worker; the mesh's arrays are copied, not moved. An abort of `signal` ends
 * the worker and rejects with its reason; so does a reply which cannot be read, with an error.
 */
export function surfaceInWorker(mesh: Mesh, signal?: AbortSignal): Promise<Surface> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason as Error)
      return
    }
    const worker = new Worker(new URL('./boundary.worker.ts', import.meta.url), { type: 'module' })
    const abort = () => {
      worker.terminate()
      reject(signal?.reason as Error)
    }
    signal?.addEventListener('abort', abort, { once: true })
    const end = () => {
      signal?.removeEventListener('abort', abort)
      worker.terminate()
    }
    worker.onmessage = (e: MessageEvent<Surface>) => {
      end()
      resolve(e.data)
    }
    worker.onerror = (e) => {
      end()
      reject(new Error(e.message || 'surface worker failed'))
    }
    worker.onmessageerror = () => {
      end()
      reject(new Error('surface worker: its reply cannot be read'))
    }
    const vertices = mesh.vertices.slice()
    const cells = mesh.cells.slice()
    const facets = mesh.facets.map((tag) => ({ vertices: tag.vertices.slice() }))
    worker.postMessage({ vertices, cells, facets }, [
      vertices.buffer,
      cells.buffer,
      ...facets.map((f) => f.vertices.buffer),
    ])
  })
}
