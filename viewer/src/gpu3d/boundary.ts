// The boundary of a tetrahedral mesh: the faces which belong to one tetrahedron only, wound so
// that the normal points out of it. The faces are found by sorting, not by a hash map: each of
// the 4 N faces of N tetrahedra gets the key of its sorted vertices, equal keys are the two sides
// of an inner face, and what stands alone is on the boundary.
import type { Mesh } from '../source/types'

export interface Boundary {
  /** `[T, 3]` vertex indices, counterclockwise seen from outside. */
  triangles: Uint32Array
  /** `[T]` the tetrahedron which owns each triangle. */
  cell: Uint32Array
}

/** The vertices of the 4 faces of a tetrahedron `[v0 v1 v2 v3]`: face `i` lies opposite `vi`. */
const FACE_OF = [
  [1, 2, 3],
  [0, 2, 3],
  [0, 1, 3],
  [0, 1, 2],
] as const

export function boundaryFaces(mesh: Pick<Mesh, 'vertices' | 'cells'>): Boundary {
  const { vertices, cells } = mesh
  const n = Math.floor(cells.length / 4)
  const nv = vertices.length / 3
  if (nv * nv >= 2 ** 53) throw new Error('boundaryFaces: too many vertices to key a face')
  // The key of face f = 4 t + i: its two lowest vertices as one number, its highest alone.
  const low = new Float64Array(4 * n)
  const high = new Uint32Array(4 * n)
  for (let t = 0; t < n; t++) {
    for (let i = 0; i < 4; i++) {
      const [p, q, r] = FACE_OF[i] as readonly [number, number, number]
      let a = cells[4 * t + p] ?? 0
      let b = cells[4 * t + q] ?? 0
      let c = cells[4 * t + r] ?? 0
      if (a > b) [a, b] = [b, a]
      if (b > c) [b, c] = [c, b]
      if (a > b) [a, b] = [b, a]
      low[4 * t + i] = a * nv + b
      high[4 * t + i] = c
    }
  }
  const order = new Uint32Array(4 * n)
  for (let f = 0; f < order.length; f++) order[f] = f
  order.sort((x, y) => (low[x] ?? 0) - (low[y] ?? 0) || (high[x] ?? 0) - (high[y] ?? 0))

  const same = (x: number, y: number) => low[x] === low[y] && high[x] === high[y]
  const triangles = new Uint32Array(order.length * 3)
  const cell = new Uint32Array(order.length)
  let count = 0
  for (let k = 0; k < order.length;) {
    let end = k + 1
    while (end < order.length && same(order[k] ?? 0, order[end] ?? 0)) end++
    if (end - k === 1) {
      const f = order[k] ?? 0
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
      triangles.set(inward > 0 ? [a, c, b] : [a, b, c], 3 * count)
      cell[count] = t
      count++
    }
    k = end
  }
  return { triangles: triangles.slice(0, 3 * count), cell: cell.slice(0, count) }
}

/** The faces of the facet tag `name` of a 3D mesh, `[T, 3]` vertex indices. */
export function facetTriangles(mesh: Mesh, name: string): Uint32Array {
  const tag = mesh.facets.find((f) => f.name === name)
  if (!tag) throw new Error(`facetTriangles: the mesh has no facet tag ${name}`)
  if (mesh.dimension !== 3) throw new Error('facetTriangles: the mesh is not 3D')
  return tag.vertices.slice()
}

/** `boundaryFaces` on a worker; the mesh's arrays are copied, not moved. */
export function boundaryInWorker(mesh: Mesh): Promise<Boundary> {
  const worker = new Worker(new URL('./boundary.worker.ts', import.meta.url), { type: 'module' })
  return new Promise((resolve, reject) => {
    worker.onmessage = (e: MessageEvent<Boundary>) => {
      worker.terminate()
      resolve(e.data)
    }
    worker.onerror = (e) => {
      worker.terminate()
      reject(new Error(e.message || 'boundary worker failed'))
    }
    const vertices = mesh.vertices.slice()
    const cells = mesh.cells.slice()
    worker.postMessage({ vertices, cells }, [vertices.buffer, cells.buffer])
  })
}
