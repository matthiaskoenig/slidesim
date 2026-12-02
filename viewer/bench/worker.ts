// The CPU slicer of the benchmark (candidates A and C) in a Web Worker: it keeps a copy of the
// tetrahedra and the facet tags, and answers each plane with the slice (src/slice/slice.ts) and
// the cut of the facets, its arrays transferred.
import { planeAxes, sliceTets, type Slice } from '../src/slice/slice'

export interface MeshMessage {
  kind: 'mesh'
  vertices: Float64Array
  cells: Uint32Array
  facets: { name: string; vertices: Uint32Array }[]
}

export interface SliceMessage {
  kind: 'slice'
  id: number
  axis: 0 | 1 | 2
  position: number
}

export interface SliceReply {
  kind: 'slice'
  id: number
  slice: Slice
  /** Per facet tag, `[s, 4]` the segments of its cut in the plane, um. */
  outlines: { name: string; segments: Float64Array }[]
  /** The time of the slice in the worker, ms. */
  ms: number
}

let mesh: MeshMessage | undefined

/**
 * The cut of the facets `triples` (`[k, 3]`) by the plane, by the rule of `sliceTets`: a segment
 * between the points of the two edges from below to above.
 */
function cutFacets(
  vertices: Float64Array,
  triples: Uint32Array,
  axis: 0 | 1 | 2,
  position: number,
): Float64Array {
  const [u, w] = planeAxes(axis)
  const out: number[] = []
  const point = (a: number, b: number, da: number, db: number): [number, number] => {
    const s = db === 0 ? 1 : da / (da - db)
    const au = vertices[3 * a + u] ?? 0
    const aw = vertices[3 * a + w] ?? 0
    return [au + s * ((vertices[3 * b + u] ?? 0) - au), aw + s * ((vertices[3 * b + w] ?? 0) - aw)]
  }
  for (let f = 0; f < triples.length; f += 3) {
    const v = [triples[f] ?? 0, triples[f + 1] ?? 0, triples[f + 2] ?? 0]
    const d = v.map((x) => (vertices[3 * x + axis] ?? 0) - position)
    const below = d.map((x) => x < 0)
    const count = below.filter(Boolean).length
    if (count === 0 || count === 3) continue
    const lone = below.findIndex((b) => b === (count === 1))
    const [o1 = 0, o2 = 0] = [0, 1, 2].filter((k) => k !== lone)
    const ends = [o1, o2].map((o) => {
      const [a, b] = count === 1 ? [lone, o] : [o, lone]
      return point(v[a] ?? 0, v[b] ?? 0, d[a] ?? 0, d[b] ?? 0)
    })
    const [p, q] = ends
    if (!p || !q || (p[0] === q[0] && p[1] === q[1])) continue
    out.push(...p, ...q)
  }
  return Float64Array.from(out)
}

self.onmessage = (event: MessageEvent<MeshMessage | SliceMessage>) => {
  const message = event.data
  if (message.kind === 'mesh') {
    mesh = message
    self.postMessage({ kind: 'ready' })
    return
  }
  if (!mesh) throw new Error('the worker has no mesh')
  const start = performance.now()
  const slice = sliceTets(mesh.vertices, mesh.cells, message.axis, message.position)
  const outlines = mesh.facets.map(({ name, vertices: triples }) => ({
    name,
    segments: cutFacets(
      mesh?.vertices ?? new Float64Array(),
      triples,
      message.axis,
      message.position,
    ),
  }))
  const reply: SliceReply = {
    kind: 'slice',
    id: message.id,
    slice,
    outlines,
    ms: performance.now() - start,
  }
  const transfer = [
    slice.points.buffer,
    slice.triangles.buffer,
    slice.edge.buffer,
    slice.t.buffer,
    slice.tet.buffer,
    ...outlines.map((o) => o.segments.buffer),
  ]
  self.postMessage(reply, { transfer })
}
