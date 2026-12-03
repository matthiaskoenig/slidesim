// The worker of average.ts: `vertexTableInWorker`, the table of the GPU's average of the mesh it
// is sent (`table`, its arrays moved back, the worker then ended); and `AverageExtents`, which
// sends its mesh once (`mesh`: kept with the volumes of its tetrahedra) and then cell values
// (`extent`), each answered by the span of their average at the vertices.
import { tetVolumes, vertexAverage, vertexTable, type VertexTable } from './average'

type Message =
  | { kind: 'table'; vertices: Float64Array; cells: Uint32Array }
  | { kind: 'mesh'; vertices: Float64Array; cells: Uint32Array }
  | { kind: 'extent'; id: number; values: Float64Array }

/** The mesh of the requests of spans, and the volumes of its tetrahedra. */
let mesh: { vertices: Float64Array; cells: Uint32Array; volumes: Float64Array } | undefined

self.onmessage = (e: MessageEvent<Message>) => {
  const message = e.data
  if (message.kind === 'table') {
    const table: VertexTable = vertexTable(message)
    self.postMessage(table, {
      transfer: [table.offsets.buffer, table.tets.buffer, table.volumes.buffer],
    })
  } else if (message.kind === 'mesh') {
    const { vertices, cells } = message
    mesh = { vertices, cells, volumes: tetVolumes({ vertices, cells }) }
  } else {
    const { id, values } = message
    try {
      if (!mesh) throw new Error('no mesh for the average')
      let [lo, hi] = [Infinity, -Infinity]
      for (const v of vertexAverage(mesh, values, mesh.volumes)) {
        if (!Number.isFinite(v)) continue
        if (v < lo) lo = v
        if (v > hi) hi = v
      }
      self.postMessage({ id, extent: lo <= hi ? [lo, hi] : undefined })
    } catch (error) {
      self.postMessage({ id, error: error instanceof Error ? error.message : String(error) })
    }
  }
}
