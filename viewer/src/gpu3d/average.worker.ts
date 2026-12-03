// The worker of `vertexTableInWorker` and `averageExtentInWorker`: the table of the GPU's average
// of the mesh it is sent (its arrays moved back), or the span of the average of the cell values it
// is sent.
import { vertexAverage, vertexTable, type VertexTable } from './average'

self.onmessage = (
  e: MessageEvent<{ vertices: Float64Array; cells: Uint32Array; values?: Float64Array }>,
) => {
  const { vertices, cells, values } = e.data
  if (values) {
    let [lo, hi] = [Infinity, -Infinity]
    for (const v of vertexAverage({ vertices, cells }, values)) {
      if (!Number.isFinite(v)) continue
      if (v < lo) lo = v
      if (v > hi) hi = v
    }
    self.postMessage(lo <= hi ? [lo, hi] : undefined)
    return
  }
  const table: VertexTable = vertexTable({ vertices, cells })
  self.postMessage(table, {
    transfer: [table.offsets.buffer, table.tets.buffer, table.volumes.buffer],
  })
}
