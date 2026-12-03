// The worker of `vertexTableInWorker`: the table of the GPU's average of the mesh it is sent, its
// arrays moved back.
import { vertexTable, type VertexTable } from './average'

self.onmessage = (e: MessageEvent<{ vertices: Float64Array; cells: Uint32Array }>) => {
  const table: VertexTable = vertexTable(e.data)
  self.postMessage(table, {
    transfer: [table.offsets.buffer, table.tets.buffer, table.volumes.buffer],
  })
}
