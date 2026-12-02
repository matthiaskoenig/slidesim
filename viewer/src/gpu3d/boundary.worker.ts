// The worker of `boundaryInWorker`: the boundary of the mesh it is sent, its arrays moved back.
import { boundaryFaces } from './boundary'

self.onmessage = (e: MessageEvent<{ vertices: Float64Array; cells: Uint32Array }>) => {
  const boundary = boundaryFaces(e.data)
  self.postMessage(boundary, { transfer: [boundary.triangles.buffer, boundary.cell.buffer] })
}
