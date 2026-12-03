// The worker of flow2d-share.ts: keeps the mesh and the perfusion it is sent first, then makes
// the geometry of each picture asked for (flow2d.ts `flowGeometry`), its arrays moved back.
import type { SlicePlane } from '../slice/plane'
import type { Flow } from '../source/types'
import { flowGeometry } from './flow2d'

/** What the worker is sent: the mesh and the perfusion once, then the pictures. */
export type FlowRequest =
  | { kind: 'mesh'; vertices: Float64Array; cells: Uint32Array; flow: Flow }
  | { kind: 'geometry'; id: number; plane: SlicePlane | undefined }

let mesh: { vertices: Float64Array; cells: Uint32Array } | undefined
let flow: Flow | undefined

self.onmessage = (e: MessageEvent<FlowRequest>) => {
  const request = e.data
  if (request.kind === 'mesh') {
    mesh = { vertices: request.vertices, cells: request.cells }
    flow = request.flow
    return
  }
  const { id, plane } = request
  try {
    if (!mesh || !flow) throw new Error('no mesh yet')
    const geometry = flowGeometry(mesh, flow, plane)
    self.postMessage(
      { id, geometry },
      {
        transfer: [
          geometry.lines.buffer,
          geometry.arrows.feet.buffer,
          geometry.arrows.extra.buffer,
          geometry.arrows.counts.buffer,
        ],
      },
    )
  } catch (error) {
    self.postMessage({ id, error: error instanceof Error ? error.message : String(error) })
  }
}
