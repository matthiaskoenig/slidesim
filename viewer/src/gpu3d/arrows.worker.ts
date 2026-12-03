// The worker of arrow-field.ts: it is sent the mesh and the velocity per cell once (`mesh`), finds
// the tetrahedra of the feet by a locator built at the first request (slice/locate3d.ts), and
// answers each request (`cut` of a plane, `volume`) with its arrows (arrows.ts), moved back.
import type { Box3, SlicePlane } from '../slice/plane'
import { TetLocator } from '../slice/locate3d'
import { cutArrows, volumeArrows, type Arrows, type ArrowScale } from './arrows'

export type ArrowRequest =
  | { kind: 'mesh'; vertices: Float64Array; cells: Uint32Array; velocity: Float64Array }
  | {
      kind: 'arrows'
      id: number
      box: Box3
      scale: ArrowScale
      /** The plane of the cut face; none: the volume. */
      plane?: SlicePlane | undefined
    }

export interface ArrowReply {
  id: number
  arrows?: Arrows
  error?: string
}

let mesh: { vertices: Float64Array; cells: Uint32Array; velocity: Float64Array } | undefined
let locator: TetLocator | undefined

self.onmessage = (e: MessageEvent<ArrowRequest>) => {
  const message = e.data
  if (message.kind === 'mesh') {
    const { vertices, cells, velocity } = message
    mesh = { vertices, cells, velocity }
    locator = undefined
    return
  }
  const { id, box, scale, plane } = message
  try {
    if (!mesh) throw new Error('no mesh for the arrows')
    locator ??= new TetLocator(mesh)
    const at = locator
    const locate = (p: readonly [number, number, number]) => at.find(p)?.tet
    const arrows = plane
      ? cutArrows(locate, mesh.velocity, box, plane, scale)
      : volumeArrows(locate, mesh.velocity, box, scale)
    const reply: ArrowReply = { id, arrows }
    self.postMessage(reply, { transfer: [arrows.data.buffer] })
  } catch (error) {
    const reply: ArrowReply = { id, error: error instanceof Error ? error.message : String(error) }
    self.postMessage(reply)
  }
}
