// The worker of arrow-field.ts: it is sent the mesh and the velocity per cell once (`mesh`),
// answers the fastest speed (`fastest`, found once), and the feet of the arrows of each request
// (`arrows`: on a plane, or in the volume; arrows.ts), found by walking through the tetrahedra
// (tet-walk.ts, built at the first request), their arrays moved back.
import type { Box3, SlicePlane } from '../slice/plane'
import { cutFeet, maxSpeed, volumeFeet, type ArrowFeet } from './arrows'
import { TetWalker } from './tet-walk'

export type ArrowRequest =
  | { kind: 'mesh'; vertices: Float64Array; cells: Uint32Array; velocity: Float64Array }
  | { kind: 'fastest'; id: number }
  | {
      kind: 'arrows'
      id: number
      box: Box3
      /** The plane of the cut face; none: the volume. */
      plane?: SlicePlane | undefined
    }

export interface ArrowReply {
  id: number
  feet?: ArrowFeet
  fastest?: number
  error?: string
}

let mesh: { vertices: Float64Array; cells: Uint32Array; velocity: Float64Array } | undefined
let walker: TetWalker | undefined
let fastest: number | undefined

self.onmessage = (e: MessageEvent<ArrowRequest>) => {
  const message = e.data
  if (message.kind === 'mesh') {
    const { vertices, cells, velocity } = message
    mesh = { vertices, cells, velocity }
    walker = undefined
    fastest = undefined
    return
  }
  const { id } = message
  try {
    if (!mesh) throw new Error('no mesh for the arrows')
    if (message.kind === 'fastest') {
      fastest ??= maxSpeed(mesh.velocity, 3)
      const reply: ArrowReply = { id, fastest }
      self.postMessage(reply)
      return
    }
    walker ??= new TetWalker(mesh)
    const { box, plane } = message
    const feet = plane
      ? cutFeet(walker, mesh.velocity, box, plane)
      : volumeFeet(walker, mesh.velocity, box)
    const reply: ArrowReply = { id, feet }
    self.postMessage(reply, { transfer: [feet.data.buffer, feet.counts.buffer] })
  } catch (error) {
    const reply: ArrowReply = { id, error: error instanceof Error ? error.message : String(error) }
    self.postMessage(reply)
  }
}
