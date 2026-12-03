// The steady perfusion at a point of the mesh, for the probe: the pressure interpolated in the
// cell (P1, as a field), the velocity that of the cell (the cell mean the run writes), its speed.
import type { Flow } from '../source/types'
import { interpolate, type Hit } from './locate'

/** The perfusion at a point. */
export interface FlowAt {
  /** Pa */
  pressure: number
  /** The velocity's components, x, y (and z in 3D), um/s. */
  velocity: number[]
  /** Its magnitude, um/s. */
  speed: number
}

/** The perfusion `flow` of a mesh of `dimension` at `hit`; undefined off its cells. */
export function flowAt(flow: Flow, dimension: 2 | 3, hit: Hit): FlowAt | undefined {
  const at = dimension * hit.cell
  if (at < 0 || at + dimension > flow.velocity.length) return undefined
  const velocity = Array.from(flow.velocity.subarray(at, at + dimension))
  return {
    pressure: interpolate(hit, flow.pressure),
    velocity,
    speed: Math.hypot(...velocity),
  }
}
