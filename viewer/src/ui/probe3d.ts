// The probe in the 3D view: the point under the pointer, the panel it was picked in, and of a
// voxel store what it lies on (an iso-surface, a vessel's tube, or where the ray enters the
// grid). The rules of a voxel store's picks: a pick is shown at the time it was picked in only,
// and a new time drops only a point on an iso-surface, which is of its time (the grid's box and the
// tubes are the same at every time).
import type { Vec3 } from '../gpu3d/orbit'
import type { VesselHit } from '../gpu3d/tubes'
import type { VoxelPick } from '../../voxel/gpu/pick-pass'

/** The probe's point in the 3D view. */
export interface Probe3d {
  um: Vec3
  /** The panel it was picked in: the others mark it. */
  panel: string
  /** The vessel's segment it lies on, where it is on a tube. */
  vessel?: VesselHit | undefined
  /** What a voxel store's pick lies on; none in the FEM viewer. */
  surface?: VoxelPick['surface']
}

/**
 * The probe once panel `key` told `picked` (none: nothing there, or the pointer away), picked in
 * the view of time `time` while time `shown` is shown: a pick of another time (asked before the
 * time changed) leaves the probe as it was `held`; the panel picks again at the time shown. Only
 * the panel with the mouse or the panels' last tap picks, so nothing picked there clears the probe
 * whichever panel picked its point (a tap on nothing in another panel than the last tap's).
 */
export function voxelPickTold(
  held: Probe3d | undefined,
  key: string,
  picked: VoxelPick | null,
  time: number,
  shown: number,
): Probe3d | undefined {
  if (time !== shown) return held
  if (!picked) return undefined
  return {
    um: picked.um,
    panel: key,
    ...(picked.vessel ? { vessel: picked.vessel } : {}),
    surface: picked.surface,
  }
}

/** The probe `held` at a new time: none for a point on an iso-surface, else the same. */
export function probeAtNewTime(held: Probe3d | undefined): Probe3d | undefined {
  return held?.surface === 'iso' ? undefined : held
}
