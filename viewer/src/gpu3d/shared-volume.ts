// The voxel grid of a mesh in the volume mode, shared by the renderers which draw its volume (one
// per panel): one `VolumeGrid` (volume-pass.ts) per mesh and device, made by `gridFor` for as many
// panels as are in the volume mode, so that the grid and every panel's texture on it stay within
// `VOLUME_BUDGET` (resample.ts) together. A renderer joins (`joinVolume`) when it opens the mode
// and leaves when it closes it (or goes); the panels which join or leave within one task are
// counted together. A change of their number which changes the grid (`gridFor` sizes it by the
// mesh, within the budget for the panels: a small mesh keeps its grid) makes a new one: the old
// one is destroyed first (with the textures of its panels: the memory of both is never taken at
// once), its members told so (`grid(undefined)`), then each is given the new one, on which it
// makes its texture.
import type { Mesh } from '../source/types'
import type { GpuSlicer } from '../slice/gpu-slice'
import type { Box3 } from '../slice/plane'
import { gridFor, volumeBytes, VOLUME_BUDGET, type Grid } from './resample'
import { VolumeGrid } from './volume-pass'

/** A renderer of the volume of a mesh. */
export interface VolumeMember {
  /**
   * The grid of the panels now, on which the member makes its texture; undefined when it is
   * gone, a new one under way (its textures went with it).
   */
  grid(grid: VolumeGrid | undefined): void
  /** The grid for the panels now could not be made (the GPU's memory): none until they change. */
  failed(error: unknown): void
}

interface Entry {
  device: GPUDevice
  mesh: Mesh
  slicer: GpuSlicer
  /** The GPU memory of the grid and its panels' textures. */
  budget: number
  members: Set<VolumeMember>
  /** The members given `grid`. */
  given: Set<VolumeMember>
  grid: VolumeGrid | undefined
  /** The panels `grid` is for. */
  panels: number
  /** A grid under way. */
  making: boolean
  /**
   * The grid refused for `panels` panels, not tried again until their number changes: its error,
   * and the members told of it (a member joining at that number is told at once).
   */
  refused: { panels: number; error: unknown; told: Set<VolumeMember> } | undefined
  scheduled: boolean
}

const entries = new WeakMap<GPUDevice, Map<Mesh, Entry>>()
/** The entries with members, for `volumeStats`. */
const live = new Set<Entry>()
/** The grids made so far. */
let made = 0

/**
 * `member` draws the volume of `mesh` (its tetrahedra and coordinates those of `slicer`, the
 * mesh's shared slicer) on `device`: it is given the grid shared by the panels once made, within
 * `budget` (`VOLUME_BUDGET` unless the first member, a test's, asks for less). Returns the call
 * which ends that (once).
 */
export function joinVolume(
  device: GPUDevice,
  mesh: Mesh,
  slicer: GpuSlicer,
  budget: number | undefined,
  member: VolumeMember,
): () => void {
  let meshes = entries.get(device)
  if (!meshes) entries.set(device, (meshes = new Map<Mesh, Entry>()))
  let entry = meshes.get(mesh)
  if (!entry) {
    entry = {
      device,
      mesh,
      slicer,
      budget: budget ?? VOLUME_BUDGET,
      members: new Set(),
      given: new Set(),
      grid: undefined,
      panels: 0,
      making: false,
      refused: undefined,
      scheduled: false,
    }
    meshes.set(mesh, entry)
  }
  const joined = entry
  joined.members.add(member)
  live.add(joined)
  schedule(joined)
  let left = false
  return () => {
    if (left) return
    left = true
    joined.members.delete(member)
    joined.given.delete(member)
    schedule(joined)
  }
}

/**
 * The grids of the meshes drawn now (for the tests): the voxels, the panels each is for, and
 * their GPU memory with their panels' textures; and the grids made so far.
 */
export function volumeStats(): {
  made: number
  grids: { grid: Grid; panels: number; bytes: number }[]
} {
  const grids = [...live].flatMap((entry) =>
    entry.grid
      ? [
          {
            grid: [...entry.grid.grid] as Grid,
            panels: entry.panels,
            bytes: volumeBytes(entry.grid.grid, entry.panels),
          },
        ]
      : [],
  )
  return { made, grids }
}

/** Settles `entry` once the joins and leaves of this task are in. */
function schedule(entry: Entry): void {
  if (entry.scheduled) return
  entry.scheduled = true
  queueMicrotask(() => {
    entry.scheduled = false
    void settle(entry)
  })
}

/** Gives the members the grid of their number, made anew when it changed. */
async function settle(entry: Entry): Promise<void> {
  // a grid under way settles again once made
  if (entry.making) return
  const panels = entry.members.size
  if (panels === 0) {
    entry.grid?.destroy()
    entry.grid = undefined
    entry.given.clear()
    live.delete(entry)
    entries.get(entry.device)?.delete(entry.mesh)
    return
  }
  const { grid } = entry
  const { lowest, highest, count } = entry.slicer
  const box: Box3 = { min: [...lowest], max: [...highest] }
  // the grid for the panels now, or why there is none (a budget which leaves no voxel)
  let wanted: Grid | undefined
  let none: unknown
  try {
    wanted = gridFor(box, count, entry.budget, panels)
  } catch (error) {
    none = error
  }
  // the grid made for another number of panels serves this one when it is the same (a mesh
  // which takes less than the budget)
  if (grid && !grid.gone && wanted?.every((n, a) => n === grid.grid[a])) {
    entry.panels = panels
    for (const member of entry.members) {
      if (entry.given.has(member)) continue
      entry.given.add(member)
      member.grid(grid)
    }
    return
  }
  const { refused } = entry
  if (!grid && refused?.panels === panels) {
    for (const member of entry.members) {
      if (refused.told.has(member)) continue
      refused.told.add(member)
      member.failed(refused.error)
    }
    return
  }
  // the old grid goes first, with its textures
  entry.grid = undefined
  const told = [...entry.given]
  entry.given.clear()
  grid?.destroy()
  for (const member of told) member.grid(undefined)
  entry.making = true
  try {
    if (!wanted) throw none
    entry.grid = await VolumeGrid.create(entry.device, entry.slicer, wanted)
    entry.panels = panels
    entry.refused = undefined
    made++
  } catch (error) {
    // the members of this number told (or, another number, a grid tried for it)
    entry.refused = { panels, error, told: new Set() }
  }
  entry.making = false
  await settle(entry)
}
