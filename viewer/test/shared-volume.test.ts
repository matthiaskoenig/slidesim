// The grid of a mesh's volume shared by its panels (shared-volume.ts): one grid for the panels in
// the volume mode, made for their number, made anew when it changes the grid (the old one first
// destroyed; a small mesh keeps its grid), and gone with the last. The grid itself (volume-pass.ts) needs a GPU: here a stand-in which
// records what it was made for.
import { describe, expect, it, vi } from 'vitest'
import type { GpuSlicer } from '../src/slice/gpu-slice'
import type { Box3 } from '../src/slice/plane'
import type { Mesh } from '../src/source/types'

interface Made {
  grid: [number, number, number]
  gone: boolean
  destroy(): void
}

const made: Made[] = []
let refuse = false
/** The grids asked for, made or refused. */
let tries = 0

vi.mock('../src/gpu3d/volume-pass', () => ({
  VolumeGrid: {
    create: (_device: GPUDevice, _slicer: GpuSlicer, grid: [number, number, number]) => {
      tries++
      if (refuse) return Promise.reject(new Error('not enough GPU memory'))
      const grid1: Made = {
        grid,
        gone: false,
        destroy() {
          this.gone = true
        },
      }
      made.push(grid1)
      return Promise.resolve(grid1)
    },
  },
}))

const { joinVolume, volumeStats } = await import('../src/gpu3d/shared-volume')
type VolumeMember = import('../src/gpu3d/shared-volume').VolumeMember
const { gridFor, VOLUME_BUDGET } = await import('../src/gpu3d/resample')

const BOX: Box3 = { min: [0, 0, 0], max: [600, 600, 600] }
/** A mesh of the box which takes the whole budget: a grid for each number of panels. */
const LARGE = 2_058_000
/** The slicer of a mesh of `count` tetrahedra over the box. */
const slicerOf = (count: number) =>
  ({ lowest: [0, 0, 0], highest: [600, 600, 600], count }) as unknown as GpuSlicer
const slicer = slicerOf(LARGE)
/** The same box of 3,072 tetrahedra: one grid of the floor's for any number of panels. */
const small = slicerOf(3072)
const device = {} as GPUDevice

/** A member which records the grids it is given (undefined: gone) and the errors it is told. */
function member(): { told: (Made | undefined)[]; errors: unknown[]; is: VolumeMember } {
  const told: (Made | undefined)[] = []
  const errors: unknown[] = []
  return {
    told,
    errors,
    is: {
      grid: (g) => told.push(g as unknown as Made | undefined),
      failed: (e) => errors.push(e),
    },
  }
}

/** Lets the microtasks and the grids' promises run. */
const settled = () => new Promise((done) => setTimeout(done, 0))

describe('the grid of a mesh shared by its panels', () => {
  it('panels joining in one task share one grid made for their number', async () => {
    made.length = 0
    const mesh = {} as Mesh
    const [a, b] = [member(), member()]
    const leaveA = joinVolume(device, mesh, slicer, undefined, a.is)
    const leaveB = joinVolume(device, mesh, slicer, undefined, b.is)
    await settled()
    expect(made.map((m) => m.grid)).toEqual([gridFor(BOX, LARGE, VOLUME_BUDGET, 2)])
    expect(a.told).toEqual([made[0]])
    expect(b.told).toEqual([made[0]])
    expect(volumeStats().grids).toContainEqual(expect.objectContaining({ panels: 2 }))
    // one leaves: the old grid destroyed first, the other told, then given one for itself
    leaveB()
    await settled()
    expect(made[0]?.gone).toBe(true)
    expect(made.map((m) => m.grid)).toEqual([
      gridFor(BOX, LARGE, VOLUME_BUDGET, 2),
      gridFor(BOX, LARGE, VOLUME_BUDGET, 1),
    ])
    expect(a.told).toEqual([made[0], undefined, made[1]])
    expect(b.told).toEqual([made[0]])
    // a leave twice is one
    leaveB()
    await settled()
    expect(made).toHaveLength(2)
    // the last gone: its grid too
    leaveA()
    await settled()
    expect(made[1]?.gone).toBe(true)
    expect(volumeStats().grids).toEqual([])
  })

  it('a small mesh keeps its grid when the panels change', async () => {
    made.length = 0
    const mesh = {} as Mesh
    const [a, b] = [member(), member()]
    const leaveA = joinVolume(device, mesh, small, undefined, a.is)
    await settled()
    expect(made.map((m) => m.grid)).toEqual([[128, 128, 128]])
    // a second panel: the same grid serves both, given to it, nothing made or destroyed
    const leaveB = joinVolume(device, mesh, small, undefined, b.is)
    await settled()
    expect(made).toHaveLength(1)
    expect(made[0]?.gone).toBe(false)
    expect(a.told).toEqual([made[0]])
    expect(b.told).toEqual([made[0]])
    expect(volumeStats().grids).toContainEqual(expect.objectContaining({ panels: 2 }))
    // and back to one
    leaveB()
    await settled()
    expect(made).toHaveLength(1)
    expect(a.told).toEqual([made[0]])
    expect(volumeStats().grids).toContainEqual(expect.objectContaining({ panels: 1 }))
    leaveA()
    await settled()
    expect(made[0]?.gone).toBe(true)
  })

  it('a join and a leave within one task keep the grid', async () => {
    made.length = 0
    const mesh = {} as Mesh
    const a = member()
    const leaveA = joinVolume(device, mesh, slicer, undefined, a.is)
    await settled()
    const b = member()
    joinVolume(device, mesh, slicer, undefined, b.is)()
    await settled()
    expect(made).toHaveLength(1)
    expect(a.told).toEqual([made[0]])
    expect(b.told).toEqual([])
    leaveA()
    await settled()
  })

  it('a grid refused is told, and not asked for again until the panels change', async () => {
    made.length = 0
    refuse = true
    const mesh = {} as Mesh
    const a = member()
    const leaveA = joinVolume(device, mesh, slicer, undefined, a.is)
    await settled()
    expect(a.errors).toHaveLength(1)
    expect(a.told).toEqual([])
    refuse = false
    const b = member()
    const leaveB = joinVolume(device, mesh, slicer, undefined, b.is)
    await settled()
    expect(made.map((m) => m.grid)).toEqual([gridFor(BOX, LARGE, VOLUME_BUDGET, 2)])
    expect(a.told).toEqual([made[0]])
    leaveA()
    leaveB()
    await settled()
  })

  it('a panel joining at the number of a refused grid is told at once', async () => {
    made.length = 0
    refuse = true
    const mesh = {} as Mesh
    const a = member()
    const leaveA = joinVolume(device, mesh, slicer, undefined, a.is)
    await settled()
    expect(a.errors).toHaveLength(1)
    const before = tries
    // one leaves, another joins: as many panels as were refused, not tried again
    leaveA()
    const b = member()
    const leaveB = joinVolume(device, mesh, slicer, undefined, b.is)
    await settled()
    expect(tries).toBe(before)
    expect(b.errors).toHaveLength(1)
    expect(b.told).toEqual([])
    refuse = false
    leaveB()
    await settled()
  })
})
