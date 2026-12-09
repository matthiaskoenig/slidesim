// The page of the iso-surfaces' end-to-end test (e2e/voxel-iso.spec.ts): an atlas with one page
// table on a grid of 128 x 64 x 8 voxels of 1 um (two levels), the bricks of level 0 filled from a
// linear field of the position, and an iso pass (voxel/gpu/iso-pass.ts) building the surfaces of
// some levels, its vertices read back.
import { acquireDevice } from '../../src/gpu/device'
import { Atlas, PageTable } from '../../voxel/gpu/atlas'
import { IsoPass } from '../../voxel/gpu/iso-pass'

type Vec3 = [number, number, number]
const DIMS: Vec3 = [128, 64, 8]

export interface IsoHarness {
  /** `nanFromX`: the field NaN (no tissue) from that x on, um; `capacity`: the pass's vertices. */
  init(nanFromX?: number, capacity?: number): Promise<void>
  /** Builds the surfaces of `levels` at level 0 from bricks (0 and 1, 0, 0); their vertices. */
  build(
    levels: number[],
  ): Promise<{ vertices: number[]; ms: number; made: number; truncated: boolean }>
}

declare global {
  interface Window {
    voxelIso: IsoHarness
  }
}

let device: GPUDevice | undefined
let atlas: Atlas | undefined
let table: PageTable | undefined
let pass: IsoPass | undefined

const linear = (p: Vec3) => 1 + 0.5 * p[0] + 0.25 * p[1] + 0.125 * p[2]

window.voxelIso = {
  async init(nanFromX = Infinity, capacity?: number) {
    device = await acquireDevice()
    atlas = await Atlas.create(device, 8 * 1024 ** 2)
    table = new PageTable(device, 'iso', [{ dims: DIMS }, { dims: [64, 32, 4] }], [0, 0, 0], 1)
    for (const bx of [0, 1]) {
      const data = new Float32Array(64 ** 3).fill(NaN)
      for (let z = 0; z < 64; z++)
        for (let y = 0; y < 64; y++)
          for (let x = 0; x < 64; x++) {
            const g: Vec3 = [bx * 64 + x, y, z]
            if (g[1] >= DIMS[1] || g[2] >= DIMS[2]) continue
            data[(z * 64 + y) * 64 + x] =
              g[0] + 0.5 < nanFromX ? linear([g[0] + 0.5, g[1] + 0.5, g[2] + 0.5]) : NaN
          }
      atlas.upload(table, 0, [bx, 0, 0], data, 0)
    }
    pass = new IsoPass(device, atlas, 'rgba8unorm', capacity)
  },
  async build(levels) {
    if (!device || !table || !pass) throw new Error('init first')
    const start = performance.now()
    pass.build(table, levels, 0, [
      [0, 0, 0],
      [1, 0, 0],
    ])
    const vertices = await pass.readVertices()
    const { made } = await pass.counts()
    return {
      vertices: [...vertices],
      ms: performance.now() - start,
      made,
      truncated: made > vertices.length / 4,
    }
  },
}
