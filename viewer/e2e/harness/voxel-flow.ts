// The page of the flow's end-to-end test (e2e/voxel-flow.spec.ts): an atlas with the three page
// tables of a velocity (x, y, z) on a grid of 128 x 64 x 8 voxels of 1 um (two levels), the bricks
// of level 0 holding a uniform velocity; flow lines (voxel/gpu/flowlines.ts) traced from seeds and
// arrows (voxel/gpu/arrows.ts) on a plane, read back.
import { acquireDevice } from '../../src/gpu/device'
import { Atlas, PageTable } from '../../voxel/gpu/atlas'
import { Arrows } from '../../voxel/gpu/arrows'
import { FlowLines, type VelocityTables } from '../../voxel/gpu/flowlines'

type Vec3 = [number, number, number]
const DIMS: Vec3 = [128, 64, 8]

export interface FlowHarness {
  /** `nanFromX`: the velocity NaN (no tissue) from that x on, um. */
  init(velocity: Vec3, nanFromX?: number): Promise<void>
  /** The segments of the lines through `seeds`: x, y, z, speed per vertex; and the ms taken. */
  trace(
    seeds: number[],
    steps: number,
    stepUm: number,
    level?: number,
  ): Promise<{ segments: number[]; ms: number }>
  /** Syncs x's table for a view drawing from `finest`, as a panel does. */
  syncFinest(finest: number): void
  /** The finest level x's table uniform holds now. */
  finest(): Promise<number>
  /** The velocity sampled at each arrow of the plane z = `z` on a grid of `nu` x `nv` points. */
  arrows(z: number, nu: number, nv: number, spacingUm: number): Promise<number[]>
}

declare global {
  interface Window {
    voxelFlow: FlowHarness
  }
}

let device: GPUDevice | undefined
let atlas: Atlas | undefined
let tables: VelocityTables | undefined

window.voxelFlow = {
  async init(velocity, nanFromX = Infinity) {
    device = await acquireDevice()
    atlas = await Atlas.create(device, 8 * 1024 ** 2)
    const gpu = device
    const made = [0, 1, 2].map(
      (a) =>
        new PageTable(gpu, `v${String(a)}`, [{ dims: DIMS }, { dims: [64, 32, 4] }], [0, 0, 0], 1),
    ) as VelocityTables
    for (const [a, table] of made.entries()) {
      for (const bx of [0, 1]) {
        const data = new Float32Array(64 ** 3).fill(NaN)
        for (let z = 0; z < DIMS[2]; z++)
          for (let y = 0; y < DIMS[1]; y++)
            for (let x = 0; x < 64; x++) {
              const inside = bx * 64 + x + 0.5 < nanFromX
              data[(z * 64 + y) * 64 + x] = inside ? (velocity[a] ?? 0) : NaN
            }
        atlas.upload(table, 0, [bx, 0, 0], data, 0)
      }
    }
    tables = made
  },
  async trace(seeds, steps, stepUm, level = 0) {
    if (!device || !atlas || !tables) throw new Error('init first')
    const lines = new FlowLines(device, atlas, 'rgba8unorm')
    const start = performance.now()
    lines.trace(tables, level, new Float32Array(seeds), steps, stepUm)
    const segments = await lines.read()
    const ms = performance.now() - start
    lines.destroy()
    return { segments: [...segments], ms }
  },
  syncFinest(finest) {
    if (!device || !atlas || !tables) throw new Error('init first')
    tables[0].sync(device, finest, atlas.axes[0], atlas.axes[1])
  },
  finest() {
    if (!tables) throw new Error('init first')
    return Promise.resolve(tables[0].finest)
  },
  async arrows(z, nu, nv, spacingUm) {
    if (!device || !atlas || !tables) throw new Error('init first')
    const arrows = new Arrows(device, atlas, 'rgba8unorm')
    arrows.build(
      tables,
      0,
      {
        axis: 2,
        positionUm: z,
        origin: [spacingUm / 2, spacingUm / 2],
        spacingUm,
        counts: [nu, nv],
      },
      [0.1, 10],
      true,
    )
    const samples = await arrows.samples()
    arrows.destroy()
    return [...samples]
  },
}
