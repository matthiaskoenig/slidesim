// The page of the atlas's end-to-end test (e2e/voxel-atlas.spec.ts): an atlas (voxel/gpu/atlas.ts)
// with page tables, bricks filled from a linear field of the position (so every level samples the
// same function), and a compute pass sampling points through shaders/atlas.wgsl, read back.
import { acquireDevice } from '../../src/gpu/device'
import { ATLAS_WGSL, Atlas, PageTable } from '../../voxel/gpu/atlas'

export type Vec3 = [number, number, number]

export interface AtlasHarness {
  init(budgetBytes: number): Promise<void>
  /** A table of levels `dims` (voxels per level) on the grid `minUm`, `voxelUm`: its index. */
  table(dims: Vec3[], minUm: Vec3, voxelUm: number): number
  /** Brick `brick` of `level` filled from `field` (`'absent'`: marked absent): whether it fit. */
  upload(table: number, level: number, brick: Vec3, absent?: boolean, frame?: number): boolean
  /** Uploads a brick whose buffer was moved away (given back): the error, '' for none. */
  uploadMoved(table: number, level: number, brick: Vec3): string
  /** `[value, level]` at each point (um), sampling from level `finest` on. */
  sample(
    table: number,
    finest: number,
    points: readonly (readonly number[])[],
  ): Promise<[number, number][]>
  slots(): number
}

declare global {
  interface Window {
    atlas: AtlasHarness
  }
}

/** The field of the bricks: linear in the position, um. */
export const field = (p: Vec3): number => 1 + 0.5 * p[0] + 0.25 * p[1] + 0.125 * p[2]

let device: GPUDevice | undefined
let atlas: Atlas | undefined
const tables: PageTable[] = []

const SAMPLE = /* wgsl */ `
@group(0) @binding(0) var<storage, read> points: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&points)) { return; }
  out[id.x] = sampleVoxel(points[id.x].xyz);
}
`

window.atlas = {
  async init(budgetBytes) {
    device = await acquireDevice()
    atlas = await Atlas.create(device, budgetBytes)
  },
  table(dims, minUm, voxelUm) {
    if (!device) throw new Error('init first')
    tables.push(
      new PageTable(
        device,
        `t${String(tables.length)}`,
        dims.map((d) => ({ dims: d })),
        minUm,
        voxelUm,
      ),
    )
    return tables.length - 1
  },
  upload(t, level, brick, absent = false, frame = 0) {
    const table = tables[t]
    if (!atlas || !table) throw new Error('no table')
    if (absent) return atlas.upload(table, level, brick, 'absent', frame)
    const l = table.levels[level]
    if (!l) throw new Error('no level')
    const h = table.voxelUm * 2 ** level
    const data = new Float32Array(64 ** 3).fill(NaN)
    for (let z = 0; z < 64; z++)
      for (let y = 0; y < 64; y++)
        for (let x = 0; x < 64; x++) {
          const g: Vec3 = [brick[0] * 64 + x, brick[1] * 64 + y, brick[2] * 64 + z]
          if (g[0] >= l.dims[0] || g[1] >= l.dims[1] || g[2] >= l.dims[2]) continue
          const p: Vec3 = [0, 1, 2].map(
            (a) => (table.minUm[a] ?? 0) + ((g[a] ?? 0) + 0.5) * h,
          ) as Vec3
          data[(z * 64 + y) * 64 + x] = field(p)
        }
    return atlas.upload(table, level, brick, data, frame)
  },
  uploadMoved(t, level, brick) {
    const table = tables[t]
    if (!atlas || !table) throw new Error('no table')
    const data = new Float32Array(64 ** 3)
    structuredClone(data.buffer, { transfer: [data.buffer] })
    try {
      atlas.upload(table, level, brick, data, 0)
      return ''
    } catch (error) {
      return String(error)
    }
  },
  async sample(t, finest, points) {
    const table = tables[t]
    if (!device || !atlas || !table) throw new Error('no table')
    table.sync(device, finest, atlas.axes[0], atlas.axes[1])
    const module = device.createShaderModule({
      label: 'voxel atlas sample',
      code: ATLAS_WGSL + SAMPLE,
    })
    const pipeline = device.createComputePipeline({
      label: 'voxel atlas sample',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
    const data = new Float32Array(points.length * 4)
    points.forEach((p, i) => {
      data.set(p, 4 * i)
    })
    const input = device.createBuffer({
      size: data.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(input, 0, data)
    const output = device.createBuffer({
      size: points.length * 8,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    const read = device.createBuffer({
      size: points.length * 8,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: input } },
          { binding: 1, resource: { buffer: output } },
        ],
      }),
    )
    pass.setBindGroup(1, atlas.bindGroup(pipeline.getBindGroupLayout(1), table))
    pass.dispatchWorkgroups(Math.ceil(points.length / 64))
    pass.end()
    encoder.copyBufferToBuffer(output, 0, read, 0, points.length * 8)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const values = new Float32Array(read.getMappedRange().slice(0))
    read.unmap()
    for (const b of [input, output, read]) b.destroy()
    return points.map((_, i) => [values[2 * i] ?? NaN, values[2 * i + 1] ?? NaN])
  },
  slots() {
    return atlas?.slots ?? 0
  },
}
