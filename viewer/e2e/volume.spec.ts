// The volume's resampling on the GPU (src/gpu3d/volume-pass.ts, one thread per tetrahedron)
// against the field and the CPU's reference (resample.ts) in Chromium with WebGPU (SwiftShader,
// as CI), on the Kuhn box of the 3D fixture: a linear field on the box turned (so that the
// corners of its box lie outside the mesh) is the field at the voxel centres and missing outside;
// a field with missing vertices on a grid whose voxel centres lie on the faces shared by the
// tetrahedra is missing in the same voxels as the CPU's, the same values elsewhere, the same bits
// every time; a new field replaces the last.
import { expect, test, type Page } from '@playwright/test'
import { box3dField, box3dMesh } from '../scripts/fixture-result'
import { MISSING_BELOW, resample, voxelCentre } from '../src/gpu3d/resample'
import { box3 } from '../src/slice/plane'

/** Where the harness fetches the mesh (`MESH_URL` of harness/volume.ts). */
const MESH_URL = '/volume-mesh.bin'
/** The texture is r32float: the field within f32 of its values (up to 3600) and coordinates. */
const VALUE_TOL = 2e-3

type Grid = [number, number, number]

let errors: string[] = []
test.beforeEach(({ page }) => {
  errors = []
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', (error) => errors.push(String(error)))
})
test.afterEach(() => {
  expect(errors).toEqual([])
})

/** The mesh as the harness fetches it. */
function meshBytes(vertices: Float64Array, cells: Uint32Array): Buffer {
  const V = vertices.length / 3
  const N = cells.length / 4
  const out = Buffer.alloc(8 + 8 * vertices.length + 4 * cells.length)
  out.writeUInt32LE(V, 0)
  out.writeUInt32LE(N, 4)
  Buffer.from(vertices.buffer, vertices.byteOffset, vertices.byteLength).copy(out, 8)
  Buffer.from(cells.buffer, cells.byteOffset, cells.byteLength).copy(out, 8 + 24 * V)
  return out
}

async function load(
  page: Page,
  mesh: { vertices: Float64Array; cells: Uint32Array },
  grid: Grid,
): Promise<number> {
  const body = meshBytes(mesh.vertices, mesh.cells)
  await page.route(`**${MESH_URL}`, (route) =>
    route.fulfill({ body, contentType: 'application/octet-stream' }),
  )
  await page.goto('/e2e/harness/volume.html')
  await page.waitForFunction(() => 'volume' in window)
  return page.evaluate((g) => window.volume.load(g), grid)
}

function resampled(page: Page, nodal: Float64Array): Promise<number[]> {
  return page.evaluate((v) => window.volume.resample(v), [...nodal])
}

const fieldOf = (vertices: Float64Array, f: (x: number, y: number, z: number) => number) =>
  Float64Array.from({ length: vertices.length / 3 }, (_, v) =>
    f(vertices[3 * v] ?? NaN, vertices[3 * v + 1] ?? NaN, vertices[3 * v + 2] ?? NaN),
  )

test('the texture of a linear field matches the field at its samples', async ({ page }) => {
  const mesh = box3dMesh(8, 8, 0.4)
  const grid: Grid = [23, 19, 11]
  await load(page, mesh, grid)
  const S = (x: number, y: number, z: number) => box3dField('S', x, y, z, 0) * 1000
  const texture = await resampled(page, fieldOf(mesh.vertices, S))
  const cpu = resample(mesh, fieldOf(mesh.vertices, S), grid)
  const box = box3(mesh.vertices)
  expect(texture.length).toBe(23 * 19 * 11)
  let inside = 0
  let outside = 0
  for (let k = 0; k < 11; k++) {
    for (let j = 0; j < 19; j++) {
      for (let i = 0; i < 23; i++) {
        const v = i + 23 * (j + 19 * k)
        const value = texture[v] ?? NaN
        if (Number.isNaN(cpu[v])) {
          expect(value, `voxel ${String([i, j, k])} outside`).toBeLessThan(MISSING_BELOW)
          outside++
        } else {
          const expected = S(...voxelCentre(box, grid, i, j, k))
          expect(Math.abs(value - expected), `voxel ${String([i, j, k])}`).toBeLessThan(VALUE_TOL)
          inside++
        }
      }
    }
  }
  expect(inside).toBeGreaterThan(2000)
  expect(outside).toBeGreaterThan(1000)
})

test('missing values in the voxels of the CPU, on the shared faces too', async ({ page }) => {
  // n = 4: cubes of 150 um; 8 voxels a side: centres at a quarter of a cube's diagonal, on the
  // faces and edges its six tetrahedra share
  const mesh = box3dMesh(4)
  const grid: Grid = [8, 8, 8]
  await load(page, mesh, grid)
  const sphere = fieldOf(mesh.vertices, (x, y, z) =>
    x < 100 ? NaN : (x - 300) ** 2 + (y - 300) ** 2 + (z - 300) ** 2,
  )
  // and one vertex inside: (2, 2, 2), the cube's centre
  sphere[2 + 5 * (2 + 5 * 2)] = NaN
  const cpu = resample(mesh, sphere, grid)
  const first = await resampled(page, sphere)
  let missing = 0
  for (let v = 0; v < cpu.length; v++) {
    const value = first[v] ?? NaN
    if (Number.isNaN(cpu[v])) {
      expect(value, `voxel ${String(v)}`).toBeLessThan(MISSING_BELOW)
      missing++
    } else {
      expect(Math.abs(value - (cpu[v] ?? NaN)), `voxel ${String(v)}`).toBeLessThan(VALUE_TOL)
    }
  }
  expect(missing).toBeGreaterThan(64)
  expect(missing).toBeLessThan(cpu.length / 2)
  // the same bits every time
  for (let r = 0; r < 3; r++) expect(await resampled(page, sphere)).toEqual(first)
})

test('a new field replaces the last', async ({ page }) => {
  const mesh = box3dMesh(3)
  const grid: Grid = [7, 6, 5]
  await load(page, mesh, grid)
  const P = (x: number, y: number, z: number) => box3dField('P', x, y, z, 0)
  const missingSlab = fieldOf(mesh.vertices, (x, y, z) => (z > 300 ? NaN : x + y + z))
  await resampled(page, missingSlab)
  const texture = await resampled(page, fieldOf(mesh.vertices, P))
  const box = box3(mesh.vertices)
  for (let v = 0; v < texture.length; v++) {
    const [i, j, k] = [v % 7, Math.floor(v / 7) % 6, Math.floor(v / 42)]
    expect(Math.abs((texture[v] ?? NaN) - P(...voxelCentre(box, grid, i, j, k)))).toBeLessThan(
      VALUE_TOL,
    )
  }
})
