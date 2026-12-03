// The volume's resampling on the GPU (src/gpu3d/volume-pass.ts: the voxels' tetrahedra once per
// grid, a gather per field) against the field and the CPU's reference (resample.ts) in Chromium
// with WebGPU (SwiftShader, as CI), on the Kuhn box of the 3D fixture: a linear field on the box
// turned (so that the corners of its box lie outside the mesh) is the field at the voxel centres
// and missing outside; on a grid whose voxel centres lie on the faces shared by the tetrahedra,
// the voxels' tetrahedra are the CPU's, the same on a second grid, and a field with missing
// vertices is missing in the same voxels, the same bits every time; a texture is missing until
// filled; panels on one grid keep their own fields; a grid beyond the device is refused with what
// it asked for, also beside another made at the same time; a grid destroyed takes its passes with
// it; a new field replaces the last; the grids of a device share its shader, compiled once.
import { expect, test, type Page } from '@playwright/test'
import { box3dField, box3dMesh } from '../scripts/fixture-result'
import { MISSING_BELOW, resample, voxelCentre, voxelOwners } from '../src/gpu3d/resample'
import { box3 } from '../src/slice/plane'

/** Where the harness fetches the mesh (`MESH_URL` of harness/volume.ts). */
const MESH_URL = '/volume-mesh.bin'
/**
 * The texture is r32float: the field within f32 of its values and coordinates, a millionth of its
 * largest magnitude (the f32 interpolation of the barycentric weights is good to a few 1e-7).
 */
function tolerance(values: Float32Array | Float64Array): number {
  let largest = 0
  for (const v of values) if (Number.isFinite(v)) largest = Math.max(largest, Math.abs(v))
  return 1e-6 * largest
}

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
  panels = 1,
): Promise<number> {
  const body = meshBytes(mesh.vertices, mesh.cells)
  await page.route(`**${MESH_URL}`, (route) =>
    route.fulfill({ body, contentType: 'application/octet-stream' }),
  )
  await page.goto('/e2e/harness/volume.html')
  await page.waitForFunction(() => 'volume' in window)
  return page.evaluate(([g, p]) => window.volume.load(g, p), [grid, panels] as const)
}

function resampled(page: Page, nodal: Float64Array, panel = 0): Promise<number[]> {
  return page.evaluate(([v, p]) => window.volume.resample(v, p), [[...nodal], panel] as const)
}

/** `texture` is `cpu` (NaN: missing) within the `tolerance` of its values; the missing voxels. */
function expectCpu(texture: number[], cpu: Float32Array): number {
  expect(texture.length).toBe(cpu.length)
  const tol = tolerance(cpu)
  let missing = 0
  for (let v = 0; v < cpu.length; v++) {
    const value = texture[v] ?? NaN
    if (Number.isNaN(cpu[v])) {
      expect(value, `voxel ${String(v)}`).toBeLessThan(MISSING_BELOW)
      missing++
    } else {
      expect(Math.abs(value - (cpu[v] ?? NaN)), `voxel ${String(v)}`).toBeLessThanOrEqual(tol)
    }
  }
  return missing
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
  const field = fieldOf(mesh.vertices, S)
  const texture = await resampled(page, field)
  const cpu = resample(mesh, field, grid)
  const box = box3(mesh.vertices)
  const tol = tolerance(field)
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
          expect(Math.abs(value - expected), `voxel ${String([i, j, k])}`).toBeLessThanOrEqual(tol)
          inside++
        }
      }
    }
  }
  expect(inside).toBeGreaterThan(2000)
  expect(outside).toBeGreaterThan(1000)
})

test('the tetrahedra of the voxels are those of the CPU, on the shared faces too, every time', async ({
  page,
}) => {
  // n = 4: cubes of 150 um; 8 voxels a side: centres at a quarter of a cube's diagonal, on the
  // faces and edges its six tetrahedra share
  const mesh = box3dMesh(4)
  const grid: Grid = [8, 8, 8]
  await load(page, mesh, grid)
  const owners = await page.evaluate(() => window.volume.owners())
  expect(owners).toEqual([...voxelOwners(mesh, grid)])
  // a second grid of the same mesh finds the same
  await load(page, mesh, grid)
  expect(await page.evaluate(() => window.volume.owners())).toEqual(owners)
  // and the turned box: no tetrahedron for the corners
  const turned = box3dMesh(6, 3, 0.4)
  await load(page, turned, [21, 18, 5])
  const turnedOwners = await page.evaluate(() => window.volume.owners())
  expect(turnedOwners).toEqual([...voxelOwners(turned, [21, 18, 5])])
  expect(turnedOwners.filter((t) => t < 0).length).toBeGreaterThan(100)
})

test('missing values in the voxels of the CPU, on the shared faces too', async ({ page }) => {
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
  const missing = expectCpu(first, cpu)
  expect(missing).toBeGreaterThan(64)
  expect(missing).toBeLessThan(cpu.length / 2)
  // the same bits every time
  for (let r = 0; r < 3; r++) expect(await resampled(page, sphere)).toEqual(first)
})

test('a texture is missing everywhere until it is filled', async ({ page }) => {
  await load(page, box3dMesh(3), [5, 6, 7])
  const texture = await page.evaluate(() => window.volume.texture())
  expect(texture.length).toBe(5 * 6 * 7)
  expect(texture.every((v) => v < MISSING_BELOW)).toBe(true)
})

test('panels on one grid keep their own fields', async ({ page }) => {
  const mesh = box3dMesh(4)
  const grid: Grid = [9, 7, 6]
  await load(page, mesh, grid, 3)
  const S = fieldOf(mesh.vertices, (x, y, z) => box3dField('S', x, y, z, 0))
  const P = fieldOf(mesh.vertices, (x, y, z) => box3dField('P', x, y, z, 0))
  // up to 3.6e5: the tolerance follows the field
  const Q = fieldOf(mesh.vertices, (x, y, z) => (y > 400 ? NaN : x * y - 100 * z))
  await resampled(page, S, 0)
  await resampled(page, P, 1)
  await resampled(page, Q, 2)
  const textures = await page.evaluate(() =>
    Promise.all([0, 1, 2].map((p) => window.volume.texture(p))),
  )
  expectCpu(textures[0] ?? [], resample(mesh, S, grid))
  expectCpu(textures[1] ?? [], resample(mesh, P, grid))
  expectCpu(textures[2] ?? [], resample(mesh, Q, grid))
})

test('the grids of a device share its shader, compiled once', async ({ page }) => {
  const mesh = box3dMesh(4)
  await load(page, mesh, [8, 8, 8])
  // the module and the pipelines of own, clear and fill
  const first = await page.evaluate(() => window.volume.compiled())
  expect(first).toBe(4)
  // another grid on the device (as for another number of panels): none compiled again
  expect(await page.evaluate(() => window.volume.refused([16, 16, 16]))).toBeUndefined()
  expect(await page.evaluate(() => window.volume.compiled())).toBe(first)
})

test('a grid beyond the device is refused with what it asked for', async ({ page }) => {
  await load(page, box3dMesh(2), [4, 4, 4])
  const error = await page.evaluate(() => window.volume.refused([4096, 4096, 4096]))
  expect(error).toMatch(/4096 x 4096 x 4096 voxels \(262144\.0 MiB\)/)
})

test('two grids made at once: the refused one rejects, the other works', async ({ page }) => {
  const mesh = box3dMesh(3)
  const grid: Grid = [6, 5, 4]
  await load(page, mesh, [2, 2, 2])
  const S = fieldOf(mesh.vertices, (x, y, z) => box3dField('S', x, y, z, 0))
  const { errors, texture } = await page.evaluate(
    ([g, v]) => window.volume.together([4096, 4096, 4096], g, v),
    [grid, [...S]] as const,
  )
  expect(errors[0]).toMatch(/4096 x 4096 x 4096 voxels/)
  expect(errors[1]).toBeUndefined()
  expectCpu(texture ?? [], resample(mesh, S, grid))
})

test('a grid destroyed destroys its passes, which refuse to resample', async ({ page }) => {
  const mesh = box3dMesh(2)
  await load(page, mesh, [3, 3, 3], 2)
  const S = fieldOf(mesh.vertices, (x, y, z) => box3dField('S', x, y, z, 0))
  await resampled(page, S, 1)
  const { gone, errors } = await page.evaluate((v) => window.volume.destroyGrid(v), [...S])
  expect(gone).toEqual([true, true])
  expect(errors[0]).toMatch(/the volume pass was destroyed/)
  expect(errors[1]).toMatch(/the volume grid was destroyed/)
})

test('a new field replaces the last', async ({ page }) => {
  const mesh = box3dMesh(3)
  const grid: Grid = [7, 6, 5]
  await load(page, mesh, grid)
  const P = (x: number, y: number, z: number) => box3dField('P', x, y, z, 0)
  const missingSlab = fieldOf(mesh.vertices, (x, y, z) => (z > 300 ? NaN : x + y + z))
  await resampled(page, missingSlab)
  const field = fieldOf(mesh.vertices, P)
  const texture = await resampled(page, field)
  const box = box3(mesh.vertices)
  const tol = tolerance(field)
  for (let v = 0; v < texture.length; v++) {
    const [i, j, k] = [v % 7, Math.floor(v / 7) % 6, Math.floor(v / 42)]
    expect(
      Math.abs((texture[v] ?? NaN) - P(...voxelCentre(box, grid, i, j, k))),
    ).toBeLessThanOrEqual(tol)
  }
})
