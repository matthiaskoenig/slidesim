import { spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import FileSystemStore from '@zarrita/storage/fs'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import * as zarr from 'zarrita'
import {
  BOX3D_SIDE,
  box3dCells,
  box3dField,
  FIXTURE_CELL_VALUE,
  fixtureBox3d,
  fixtureCells,
  fixtureField,
  fixtureFlow,
  fixtureVessels,
  writeFixtureResult,
} from '../scripts/fixture-result'
import type { LayerId, ResultMeta, MeshSource } from '../src/source/types'
import { openZarrResult } from '../src/source/zarr'
import { serve, type Served } from '../scripts/serve'

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const VOXSTRATA = join(REPO, 'target/release/voxstrata')

/** A grid of `n` x `n` vertices 10 um apart, two counterclockwise triangles per square. */
function grid(n: number): { vertices: Float64Array; triangles: Uint32Array } {
  const vertices: number[] = []
  const triangles: number[] = []
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      vertices.push(10 * j, 10 * i)
    }
  }
  for (let i = 0; i + 1 < n; i++) {
    for (let j = 0; j + 1 < n; j++) {
      const a = i * n + j
      triangles.push(a, a + 1, a + n + 1, a, a + n + 1, a + n)
    }
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
}

/** The bytes of a typed array. */
function bytes(a: ArrayBufferView): Buffer {
  return Buffer.from(a.buffer, a.byteOffset, a.byteLength)
}

/** `actual` equals `expected` bit for bit, of the same type. */
function expectBitwise(name: string, actual: ArrayBufferView, expected: ArrayBufferView): void {
  expect(actual.constructor.name, name).toBe(expected.constructor.name)
  expect(actual.byteLength, name).toBe(expected.byteLength)
  expect(bytes(actual).equals(bytes(expected)), name).toBe(true)
}

/** Counts the requests of the source: a fetch wrapper, as `openZarrResult` takes one. */
function counting(): { fetch: (request: Request) => Promise<Response>; urls: string[] } {
  const urls: string[] = []
  return {
    urls,
    fetch: (request) => {
      urls.push(request.url)
      return fetch(request)
    },
  }
}

const TIMES = [0, 60, 120, 180]

/** The smallest and the largest of `values`. */
function minMax(values: Float64Array): [number, number] {
  return [values.reduce((m, v) => Math.min(m, v)), values.reduce((m, v) => Math.max(m, v))]
}

/** Every extent of `source` at every written time is the min and max of that time's values. */
async function expectExtentsOfTheFrames(source: MeshSource): Promise<number> {
  const layers: LayerId[] = [
    ...source.meta.fields.map(({ id }) => ({ kind: 'field' as const, id })),
    ...source.meta.cell_values.map((id) => ({ kind: 'cells' as const, id })),
  ]
  let checked = 0
  for (const layer of layers) {
    const rows = await source.extents(layer)
    expect(rows.length, layer.id).toBe(2 * source.written())
    for (let t = 0; t < source.written(); t++) {
      const values =
        layer.kind === 'field' ? await source.field(layer.id, t) : await source.cells(layer.id, t)
      expect([rows[2 * t], rows[2 * t + 1]], `${layer.id} at ${String(t)}`).toEqual(minMax(values))
      checked++
    }
  }
  return checked
}

describe('the source of a result/4 store', () => {
  let dir: string
  let server: Served
  const { vertices, triangles } = grid(4)
  const V = vertices.length / 2
  const N = triangles.length / 3

  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-'))
    await writeFixtureResult(join(dir, 'complete'), {
      vertices,
      triangles,
      times: TIMES,
      written: 4,
    })
    server = await serve(dir)
  })

  afterAll(async () => {
    await server.close()
    await rm(dir, { recursive: true, force: true })
  })

  test('zarr_source_reads_the_mesh_and_times', async () => {
    const source = await openZarrResult(`${server.url}complete/result.zarr`)
    expectBitwise('vertices', source.mesh.vertices, vertices)
    expect(source.meta.version).toBe('result/4')
    expect(source.mesh.dimension).toBe(2)
    // what every source has: where it is, the frame, the variables and what it can show
    expect(source.href).toBe(`${server.url}complete/result.zarr`)
    expect(source.dimension).toBe(2)
    expect(source.box).toEqual({ min: [0, 0, 0], max: [30, 30, 0] })
    expect(source.layers().map((l) => l.key)).toEqual(['field:S', 'field:P', 'cells:protein'])
    expect(source.caps).toMatchObject({ edges: true, tags: true, flow: false, levels: false })
    expectBitwise('cells', source.mesh.cells, triangles)
    const element = BigUint64Array.from({ length: N }, (_, i) => BigInt(i))
    expectBitwise('element', source.mesh.element, element)
    expectBitwise('cells/element', source.cellElement, element)
    expect(source.mesh.tags.map((t) => t.name)).toEqual(['tissue'])
    expectBitwise(
      'tissue',
      source.mesh.tags[0]?.cells ?? new Uint32Array(),
      Uint32Array.from({ length: N }, (_, i) => i),
    )
    // triangle 0 is (0, 1, 5): its edges [0, 1], [0, 5], [1, 5]
    expect(source.mesh.facets.map((t) => t.name)).toEqual(['wall'])
    expect(Array.from(source.mesh.facets[0]?.vertices ?? [])).toEqual([0, 1, 0, 5, 1, 5])
    expectBitwise('times', source.times, Float64Array.from(TIMES))
    expect(source.written()).toBe(4)
    expect(source.meta.complete).toBe(true)
    expect(source.meta.fields.map((f) => f.id)).toEqual(['S', 'P'])
    expect(source.meta.cell_values).toEqual([FIXTURE_CELL_VALUE])
  })

  test('zarr_source_reads_the_extents_of_the_frames', async () => {
    const requests = counting()
    const source = await openZarrResult(`${server.url}complete/result.zarr`, {
      fetch: requests.fetch,
    })
    expect(await expectExtentsOfTheFrames(source)).toBe(4 * 3)
    // the extents of a layer are one request of its one chunk [T, 2], past the HTTP cache
    const fresh = await openZarrResult(`${server.url}complete/result.zarr`, {
      fetch: requests.fetch,
    })
    requests.urls.length = 0
    await fresh.extents({ kind: 'cells', id: FIXTURE_CELL_VALUE })
    // asked again for the same times: the read is kept
    await fresh.extents({ kind: 'cells', id: FIXTURE_CELL_VALUE })
    expect(requests.urls).toEqual([`${server.url}complete/result.zarr/extents/cells/protein/c/0/0`])
    await expect(source.extents({ kind: 'field', id: 'T' })).rejects.toThrow(/no field T/)
  })

  test('zarr_source_reads_a_3d_store', async () => {
    // the cube of 2 x 2 x 2 cubes: 48 tetrahedra on 27 vertices, 3 of 4 times written
    await fixtureBox3d(join(dir, 'box'), { n: 2, times: TIMES, written: 3 })
    const source = await openZarrResult(`${server.url}box/result.zarr`)
    expect(source.meta.dimension).toBe(3)
    const { mesh } = source
    expect(mesh.dimension).toBe(3)
    expect(mesh.vertices.length).toBe(27 * 3)
    expect(mesh.cells.length).toBe(48 * 4)
    expect(mesh.element.length).toBe(48)
    expect(source.cellElement.length).toBe(48)
    expect(mesh.tags.map((t) => [t.name, t.cells.length])).toEqual([['tissue', 48]])
    // each wall 2 x 2 squares of two triangles, its vertices on x = 0 and x = side
    expect(mesh.facets.map((t) => [t.name, t.vertices.length / 3])).toEqual([
      ['central_wall', 8],
      ['portal_wall', 8],
    ])
    for (const { name, vertices } of mesh.facets) {
      const x = name === 'portal_wall' ? 0 : BOX3D_SIDE
      for (const v of vertices) expect(mesh.vertices[3 * v], name).toBe(x)
    }
    // the tetrahedra fill the cube, each of positive volume
    let volume = 0
    for (let c = 0; c < 48; c++) {
      const p = Array.from(mesh.cells.subarray(4 * c, 4 * c + 4), (v) =>
        Array.from(mesh.vertices.subarray(3 * v, 3 * v + 3)),
      )
      const [a = [], b = [], d = [], e = []] = p
      const u = b.map((x, k) => x - (a[k] ?? 0))
      const w = d.map((x, k) => x - (a[k] ?? 0))
      const z = e.map((x, k) => x - (a[k] ?? 0))
      const [u0 = 0, u1 = 0, u2 = 0] = u
      const [w0 = 0, w1 = 0, w2 = 0] = w
      const [z0 = 0, z1 = 0, z2 = 0] = z
      const six = (u1 * w2 - u2 * w1) * z0 + (u2 * w0 - u0 * w2) * z1 + (u0 * w1 - u1 * w0) * z2
      expect(six).toBeGreaterThan(0)
      volume += six / 6
    }
    expect(volume).toBeCloseTo(BOX3D_SIDE ** 3, 3)
    // the values: S at the vertices, protein at the centroids
    const S = await source.field('S', 2)
    for (let v = 0; v < 27; v++) {
      const [x = 0, y = 0, z = 0] = mesh.vertices.subarray(3 * v, 3 * v + 3)
      expect(S[v]).toBe(box3dField('S', x, y, z, 2))
    }
    const protein = await source.cells(FIXTURE_CELL_VALUE, 1)
    const [a = 0, b = 0, c = 0, d = 0] = mesh.cells.subarray(0, 4)
    const centroid = [0, 1, 2].map(
      (k) => [a, b, c, d].reduce((sum, v) => sum + (mesh.vertices[3 * v + k] ?? 0), 0) / 4,
    )
    expect(protein[0]).toBe(box3dCells(centroid[0] ?? 0, centroid[1] ?? 0, centroid[2] ?? 0, 1))
    // the extents of the written times are those of the frames, the last time has none yet
    expect(await expectExtentsOfTheFrames(source)).toBe(3 * 3)
    expect((await source.extents({ kind: 'field', id: 'S' })).length).toBe(2 * 3)
  })

  test('zarr_source_reads_one_time_of_one_field', async () => {
    const requests = counting()
    const source = await openZarrResult(`${server.url}complete/result.zarr`, {
      fetch: requests.fetch,
    })
    requests.urls.length = 0
    expectBitwise('S at 2', await source.field('S', 2), fixtureField('S', 2, V))
    expect(requests.urls).toEqual([`${server.url}complete/result.zarr/fields/S/c/2/0`])

    requests.urls.length = 0
    const cells = await source.cells(FIXTURE_CELL_VALUE, 1)
    expectBitwise('protein at 1', cells, fixtureCells(FIXTURE_CELL_VALUE, 1, N))
    expect(requests.urls).toEqual([`${server.url}complete/result.zarr/cells/protein/c/1/0`])

    await expect(source.field('T', 0)).rejects.toThrow(/no field T/)
    await expect(source.cells('S', 0)).rejects.toThrow(/no cell value S/)
    await expect(source.field('S', 1.5)).rejects.toThrow(/time index 1.5/)
    const aborted = new AbortController()
    aborted.abort()
    await expect(source.field('P', 0, aborted.signal)).rejects.toThrow(/abort/i)
  })

  test('zarr_source_refuses_extents_in_chunks_of_a_time', async () => {
    const at = join(dir, 'rows-chunks')
    await writeFixtureResult(at, { vertices, triangles, times: TIMES, written: 4 })
    const file = join(at, 'result.zarr/extents/fields/S/zarr.json')
    const array = JSON.parse(await readFile(file, 'utf8')) as {
      chunk_grid: { configuration: { chunk_shape: number[] } }
    }
    array.chunk_grid.configuration.chunk_shape = [1, 2]
    await writeFile(file, JSON.stringify(array))
    await expect(openZarrResult(`${server.url}rows-chunks/result.zarr`)).rejects.toThrow(
      /extents\/fields\/S has chunks \[1, 2\], not \[4, 2\]/,
    )
  })

  test('zarr_source_reads_a_partial_store', async () => {
    const at = join(dir, 'partial')
    await writeFixtureResult(at, { vertices, triangles, times: TIMES, written: 2 })
    const source = await openZarrResult(`${server.url}partial/result.zarr`)
    expect(source.written()).toBe(2)
    expect(source.meta.complete).toBe(false)
    expect(source.times.length).toBe(4)
    expectBitwise('S at 1', await source.field('S', 1), fixtureField('S', 1, V))
    await expect(source.field('S', 2)).rejects.toThrow(/time index 2 is not written \(2 of 4\)/)
    await expect(source.field('S', 3)).rejects.toThrow(/time index 3 is not written/)
    await expect(source.cells(FIXTURE_CELL_VALUE, 3)).rejects.toThrow(/not written/)
    const S = { kind: 'field', id: 'S' } as const
    expect((await source.extents(S)).length).toBe(2 * 2)

    // a refresh without news emits nothing
    let changes = 0
    const off = source.on('change', () => changes++)
    await source.refresh()
    expect(changes).toBe(0)

    // the run goes on: a refresh extends the times, once
    await writeFixtureResult(at, { vertices, triangles, times: TIMES, written: 4 })
    await source.refresh()
    expect(changes).toBe(1)
    expect(source.written()).toBe(4)
    expect(source.meta.complete).toBe(true)
    expectBitwise('S at 3', await source.field('S', 3), fixtureField('S', 3, V))
    // the extents are read again, past the cache of the earlier read: all four times
    const rows = await source.extents(S)
    expect(rows.length).toBe(2 * 4)
    expect(rows.every(Number.isFinite)).toBe(true)
    off()
    await source.refresh()
    expect(changes).toBe(1)
  })

  test('zarr_source_refreshes_one_at_a_time', async () => {
    // The first refresh's answer (written 1) is held by the server while the run writes on
    // (written 3) and a second refresh starts. The second waits for the first and then reads
    // the news: one change, and the first's older answer is not taken for a rewritten store.
    const at = join(dir, 'growing')
    await writeFixtureResult(at, { vertices, triangles, times: TIMES, written: 1 })
    let holdNext = false
    let arrived: () => void = () => undefined
    const asked = new Promise<void>((done) => (arrived = done))
    let release: () => void = () => undefined
    const held = new Promise<void>((done) => (release = done))
    const slow = await serve(dir, {
      before: async (path) => {
        if (holdNext && path === '/growing/result.zarr/zarr.json') {
          holdNext = false
          arrived()
          await held
        }
      },
    })
    try {
      const source = await openZarrResult(`${slow.url}growing/result.zarr`)
      let changes = 0
      source.on('change', () => changes++)
      holdNext = true
      const first = source.refresh()
      await asked
      await writeFixtureResult(at, { vertices, triangles, times: TIMES, written: 3 })
      const second = source.refresh()
      await new Promise((done) => setTimeout(done, 50))
      expect(changes).toBe(0)
      release()
      await Promise.all([first, second])
      expect(changes).toBe(1)
      expect(source.written()).toBe(3)

      await Promise.all([source.refresh(), source.refresh()])
      expect(changes).toBe(1)
    } finally {
      release()
      await slow.close()
    }
  })

  test('zarr_source_reads_ids_above_2_53_exactly', async () => {
    const firstId = 2n ** 60n
    await writeFixtureResult(join(dir, 'large-ids'), {
      vertices,
      triangles,
      times: TIMES,
      written: 1,
      firstId,
    })
    const source = await openZarrResult(`${server.url}large-ids/result.zarr`)
    const ids = BigUint64Array.from({ length: N }, (_, i) => firstId + BigInt(i))
    expectBitwise('element', source.mesh.element, ids)
    expectBitwise('cells/element', source.cellElement, ids)
    expect(source.cellElement[N - 1]).toBe(2n ** 60n + BigInt(N - 1))
  })

  test('zarr_source_reads_a_store_without_cells', async () => {
    const at = join(dir, 'no-cells')
    await writeFixtureResult(at, { vertices, triangles, times: TIMES, written: 4, cells: false })
    const source = await openZarrResult(`${server.url}no-cells/result.zarr`)
    expect(source.cellElement).toEqual(new BigUint64Array())
    expect(source.meta.cell_values).toEqual([])
    expectBitwise('S at 3', await source.field('S', 3), fixtureField('S', 3, V))
    await expect(source.cells(FIXTURE_CELL_VALUE, 0)).rejects.toThrow(/no cell value protein/)
  })

  test('zarr_source_reads_the_flow_and_the_vessels', async () => {
    // 2D: the flow, no vessels
    const flow = fixtureFlow(2, vertices, triangles)
    await writeFixtureResult(join(dir, 'flow2d'), {
      vertices,
      triangles,
      times: TIMES,
      written: 2,
      flow,
    })
    const flat = await openZarrResult(`${server.url}flow2d/result.zarr`)
    expectBitwise('pressure', flat.flow?.pressure ?? new Float64Array(), flow.pressure)
    expectBitwise('velocity', flat.flow?.velocity ?? new Float64Array(), flow.velocity)
    expect(flat.flow?.pressure.length).toBe(V)
    expect(flat.flow?.velocity.length).toBe(2 * N)
    expect(flat.vessels).toBeUndefined()
    // 3D: both, the trees as uint16
    const vessels = fixtureVessels()
    await fixtureBox3d(join(dir, 'flow3d'), { n: 2, times: TIMES, written: 1, flow: true, vessels })
    const box = await openZarrResult(`${server.url}flow3d/result.zarr`)
    expect(box.flow?.pressure.length).toBe(27)
    expect(box.flow?.velocity.length).toBe(48 * 3)
    const read = box.vessels
    if (!read) throw new Error('no vessels')
    expectBitwise('start', read.start, vessels.start)
    expectBitwise('end', read.end, vessels.end)
    expectBitwise('radius', read.radius, vessels.radius)
    expectBitwise('tree', read.tree, vessels.tree)
    expect(read.trees).toEqual(['A', 'P', 'V', 'B'])
    for (const treeType of ['uint8', 'uint16', 'uint32'] as const) {
      await writeFixtureResult(join(dir, `trees-${treeType}`), {
        vertices,
        triangles,
        times: TIMES,
        written: 1,
        vessels: { ...vessels, treeType },
      })
      const of = await openZarrResult(`${server.url}trees-${treeType}/result.zarr`)
      expectBitwise(treeType, of.vessels?.tree ?? new Uint32Array(), vessels.tree)
      expect(of.flow).toBeUndefined()
    }
  })

  test('zarr_source_without_flow_or_vessels_has_none_and_asks_for_none', async () => {
    const requests = counting()
    const source = await openZarrResult(`${server.url}complete/result.zarr`, {
      fetch: requests.fetch,
    })
    expect(source.flow).toBeUndefined()
    expect(source.vessels).toBeUndefined()
    expect('flow' in source).toBe(false)
    expect('vessels' in source).toBe(false)
    // no request for what is not there: a browser logs each 404 as an error
    expect(requests.urls.filter((url) => /\/(flow|vessels)\//.test(url))).toEqual([])
  })

  test('zarr_source_reads_the_groups_the_root_attributes_name', async () => {
    const flow = fixtureFlow(2, vertices, triangles)
    const path = await writeFixtureResult(join(dir, 'named'), {
      vertices,
      triangles,
      times: TIMES,
      written: 1,
      flow,
      vessels: fixtureVessels(),
    })
    const root = JSON.parse(await readFile(join(path, 'zarr.json'), 'utf8')) as {
      attributes: Record<string, unknown>
    }
    expect([root.attributes.flow, root.attributes.vessels]).toEqual([true, true])
    const write = (attributes: Record<string, unknown>) =>
      writeFile(join(path, 'zarr.json'), JSON.stringify({ ...root, attributes }))
    const open = () => openZarrResult(`${server.url}named/result.zarr`)
    // groups the attributes do not name are not read
    const without = Object.fromEntries(
      Object.entries(root.attributes).filter(([key]) => key !== 'flow' && key !== 'vessels'),
    )
    await write(without)
    const source = await open()
    expect([source.flow, source.vessels]).toEqual([undefined, undefined])
    await write({ ...without, flow: false, vessels: true })
    expect((await open()).flow).toBeUndefined()
    // a group named which is not there
    await rm(join(path, 'vessels'), { recursive: true })
    await expect(open()).rejects.toThrow(
      /the root attributes name vessels, the store has no such group/,
    )
    await write({ ...without, flow: 'yes' })
    await expect(open()).rejects.toThrow(
      /the root attributes flow and vessels are not true or false/,
    )
  })

  test('zarr_source_refuses_flow_and_vessels_which_do_not_fit', async () => {
    const flow = fixtureFlow(2, vertices, triangles)
    const vessels = fixtureVessels()
    const write = (name: string, extra: object) =>
      writeFixtureResult(join(dir, name), {
        vertices,
        triangles,
        times: TIMES,
        written: 1,
        ...extra,
      })
    const open = (name: string) => openZarrResult(`${server.url}${name}/result.zarr`)
    await write('bad-pressure', { flow: { ...flow, pressure: flow.pressure.subarray(1) } })
    await expect(open('bad-pressure')).rejects.toThrow(
      new RegExp(`flow/pressure has ${String(V - 1)} values for ${String(V)} vertices`),
    )
    // the velocity of a 3D mesh on a 2D one: [N, 3] read as [3N/2, 2] is not [N, 2]
    const v3 = new Float64Array(3 * N)
    await write('bad-velocity', { flow: { ...flow, velocity: v3 } })
    await expect(open('bad-velocity')).rejects.toThrow(
      new RegExp(`flow/velocity has ${String((3 * N) / 2)} rows for ${String(N)} cells`),
    )
    const tree = Uint32Array.from(vessels.tree, (t) => (t === 3 ? 4 : t))
    await write('bad-tree', { vessels: { ...vessels, tree } })
    await expect(open('bad-tree')).rejects.toThrow(
      /vessels\/tree: segment 6 is of tree 4, of 4 trees/,
    )
    await write('bad-radius', { vessels: { ...vessels, radius: vessels.radius.subarray(1) } })
    await expect(open('bad-radius')).rejects.toThrow(
      /vessels: 8 starts, 8 ends, 7 radii and 8 trees/,
    )
    await write('no-trees', { vessels: { ...vessels, trees: 'APVB' as unknown as string[] } })
    await expect(open('no-trees')).rejects.toThrow(
      /vessels has no attribute trees, the names of the trees/,
    )
  })

  test('zarr_source_refuses_what_is_not_result_4', async () => {
    await expect(openZarrResult(`${server.url}missing/result.zarr`)).rejects.toThrow(
      /no result\/4 store at .*missing\/result\.zarr/,
    )
    const at = join(dir, 'other')
    const path = await writeFixtureResult(at, { vertices, triangles, times: TIMES, written: 1 })
    const root = JSON.parse(await readFile(join(path, 'zarr.json'), 'utf8')) as {
      attributes: Omit<ResultMeta, 'version'> & { version: string }
    }
    root.attributes.version = 'result/5'
    await writeFile(join(path, 'zarr.json'), JSON.stringify(root))
    await expect(openZarrResult(`${server.url}other/result.zarr`)).rejects.toThrow(
      /version result\/5, not result\/4/,
    )
    // a tag neither of the cells nor of their facets
    root.attributes.version = 'result/4'
    root.attributes.tags = [{ name: 'points', dim: 0 as 1 }]
    await writeFile(join(path, 'zarr.json'), JSON.stringify(root))
    await expect(openZarrResult(`${server.url}other/result.zarr`)).rejects.toThrow(
      /tag 'points': dim must be 1 or 2 in a 2D result, got 0/,
    )
    root.attributes.dimension = 3
    root.attributes.tags = [{ name: 'edges', dim: 1 }]
    await writeFile(join(path, 'zarr.json'), JSON.stringify(root))
    await expect(openZarrResult(`${server.url}other/result.zarr`)).rejects.toThrow(
      /tag 'edges': dim must be 2 or 3 in a 3D result, got 1/,
    )
    // a store of before 3D results: what to do
    root.attributes.version = 'result/1'
    await writeFile(join(path, 'zarr.json'), JSON.stringify(root))
    await expect(openZarrResult(`${server.url}other/result.zarr`)).rejects.toThrow(
      /result\/1 is no longer read: rerun with this voxstrata/,
    )
    // a store of the voxel engine: named, not taken for a broken result/4 (openResult opens it)
    await writeFile(
      join(path, 'zarr.json'),
      JSON.stringify({ ...root, attributes: { voxstrata: { contract: 'result/5' } } }),
    )
    await expect(openZarrResult(`${server.url}other/result.zarr`)).rejects.toThrow(
      /a result\/5 store of the voxel engine, not result\/4$/,
    )
  })

  test('zarr_source_read_aborted_in_flight_rejects_and_the_source_lives_on', async () => {
    // the chunk of S at 2 is held by the server until the read is aborted
    let arrived: () => void = () => undefined
    const asked = new Promise<void>((done) => (arrived = done))
    let release: () => void = () => undefined
    const held = new Promise<void>((done) => (release = done))
    const slow = await serve(dir, {
      before: async (path) => {
        if (path.endsWith('/fields/S/c/2/0')) {
          arrived()
          await held
        }
      },
    })
    try {
      const source = await openZarrResult(`${slow.url}complete/result.zarr`)
      const abort = new AbortController()
      const read = source.field('S', 2, abort.signal)
      await asked
      abort.abort()
      await expect(read).rejects.toMatchObject({ name: 'AbortError' })
      release()
      expectBitwise('S at 2', await source.field('S', 2), fixtureField('S', 2, V))
      expectBitwise('P at 0', await source.field('P', 0), fixtureField('P', 0, V))
    } finally {
      release()
      await slow.close()
    }
  })

  test.skipIf(!existsSync(VOXSTRATA))(
    'zarr_source_matches_voxstrata_run',
    async () => {
      // The default lobule (testdata/studies/lobules/scene.json) with the SPT model, for 3 outputs
      // over 10 min.
      const lobules = join(REPO, 'testdata/studies/lobules')
      const study = JSON.parse(await readFile(join(lobules, 'spt_quick.study.json'), 'utf8')) as {
        scene: string
        cells: { model: string }
        time: { end: number; outputs: number[] }
      }
      study.scene = join(lobules, study.scene)
      study.cells.model = join(lobules, study.cells.model)
      study.time.end = 600
      study.time.outputs = [0, 300, 600]
      const run = join(dir, 'run')
      const file = join(dir, 'run.study.json')
      await writeFile(file, JSON.stringify(study))
      const done = spawnSync(VOXSTRATA, ['run', file, '--out', run], {
        encoding: 'utf8',
        timeout: 120_000,
        env: { ...process.env, HWLOC_COMPONENTS: '-gl' },
      })
      expect(done.status, `${done.stdout}\n${done.stderr}`).toBe(0)

      const path = join(run, 'result.zarr')
      const source = await openZarrResult(`${server.url}${relative(dir, path)}`)
      const store = zarr.root(new FileSystemStore(path))
      const group = await zarr.open.v3(store, { kind: 'group' })
      const meta = group.attrs as unknown as ResultMeta
      expect(source.meta).toEqual(meta)
      expect(meta.written).toBe(3)
      const read = async (name: string) =>
        (await zarr.get(await zarr.open.v3(store.resolve(name), { kind: 'array' }))).data
      const chunk = async (name: string, t: number) =>
        (await zarr.get(await zarr.open.v3(store.resolve(name), { kind: 'array' }), [t, null])).data

      expectBitwise('time', source.times, (await read('time')) as Float64Array)
      expectBitwise('vertices', source.mesh.vertices, (await read('mesh/vertices')) as Float64Array)
      expect(source.mesh.dimension).toBe(2)
      expectBitwise('cells', source.mesh.cells, (await read('mesh/cells')) as Uint32Array)
      expectBitwise('element', source.mesh.element, (await read('mesh/element')) as BigUint64Array)
      expectBitwise(
        'cells/element',
        source.cellElement,
        (await read('cells/element')) as BigUint64Array,
      )
      const names = [...source.mesh.tags, ...source.mesh.facets].map((t) => t.name).sort()
      expect(names).toEqual(meta.tags.map((t) => t.name).sort())
      expect(source.mesh.facets.length).toBeGreaterThan(0)
      for (const tag of source.mesh.tags) {
        expect(meta.tags.find((t) => t.name === tag.name)?.dim).toBe(2)
        expectBitwise(tag.name, tag.cells, (await read(`mesh/tags/${tag.name}`)) as Uint32Array)
      }
      for (const tag of source.mesh.facets) {
        expect(meta.tags.find((t) => t.name === tag.name)?.dim).toBe(1)
        const stored = (await read(`mesh/facets/${tag.name}`)) as Uint32Array
        expectBitwise(tag.name, tag.vertices, stored)
      }
      expect(meta.fields.length).toBeGreaterThan(0)
      expect(meta.cell_values.length).toBeGreaterThan(0)
      for (let t = 0; t < meta.written; t++) {
        for (const { id } of meta.fields) {
          const values = await source.field(id, t)
          expectBitwise(
            `${id} at ${String(t)}`,
            values,
            (await chunk(`fields/${id}`, t)) as Float64Array,
          )
        }
        for (const name of meta.cell_values) {
          const values = await source.cells(name, t)
          expectBitwise(
            `${name} at ${String(t)}`,
            values,
            (await chunk(`cells/${name}`, t)) as Float64Array,
          )
        }
      }
      // voxstrata's extents are those of its frames
      expect(await expectExtentsOfTheFrames(source)).toBe(
        3 * (meta.fields.length + meta.cell_values.length),
      )
      // the run moved: S is not uniform at the last time
      const S = await source.field('S', 2)
      expect(Math.max(...S)).toBeGreaterThan(Math.min(...S))
    },
    180_000,
  )
})
