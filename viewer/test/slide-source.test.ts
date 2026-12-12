import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import {
  levelShape,
  SLIDE_UM_PER_PX,
  SMALL,
  smallLevels,
  smallSlide,
  writeFixtureSlide,
  type SlideFixture,
} from '../scripts/fixture-slide'
import {
  chooseLevel,
  openSlide,
  registeredNote,
  registrationOf,
  shownSlideName,
  slideMismatch,
  tilesInBox,
  type SlideSource,
  type SlideTile,
} from '../src/source/slide'
import { serve, type Served } from '../scripts/serve'

const S = SLIDE_UM_PER_PX
/** The no-break space the viewer puts between a number and its unit. */
const NBSP = '\u00a0'
const LEVELS = smallLevels()

let dir: string
let server: Served
/** Holds a response of the server until it resolves, by the path; a test sets it. */
let hold: (path: string) => Promise<void> = () => Promise.resolve()

/** A pixel of every level of an odd-sized pyramid: level, row and col in its bytes. */
const odd: SlideFixture = {
  format: '0.5',
  interleaved: true,
  shape: [300, 500],
  levels: 2,
  tile: 256,
  um_per_px: 0.5,
  pixel: (level, row, col) => [level * 100 + (row % 100), row % 256, col % 256],
}

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-slide-'))
  await writeFixtureSlide(dir, 'v2.zarr', smallSlide('0.4'))
  await writeFixtureSlide(dir, 'v3.zarr', smallSlide('0.5'))
  await writeFixtureSlide(dir, 'odd.zarr', odd)
  // as the slide data: the series by the scanner's name, the store by the slide's
  await writeFixtureSlide(dir, 'mouse_slide.ome.zarr', { ...smallSlide('0.4'), name: "'Scene 1'" })
  await writeFixtureSlide(dir, 'another.zarr', { ...smallSlide('0.5'), name: 'another' })
  await writeFixtureSlide(dir, 'translated.zarr', {
    ...odd,
    translations: (k) => [10 + 0.25 * k, -4 + 2 * k],
  })
  // a sibling stain resampled onto the frame of the slide `small`, as a registered pyramid is
  await writeFixtureSlide(dir, 'sibling_on_small.zarr', {
    ...smallSlide('0.5'),
    name: 'sibling',
    registered: { registered_to: 'small', nonrigid_median_um: 23.3, nonrigid_p95_um: 50.4 },
  })
  // one which names a frame of its own, which is not the result's
  await writeFixtureSlide(dir, 'sibling_on_other.zarr', {
    ...smallSlide('0.5'),
    name: 'sibling',
    registered: { registered_to: 'other' },
  })
  // a registered sibling whose store is named after the frame, as a careless copy would be
  await writeFixtureSlide(dir, 'small.zarr', {
    ...smallSlide('0.5'),
    name: 'sibling',
    registered: { registered_to: 'small' },
  })
  // the same on Zarr v2, where the root carries it and the series carries the image
  await writeFixtureSlide(dir, 'sibling_v2.zarr', {
    ...smallSlide('0.4'),
    name: 'sibling',
    registered: { registered_to: 'small', nonrigid_median_um: 23.3 },
  })
  server = await serve(dir, { before: (path) => hold(path) })
}, 60_000)

afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** Counts the requests of the source. */
function counting(): { fetch: (request: Request) => Promise<Response>; paths: string[] } {
  const paths: string[] = []
  return {
    paths,
    fetch: (request) => {
      paths.push(new URL(request.url).pathname)
      return fetch(request)
    },
  }
}

/** The RGBA bytes `SMALL`'s `level` has in its tile (`row`, `col`). */
function expectedTile(level: number, row: number, col: number): Uint8Array {
  const { shape, rgb } = LEVELS[level] ?? { shape: [0, 0], rgb: new Uint8Array() }
  const t = SMALL.tile
  const rows = Math.min(t, shape[0] - row * t)
  const cols = Math.min(t, shape[1] - col * t)
  const out = new Uint8Array(rows * cols * 4)
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const k = 3 * ((row * t + i) * shape[1] + col * t + j)
      out.set([rgb[k] ?? 0, rgb[k + 1] ?? 0, rgb[k + 2] ?? 0, 255], 4 * (i * cols + j))
    }
  }
  return out
}

function expectSmall(slide: Awaited<ReturnType<typeof openSlide>>): void {
  expect(slide.name).toBe('small')
  expect(slide.channels).toBe(3)
  expect(slide.rgb).toBe(true)
  expect(slide.levels.map((l) => l.um_per_px)).toEqual([S, 2 * S, 4 * S])
  expect(slide.levels.map((l) => l.shape)).toEqual([
    [1024, 1024],
    [512, 512],
    [256, 256],
  ])
  expect(slide.levels.map((l) => l.tile)).toEqual([
    [256, 256],
    [256, 256],
    [256, 256],
  ])
  // the coarse levels are centred on the level-0 pixels they cover (docs/contracts.md)
  expect(slide.levels.map((l) => l.origin_um)).toEqual([
    [0, 0],
    [0.5 * S, 0.5 * S],
    [1.5 * S, 1.5 * S],
  ])
}

describe('SlideSource', () => {
  test('reads_ome_zarr_04_bioformats2raw', async () => {
    const { fetch, paths } = counting()
    const slide = await openSlide(`${server.url}v2.zarr`, { fetch })
    expect(slide.version).toBe('0.4')
    expectSmall(slide)
    // series 0 only: the label image of series 1 is never read
    expect(paths.filter((p) => p.startsWith('/v2.zarr/1/'))).toEqual([])
    const opened = paths.length
    for (const [level, row, col] of [
      [0, 2, 1],
      [1, 1, 0],
      [2, 0, 0],
    ] as const) {
      const tile = await slide.tile(level, row, col)
      expect({ rows: tile.rows, cols: tile.cols }).toEqual({ rows: 256, cols: 256 })
      expect(Buffer.from(tile.data).equals(Buffer.from(expectedTile(level, row, col)))).toBe(true)
    }
    // a tile is its three channel chunks (t, c, z of size 1), and nothing else
    expect(paths.slice(opened)).toEqual(
      [
        [0, 2, 1],
        [1, 1, 0],
        [2, 0, 0],
      ].flatMap(([l, r, c]) =>
        [0, 1, 2].map(
          (ch) => `/v2.zarr/0/${String(l)}/0/${String(ch)}/0/${String(r)}/${String(c)}`,
        ),
      ),
    )
  })

  test('reads_ome_zarr_05', async () => {
    const { fetch, paths } = counting()
    const slide = await openSlide(`${server.url}v3.zarr/`, { fetch })
    expect(slide.version).toBe('0.5')
    expectSmall(slide)
    const opened = paths.length
    const tile = await slide.tile(0, 3, 3)
    expect(Buffer.from(tile.data).equals(Buffer.from(expectedTile(0, 3, 3)))).toBe(true)
    // all channels in one chunk
    expect(paths.slice(opened)).toEqual(['/v3.zarr/0/c/0/3/3'])
  })

  test('reads_interleaved_rgb_and_the_border_tiles', async () => {
    const slide = await openSlide(`${server.url}odd.zarr`)
    expect(slide.levels.map((l) => l.shape)).toEqual([levelShape(odd.shape, 0), [150, 250]])
    const check = (tile: SlideTile, r0: number, c0: number) => {
      for (const [i, j] of [
        [0, 0],
        [tile.rows - 1, tile.cols - 1],
        [7, 3],
      ] as const) {
        const k = 4 * (i * tile.cols + j)
        const want = odd.pixel(tile.level, r0 + i, c0 + j)
        expect([...tile.data.subarray(k, k + 4)]).toEqual([...want, 255])
      }
    }
    // the last row and col of level 0 are less than a tile
    const corner = await slide.tile(0, 1, 1)
    expect([corner.rows, corner.cols]).toEqual([44, 244])
    check(corner, 256, 256)
    const coarse = await slide.tile(1, 0, 0)
    expect([coarse.rows, coarse.cols]).toEqual([150, 250])
    check(coarse, 0, 0)
    await expect(slide.tile(0, 2, 0)).rejects.toThrow('has no tile (2, 0)')
  })

  test('applies_translations_relative_to_level_0', async () => {
    const slide = await openSlide(`${server.url}translated.zarr`)
    expect(slide.levels[0]?.origin_um).toEqual([0, 0])
    expect(slide.levels[1]?.origin_um[0]).toBeCloseTo(0.25, 12)
    expect(slide.levels[1]?.origin_um[1]).toBeCloseTo(2, 12)
  })

  test('a_tile_load_can_be_aborted', async () => {
    const slide = await openSlide(`${server.url}v3.zarr`)
    // before it starts: no request
    const before = new AbortController()
    before.abort()
    await expect(slide.tile(0, 0, 0, before.signal)).rejects.toThrow(/abort/i)
    // in flight: the request arrived and its response is held, then the load is cancelled
    let arrived: () => void = () => undefined
    const reached = new Promise<void>((done) => (arrived = done))
    let release: () => void = () => undefined
    const released = new Promise<void>((done) => (release = done))
    hold = (path) => {
      if (path !== '/v3.zarr/0/c/0/1/1') return Promise.resolve()
      arrived()
      return released
    }
    try {
      const controller = new AbortController()
      const load = slide.tile(0, 1, 1, controller.signal)
      await reached
      controller.abort()
      await expect(load).rejects.toThrow(/abort/i)
    } finally {
      release()
      hold = () => Promise.resolve()
    }
  })

  test('level_choice_follows_the_screen', () => {
    const levels = [{ um_per_px: S }, { um_per_px: 2 * S }, { um_per_px: 4 * S }]
    // the coarsest level whose pixel is not coarser than the screen's
    expect(chooseLevel(levels, 0.01)).toBe(0)
    expect(chooseLevel(levels, S)).toBe(0)
    expect(chooseLevel(levels, 1.999 * S)).toBe(0)
    expect(chooseLevel(levels, 2 * S)).toBe(1)
    expect(chooseLevel(levels, 3.9 * S)).toBe(1)
    expect(chooseLevel(levels, 4 * S)).toBe(2)
    expect(chooseLevel(levels, 1000)).toBe(2)
  })

  test('tiles_in_a_box', () => {
    const level = {
      path: '1',
      um_per_px: 2,
      shape: [100, 300] as [number, number],
      tile: [32, 64] as [number, number],
      origin_um: [0.5, 0.5] as [number, number],
    }
    // pixel j covers [0.5 + 2 j - 1, 0.5 + 2 j + 1): x 0 to 130 um is pixels 0 to 64 (tiles 0, 1)
    expect(tilesInBox(level, { min: [0, 0], max: [130, 63] })).toEqual({
      cols: [0, 2],
      rows: [0, 1],
    })
    // the box ends on a pixel edge: the pixel beyond is not in it
    expect(tilesInBox(level, { min: [0, 0], max: [127.5, 63.5] })).toEqual({
      cols: [0, 1],
      rows: [0, 1],
    })
    // outside the image: no tiles
    expect(tilesInBox(level, { min: [-50, -50], max: [-10, -10] })).toEqual({
      cols: [0, 0],
      rows: [0, 0],
    })
    expect(tilesInBox(level, { min: [-1e6, -1e6], max: [1e6, 1e6] })).toEqual({
      cols: [0, 5],
      rows: [0, 4],
    })
  })

  test('slide_mismatch_is_refused', async () => {
    const slide = await openSlide(`${server.url}v2.zarr`)
    expect(slideMismatch({ slide: { name: 'small', um_per_px: S } }, slide)).toBeUndefined()
    expect(slideMismatch({ slide: { name: 'other', um_per_px: 0.25 } }, slide)).toBe(
      `the slide at ${server.url}v2.zarr has level-0 pixels of ${String(S)} um, not the 0.25 um ` +
        "of the scene's slide other, so it is not shown",
    )
    expect(slideMismatch({}, slide)).toBe(
      'the result has no slide frame (its scene is not made from a slide), so the slide at ' +
        `${server.url}v2.zarr is not shown`,
    )
  })

  test('a_slide_of_another_name_is_refused', async () => {
    // the pixel size of the result's slide, another name
    const another = await openSlide(`${server.url}another.zarr`)
    expect([another.name, another.storeName]).toEqual(['another', 'another'])
    expect(slideMismatch({ slide: { name: 'small', um_per_px: S } }, another)).toBe(
      `the slide at ${server.url}another.zarr is named another, the result's slide small, so it ` +
        'is not shown',
    )
    // the slide data: the multiscale's name is the scanner's, the store's the slide's
    const data = await openSlide(`${server.url}mouse_slide.ome.zarr/`)
    expect([data.name, data.storeName]).toEqual(['Scene 1', 'mouse_slide'])
    const mine = { slide: { name: 'mouse_slide', um_per_px: S } }
    expect(slideMismatch(mine, data)).toBeUndefined()
    expect(shownSlideName(mine, data)).toBe('mouse_slide')
    expect(slideMismatch({ slide: { name: 'mouse_other', um_per_px: S } }, data)).toBe(
      `the slide at ${server.url}mouse_slide.ome.zarr is named Scene 1 (its store ` +
        "mouse_slide), the result's slide mouse_other, so it is not shown",
    )
    // by the multiscale's name: a store of another file name
    const small = await openSlide(`${server.url}v2.zarr`)
    expect([small.name, small.storeName]).toEqual(['small', 'v2'])
    expect(shownSlideName({ slide: { name: 'small', um_per_px: S } }, small)).toBe('small')
  })

  test('what_a_registration_says_and_what_is_left_out', () => {
    const parse = (fields: unknown) => registrationOf({ voxstrata: fields })
    const note = (fields: unknown) =>
      registeredNote({ registered: parse(fields) } as unknown as SlideSource)
    // the frame is trimmed, and anything which is not a non-empty name is no registration at all
    expect(parse({ registered_to: '  he  ' })).toEqual({ to: 'he' })
    for (const bad of [5, '', '   ', null, undefined, ['he']]) {
      expect(parse({ registered_to: bad }), String(bad)).toBeUndefined()
    }
    expect(parse(undefined)).toBeUndefined()
    // the residuals are shown to a tenth of a um, rounded half up
    expect(note({ registered_to: 'he', nonrigid_median_um: 23.35 })?.short).toBe(
      `registered, median 23.4${NBSP}µm`,
    )
    expect(note({ registered_to: 'he', nonrigid_median_um: 0.04 })?.short).toBe(
      `registered, median 0${NBSP}µm`,
    )
    // a residual is a distance: what is not one is left out, and the frame is still read
    for (const bad of [-1, Number.NaN, Infinity, '23.3', null]) {
      expect(parse({ registered_to: 'he', nonrigid_median_um: bad }), String(bad)).toEqual({
        to: 'he',
      })
    }
    expect(note({ registered_to: 'he' })).toEqual({
      short: 'registered',
      full: 'registered to he',
    })
  })

  test('a_registered_sibling_keeps_its_name_even_in_a_store_named_after_the_frame', async () => {
    // the store is `small.zarr`, which is the result's slide; its pixels are the sibling's, so
    // naming it after the frame would label a stain as the one the result was meshed from
    const sibling = await openSlide(`${server.url}small.zarr`)
    expect(sibling.storeName).toBe('small')
    const mine = { slide: { name: 'small', um_per_px: S } }
    expect(slideMismatch(mine, sibling)).toBeUndefined()
    expect(shownSlideName(mine, sibling)).toBe('sibling')
  })

  test('the_registration_is_read_off_the_root_of_a_bioformats2raw_store', async () => {
    // the image of such a store is its series 0, whose attributes are the multiscale's; what the
    // registration says is the root's, so the series must not take it away
    const sibling = await openSlide(`${server.url}sibling_v2.zarr`)
    expect(sibling.version).toBe('0.4')
    expect(sibling.registered).toEqual({ to: 'small', median_um: 23.3 })
    expect(slideMismatch({ slide: { name: 'small', um_per_px: S } }, sibling)).toBeUndefined()
  })

  test('a_slide_registered_onto_the_result_slide_is_shown', async () => {
    const sibling = await openSlide(`${server.url}sibling_on_small.zarr`)
    expect([sibling.name, sibling.storeName]).toEqual(['sibling', 'sibling_on_small'])
    expect(sibling.registered).toEqual({ to: 'small', median_um: 23.3, p95_um: 50.4 })
    // neither its name nor its store's is the result's slide: the frame it declares is
    const mine = { slide: { name: 'small', um_per_px: S } }
    expect(slideMismatch(mine, sibling)).toBeUndefined()
    // and it keeps its own name, so a stain is never labelled as the slide it lies on
    expect(shownSlideName(mine, sibling)).toBe('sibling')
  })

  test('a_registered_slide_says_what_it_is_beside_its_name', async () => {
    const sibling = await openSlide(`${server.url}sibling_on_small.zarr`)
    expect(registeredNote(sibling)).toEqual({
      short: 'registered, median 23.3\u00a0µm',
      full: 'registered to small, median 23.3\u00a0µm, p95 50.4\u00a0µm',
    })
    // without residuals it still says what it is, and a slide of its own says nothing
    const bare = await openSlide(`${server.url}sibling_on_other.zarr`)
    expect(registeredNote(bare)).toEqual({ short: 'registered', full: 'registered to other' })
    expect(registeredNote(await openSlide(`${server.url}v2.zarr`))).toBeUndefined()
  })

  test('a_slide_registered_onto_another_frame_is_refused', async () => {
    const elsewhere = await openSlide(`${server.url}sibling_on_other.zarr`)
    expect(elsewhere.registered).toEqual({ to: 'other' })
    expect(slideMismatch({ slide: { name: 'small', um_per_px: S } }, elsewhere)).toBe(
      `the slide at ${server.url}sibling_on_other.zarr is named sibling (its store ` +
        "sibling_on_other), registered to other, the result's slide small, so it is not shown",
    )
  })

  test('a_registered_slide_still_needs_the_pixel_size_of_the_frame', async () => {
    const sibling = await openSlide(`${server.url}sibling_on_small.zarr`)
    expect(slideMismatch({ slide: { name: 'small', um_per_px: 0.25 } }, sibling)).toBe(
      `the slide at ${server.url}sibling_on_small.zarr has level-0 pixels of ${String(S)} um, ` +
        "not the 0.25 um of the scene's slide small, so it is not shown",
    )
  })

  test('what_is_not_a_slide_says_so', async () => {
    await expect(openSlide(`${server.url}none.zarr`)).rejects.toThrow(
      `no OME-Zarr image at ${server.url}none.zarr (no zarr.json or .zattrs)`,
    )
    await expect(openSlide('http://127.0.0.1:9/x.zarr')).rejects.toThrow(
      'the URL is unreachable, or its server does not let this page read it (CORS)',
    )
  })
})
