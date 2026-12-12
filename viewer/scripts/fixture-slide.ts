// Synthetic slide pyramids for the tests, in the two layouts the viewer reads (docs/viewer.md):
//
// - OME-Zarr 0.4 on Zarr v2 in the bioformats2raw layout of the slide data: the root names the
//   layout, series 0 is the image (axes t, c, z, y, x; one chunk per channel, blosc lz4 with
//   shuffle, `/` between the chunk indices) and series 1 a small uint16 "label image";
// - OME-Zarr 0.5 on Zarr v3, zstd: the image at the root, axes c, y, x (all channels in one
//   chunk), or y, x, c (interleaved).
//
// The pixels are the caller's (`pixel`), so a test knows what it should see; only the chunks the
// caller asks for are written (`chunk`), so that a pyramid of a slide's size stays small, the
// others reading as the fill value. Coarser levels halve the size, rounding down, as the slide
// data's do.
import { mkdir, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import FileSystemStore from '@zarrita/storage/fs'
import Blosc from 'numcodecs/blosc'
import * as zarr from 'zarrita'

export type Rgb = readonly [number, number, number]

export interface SlideFixture {
  /** `0.4`: Zarr v2, bioformats2raw; `0.5`: Zarr v3. */
  format: '0.4' | '0.5'
  /** 0.5 only: the channel axis last (y, x, c), the pixels interleaved. */
  interleaved?: boolean
  /** Level 0, `[rows, cols]`. */
  shape: [number, number]
  levels: number
  /** The pixels of a chunk along y and x. */
  tile: number
  um_per_px: number
  /** The name of the image. */
  name?: string
  /** The RGB bytes of pixel (`row`, `col`) of `level`. */
  pixel: (level: number, row: number, col: number) => Rgb
  /** Whether the chunk (`row`, `col`) of `level` is written (default: all). */
  chunk?: (level: number, row: number, col: number) => boolean
  /** The fill value of the arrays (default 0). */
  fill?: number
  /** Translations to write per level, um `[x, y]` (default: none, scales only). */
  translations?: (level: number) => [number, number]
  /** The root `voxstrata` attribute of a pyramid resampled onto another slide's frame. */
  registered?: {
    registered_to: string
    nonrigid_median_um?: number
    nonrigid_p95_um?: number
  }
}

/** The shape of `level`: level 0 halved `level` times, rounding down. */
export function levelShape(shape: [number, number], level: number): [number, number] {
  return [Math.floor(shape[0] / 2 ** level), Math.floor(shape[1] / 2 ** level)]
}

/** Writes the pyramid to `<dir>/<file>` (replacing one there); returns its path. */
export async function writeFixtureSlide(
  dir: string,
  file: string,
  options: SlideFixture,
): Promise<string> {
  const path = join(dir, file)
  await rm(path, { recursive: true, force: true })
  await mkdir(path, { recursive: true })
  if (options.format === '0.4') await writeV2(path, options)
  else await writeV3(path, options)
  return path
}

/** The datasets of the multiscale: scale (and translation) along `axes`. */
function datasets(options: SlideFixture, axes: string[]): unknown[] {
  return Array.from({ length: options.levels }, (_, k) => {
    const size = options.um_per_px * 2 ** k
    const transforms: Record<string, unknown>[] = [
      { type: 'scale', scale: axes.map((a) => (a === 'x' || a === 'y' ? size : 1)) },
    ]
    const t = options.translations?.(k)
    if (t) {
      transforms.push({
        type: 'translation',
        translation: axes.map((a) => (a === 'x' ? t[0] : a === 'y' ? t[1] : 0)),
      })
    }
    return { path: String(k), coordinateTransformations: transforms }
  })
}

function axisMeta(name: string): Record<string, string> {
  if (name === 'c') return { name, type: 'channel' }
  if (name === 't') return { name, type: 'time' }
  return name === 'z' ? { name, type: 'space' } : { name, type: 'space', unit: 'micrometer' }
}

/** The chunks of `level` to write: `[row, col]`. */
function chunksOf(options: SlideFixture, level: number): [number, number][] {
  const [rows, cols] = levelShape(options.shape, level)
  const out: [number, number][] = []
  for (let r = 0; r * options.tile < rows; r++) {
    for (let c = 0; c * options.tile < cols; c++) {
      if (options.chunk?.(level, r, c) ?? true) out.push([r, c])
    }
  }
  return out
}

/** The channels of chunk (`r`, `c`) of `level`, each `tile x tile` (padded with the fill value). */
function channelChunks(options: SlideFixture, level: number, r: number, c: number): Uint8Array[] {
  const { tile } = options
  const [rows, cols] = levelShape(options.shape, level)
  const out = [0, 1, 2].map(() => new Uint8Array(tile * tile).fill(options.fill ?? 0))
  const [red, green, blue] = out as [Uint8Array, Uint8Array, Uint8Array]
  for (let i = 0; i < tile && r * tile + i < rows; i++) {
    for (let j = 0; j < tile && c * tile + j < cols; j++) {
      const rgb = options.pixel(level, r * tile + i, c * tile + j)
      red[i * tile + j] = rgb[0]
      green[i * tile + j] = rgb[1]
      blue[i * tile + j] = rgb[2]
    }
  }
  return out
}

async function json(path: string, value: unknown): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  await writeFile(path, JSON.stringify(value, null, 2))
}

/** The blosc of the slide data: lz4 with byte shuffle (numcodecs does not export its enum). */
const BLOSC = {
  id: 'blosc',
  cname: 'lz4',
  clevel: 5,
  shuffle: 1,
  blocksize: 0,
} as unknown as Parameters<typeof Blosc.fromConfig>[0]

/** OME-Zarr 0.4 on Zarr v2, the bioformats2raw layout (as the slide data). */
async function writeV2(root: string, options: SlideFixture): Promise<void> {
  const blosc = Blosc.fromConfig(BLOSC)
  const compressor = { id: 'blosc', cname: 'lz4', shuffle: 1, clevel: 5, blocksize: 0 }
  const axes = ['t', 'c', 'z', 'y', 'x']
  await json(join(root, '.zgroup'), { zarr_format: 2 })
  await json(join(root, '.zattrs'), {
    'bioformats2raw.layout': 3,
    ...(options.registered ? { voxstrata: options.registered } : {}),
  })
  await json(join(root, 'OME/.zgroup'), { zarr_format: 2 })
  await json(join(root, 'OME/.zattrs'), { series: ['0', '1'] })

  const series = async (
    path: string,
    name: string,
    levels: { shape: [number, number]; chunks: [number, number] }[],
    dtype: '|u1' | '<u2',
    multiscale: unknown[],
  ) => {
    await json(join(root, path, '.zgroup'), { zarr_format: 2 })
    await json(join(root, path, '.zattrs'), {
      multiscales: [
        {
          axes: axes.map(axisMeta),
          datasets: multiscale,
          name,
          version: '0.4',
          type: 'gaussian',
          metadata: { method: 'synthetic' },
        },
      ],
      omero: {
        channels: ['FF0000', '00FF00', '0000FF'].map((color) => ({
          color,
          active: true,
          label: 'TL Brightfield',
          window: { min: 0, max: 255, start: 0, end: 255 },
        })),
      },
    })
    for (const [k, level] of levels.entries()) {
      await json(join(root, path, String(k), '.zarray'), {
        zarr_format: 2,
        shape: [1, 3, 1, ...level.shape],
        chunks: [1, 1, 1, ...level.chunks],
        dtype,
        fill_value: options.fill ?? 0,
        order: 'C',
        filters: null,
        compressor: { ...compressor, typesize: dtype === '|u1' ? 1 : 2 },
        dimension_separator: '/',
      })
      await json(join(root, path, String(k), '.zattrs'), {})
    }
  }

  const levels = Array.from({ length: options.levels }, (_, k) => ({
    shape: levelShape(options.shape, k),
    chunks: [options.tile, options.tile] as [number, number],
  }))
  await series('0', options.name ?? 'synthetic', levels, '|u1', datasets(options, axes))
  for (let k = 0; k < options.levels; k++) {
    for (const [r, c] of chunksOf(options, k)) {
      for (const [ch, channel] of channelChunks(options, k, r, c).entries()) {
        const bytes = await blosc.encode(channel)
        const file = join(root, '0', String(k), '0', String(ch), '0', String(r), String(c))
        await mkdir(dirname(file), { recursive: true })
        await writeFile(file, bytes)
      }
    }
  }

  // series 1: a label image, uint16 (to be ignored)
  const label = { shape: [40, 60] as [number, number], chunks: [40, 60] as [number, number] }
  const labelScale = [1, 1, 1, options.um_per_px * 50, options.um_per_px * 50]
  await series('1', 'label image', [label], '<u2', [
    { path: '0', coordinateTransformations: [{ type: 'scale', scale: labelScale }] },
  ])
  for (let ch = 0; ch < 3; ch++) {
    const data = new Uint16Array(40 * 60).fill(4000 + ch)
    const bytes = await Blosc.fromConfig(BLOSC).encode(new Uint8Array(data.buffer))
    const file = join(root, '1', '0', '0', String(ch), '0', '0', '0')
    await mkdir(dirname(file), { recursive: true })
    await writeFile(file, bytes)
  }
}

/** OME-Zarr 0.5 on Zarr v3, zstd. */
async function writeV3(root: string, options: SlideFixture): Promise<void> {
  const axes = options.interleaved ? ['y', 'x', 'c'] : ['c', 'y', 'x']
  const store = zarr.root(new FileSystemStore(root))
  await zarr.create(store, {
    attributes: {
      ome: {
        version: '0.5',
        multiscales: [
          {
            name: options.name ?? 'synthetic',
            axes: axes.map(axisMeta),
            datasets: datasets(options, axes),
          },
        ],
      },
      ...(options.registered ? { voxstrata: options.registered } : {}),
    },
  })
  const { tile } = options
  for (let k = 0; k < options.levels; k++) {
    const [rows, cols] = levelShape(options.shape, k)
    const shape = options.interleaved ? [rows, cols, 3] : [3, rows, cols]
    const array = await zarr.create(store.resolve(String(k)), {
      shape,
      chunkShape: options.interleaved ? [tile, tile, 3] : [3, tile, tile],
      dtype: 'uint8',
      codecs: [
        { name: 'bytes', configuration: {} },
        { name: 'zstd', configuration: { level: 3, checksum: false } },
      ],
      fillValue: options.fill ?? 0,
    })
    for (const [r, c] of chunksOf(options, k)) {
      const r0 = r * tile
      const c0 = c * tile
      const h = Math.min(tile, rows - r0)
      const w = Math.min(tile, cols - c0)
      const data = new Uint8Array(h * w * 3)
      for (let i = 0; i < h; i++) {
        for (let j = 0; j < w; j++) {
          const rgb = options.pixel(k, r0 + i, c0 + j)
          for (let ch = 0; ch < 3; ch++) {
            data[options.interleaved ? (i * w + j) * 3 + ch : ch * h * w + i * w + j] = rgb[ch] ?? 0
          }
        }
      }
      const rs = zarr.slice(r0, r0 + h)
      const cs = zarr.slice(c0, c0 + w)
      await zarr.set(array, options.interleaved ? [rs, cs, null] : [null, rs, cs], {
        data,
        shape: options.interleaved ? [h, w, 3] : [3, h, w],
        stride: options.interleaved ? [w * 3, 3, 1] : [h * w, w, 1],
      })
    }
  }
}

// The pyramids of the tests.

/** The pixel size of the slide data's level 0 (docs/contracts.md, Slide frame). */
export const SLIDE_UM_PER_PX = 0.2210677572676025

/**
 * The small pyramid of the spec: RGB, 1024 px, 3 levels, chunks of 256 (4 x 4 tiles at level 0).
 * Level 0 varies from pixel to pixel in all three channels, so that a seam or a shift shows;
 * the coarser levels are the means of 2 x 2 pixels of the finer, rounded.
 */
export const SMALL = { shape: [1024, 1024] as [number, number], levels: 3, tile: 256 }

/** The RGB images of the levels of `SMALL`, row-major. */
export function smallLevels(): { shape: [number, number]; rgb: Uint8Array }[] {
  const out: { shape: [number, number]; rgb: Uint8Array }[] = []
  const [rows, cols] = SMALL.shape
  const level0 = new Uint8Array(rows * cols * 3)
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const k = 3 * (i * cols + j)
      level0[k] = Math.round(128 + 90 * Math.sin(0.37 * j + 0.11 * i) + 30 * Math.sin(1.7 * i))
      level0[k + 1] = ((j * 7 + i * 13) % 200) + 30
      level0[k + 2] = Math.round(128 + 100 * Math.cos(0.23 * i - 0.05 * j) * Math.sin(0.9 * j))
    }
  }
  out.push({ shape: [rows, cols], rgb: level0 })
  for (let k = 1; k < SMALL.levels; k++) {
    const finer = out[k - 1]
    if (!finer) break
    const [fr, fc] = finer.shape
    const shape: [number, number] = [Math.floor(fr / 2), Math.floor(fc / 2)]
    const rgb = new Uint8Array(shape[0] * shape[1] * 3)
    for (let i = 0; i < shape[0]; i++) {
      for (let j = 0; j < shape[1]; j++) {
        for (let ch = 0; ch < 3; ch++) {
          const at = (y: number, x: number) => finer.rgb[3 * (y * fc + x) + ch] ?? 0
          const sum =
            at(2 * i, 2 * j) +
            at(2 * i, 2 * j + 1) +
            at(2 * i + 1, 2 * j) +
            at(2 * i + 1, 2 * j + 1)
          rgb[3 * (i * shape[1] + j) + ch] = Math.round(sum / 4)
        }
      }
    }
    out.push({ shape, rgb })
  }
  return out
}

/** `SMALL` in `format`, with the slide data's pixel size. */
export function smallSlide(format: '0.4' | '0.5', interleaved = false): SlideFixture {
  const levels = smallLevels()
  return {
    format,
    interleaved,
    ...SMALL,
    um_per_px: SLIDE_UM_PER_PX,
    name: 'small',
    pixel: (level, row, col) => {
      const { shape, rgb } = levels[level] ?? { shape: [0, 0], rgb: new Uint8Array() }
      const k = 3 * (row * shape[1] + col)
      return [rgb[k] ?? 0, rgb[k + 1] ?? 0, rgb[k + 2] ?? 0]
    },
  }
}

/**
 * A pyramid of a slide's size (that of the 281 mg slide, 26040 x 41945 px at the slide data's
 * pixel size, 9 levels, chunks of 1024) holding red marks of 8 x 8 level-0 pixels on a grey
 * background: one near each corner and one at the centre, each at a multiple of 8, so that it is
 * one pixel of level 3. Only the chunks holding a mark are written.
 */
export const MARKED = {
  shape: [26040, 41945] as [number, number],
  levels: 9,
  tile: 1024,
  size: 8,
  /** The level-0 pixel (row, col) of the top left of each mark. */
  marks: [
    [512, 512],
    [512, 41416],
    [25496, 512],
    [25496, 41416],
    [13016, 20968],
  ] as [number, number][],
  mark: [220, 20, 40] as Rgb,
  background: [236, 236, 236] as Rgb,
}

export function markedSlide(format: '0.4' | '0.5' = '0.4'): SlideFixture {
  const { size, marks, mark, background } = MARKED
  return {
    format,
    shape: MARKED.shape,
    levels: MARKED.levels,
    tile: MARKED.tile,
    um_per_px: SLIDE_UM_PER_PX,
    name: 'marked',
    pixel: (level, row, col) => {
      // the share of the level-k pixel which a mark covers, in level-0 pixels
      const f = 2 ** level
      let cover = 0
      for (const [r, c] of marks) {
        const dy = Math.min((row + 1) * f, r + size) - Math.max(row * f, r)
        const dx = Math.min((col + 1) * f, c + size) - Math.max(col * f, c)
        if (dy > 0 && dx > 0) cover += (dy * dx) / (f * f)
      }
      return [0, 1, 2].map((ch) =>
        Math.round((mark[ch] ?? 0) * cover + (background[ch] ?? 0) * (1 - cover)),
      ) as unknown as Rgb
    },
    chunk: (level, row, col) => {
      const f = 2 ** level
      const span = MARKED.tile * f
      return marks.some(
        ([r, c]) =>
          Math.floor(r / span) <= row &&
          row <= Math.floor((r + size - 1) / span) &&
          Math.floor(c / span) <= col &&
          col <= Math.floor((c + size - 1) / span),
      )
    },
  }
}

/**
 * Something like H&E-stained liver at `um` of the slide frame: pink cytoplasm with lighter
 * sinusoids between plates of cells, purple nuclei, deterministic.
 */
export function tissue(x: number, y: number): Rgb {
  // the nuclei: one per cell of a jittered grid of 14 um
  const cell = 14
  const gx = Math.floor(x / cell)
  const gy = Math.floor(y / cell)
  let nucleus = 0
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const a = gx + dx
      const b = gy + dy
      const cx = (a + 0.2 + 0.6 * hash(a, b, 1)) * cell
      const cy = (b + 0.2 + 0.6 * hash(a, b, 2)) * cell
      const r = 3 + 1.2 * hash(a, b, 3)
      const d = Math.hypot(x - cx, y - cy)
      nucleus = Math.max(nucleus, Math.min(Math.max((r + 0.6 - d) / 1.2, 0), 1))
    }
  }
  // the sinusoids: light streaks, wavy, about 22 um apart
  const wave = Math.sin((x + 9 * Math.sin(y / 31)) / 3.6 + y / 47)
  const sinusoid = Math.min(Math.max((wave - 0.72) / 0.2, 0), 1)
  const grain = 0.06 * (hash(Math.floor(x * 2), Math.floor(y * 2), 4) - 0.5)
  const pink: Rgb = [232, 150, 196]
  const light: Rgb = [246, 226, 238]
  const purple: Rgb = [92, 52, 140]
  return [0, 1, 2].map((ch) => {
    const base = (pink[ch] ?? 0) * (1 - sinusoid) + (light[ch] ?? 0) * sinusoid
    const v = base * (1 - nucleus) + (purple[ch] ?? 0) * nucleus
    return Math.round(Math.min(Math.max(v * (1 + grain), 0), 255))
  }) as unknown as Rgb
}

/** A number in [0, 1) of three integers, deterministic (an integer hash). */
function hash(a: number, b: number, c: number): number {
  let h = Math.imul(a | 0, 0x27d4eb2d) ^ Math.imul(b | 0, 0x165667b1) ^ Math.imul(c, 0x9e3779b1)
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b)
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35)
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296
}

/**
 * A tissue slide under the scene of `fixtureGrid` (fixture-result.ts, about 30000 to 30800 x
 * 20000 to 20400 um): 0.5 um pixels, 4 levels, chunks of 512, written only within `box` (um)
 * around the scene; the glass elsewhere reads as white (the fill value).
 */
export const TISSUE = {
  um_per_px: 0.5,
  levels: 4,
  tile: 512,
  box: { min: [29800, 19700] as [number, number], max: [31000, 20700] as [number, number] },
}

export function tissueSlide(format: '0.4' | '0.5' = '0.4'): SlideFixture {
  const { um_per_px, box, tile } = TISSUE
  const size = um_per_px
  return {
    format,
    shape: [Math.ceil(box.max[1] / size) + 64, Math.ceil(box.max[0] / size) + 64],
    levels: TISSUE.levels,
    tile,
    um_per_px,
    name: 'tissue',
    fill: 255,
    pixel: (level, row, col) => {
      // the centre of the pixel in the slide frame (docs/contracts.md, Slide frame)
      const f = 2 ** level
      return tissue((col * f + (f - 1) / 2) * size, (row * f + (f - 1) / 2) * size)
    },
    chunk: (level, row, col) => {
      const span = tile * 2 ** level * size
      return (
        (col + 1) * span > box.min[0] &&
        col * span < box.max[0] &&
        (row + 1) * span > box.min[1] &&
        row * span < box.max[1]
      )
    },
  }
}
