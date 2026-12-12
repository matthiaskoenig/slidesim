// The source of a slide pyramid: an OME-Zarr image read over HTTP with zarrita, either OME-Zarr
// 0.4 on Zarr v2 (the bioformats2raw layout of the slide data: series 0 is the image, the other
// series, such as the label image, are ignored) or OME-Zarr 0.5 on Zarr v3. Opening reads the
// metadata of the image and of its levels; after that, one tile is the chunks of one region of
// one level (one per channel where the channels are chunked apart), and nothing else loads.
//
// Its levels are placed in the slide frame of docs/contracts.md: um = level-0 pixel index times
// the level-0 pixel size, at the pixel centre. A coarser level k of factor f (its pixel f times as
// large) is placed by the pyramid's geometry: its pixel j covers the level-0 pixels j f to
// j f + f - 1, so it is centred at (j f + (f - 1) / 2) level-0 pixels. Writers give coarser
// levels a scale only (bioformats2raw does), which says nothing about that offset; where the
// metadata does give translations, they are applied instead, relative to level 0's.
import { indexFetch } from './index-fetch'
import * as zarr from 'zarrita'
import type { SlideMeta } from './types'

/** A level of the pyramid, from the finest (level 0) to the coarsest. */
export interface SlideLevel {
  /** The path of its array in the store, relative to the root. */
  path: string
  /** The size of its pixel, um (square pixels). */
  um_per_px: number
  /** Its pixels, `[rows, cols]`. */
  shape: [number, number]
  /** The pixels of one tile (its chunks along y and x), `[rows, cols]`. */
  tile: [number, number]
  /** The centre of its pixel (row 0, col 0) in the slide frame, um `[x, y]`. */
  origin_um: [number, number]
}

/** One tile of a level: its pixels as RGBA bytes, row-major, the alpha 255. */
export interface SlideTile {
  level: number
  row: number
  col: number
  /** Its pixels: the tile's size, less at the right and bottom border of the level. */
  rows: number
  cols: number
  data: Uint8Array
}

/**
 * Where a pyramid was resampled onto another slide's frame: the root attribute `voxstrata` of a
 * store written by registering one stain onto another (slideviz writes the rigid matrix of the
 * sidecar and then its non-rigid field). Its pixels are the other slide's, so a result of that
 * slide's frame may show it, under its own name.
 */
export interface Registered {
  /** The name of the slide whose frame its pixels lie on (`registered_to`). */
  to: string
  /** The median of the non-rigid residual in um, where the writer recorded one. */
  median_um?: number
  /** The 95th percentile of the non-rigid residual, um. */
  p95_um?: number
}

export interface SlideSource {
  /** The URL of the store (absolute). */
  readonly url: string
  /** The name of the image: the multiscale's, else `storeName`. */
  readonly name: string
  /** The last part of the URL without `.ome.zarr` or `.zarr`: the slide data's `<slide>.zarr`. */
  readonly storeName: string
  /** The OME-Zarr version: `0.4` or `0.5`. */
  readonly version: string
  /** The frame it was resampled onto, where it says so; `undefined` is a slide of its own. */
  readonly registered?: Registered
  /** The levels, finest first, each coarser than the one before. */
  readonly levels: readonly SlideLevel[]
  /** The channels of the image: 3 (RGB) or 1 (grey). */
  readonly channels: number
  /** Whether the channels are red, green and blue (else one grey channel, in its window). */
  readonly rgb: boolean
  /** The tile at (`row`, `col`) of the tile grid of `level`. */
  tile(level: number, row: number, col: number, signal?: AbortSignal): Promise<SlideTile>
}

export interface SlideOptions {
  /** The fetch of every request of the store (to count, authenticate or remap them). */
  fetch?: (request: Request) => Promise<Response>
}

/** Relative difference of pixel sizes taken as equal (x against y, the slide against a scene). */
export const PIXEL_SIZE_TOLERANCE = 1e-6

type Store = zarr.FetchStore
type ZarrVersion = 2 | 3

interface Axis {
  name: string
  type?: string
  unit?: string
}

interface Transform {
  type: string
  scale?: number[]
  translation?: number[]
  path?: string
}

interface Multiscale {
  version?: string
  name?: string
  axes?: (Axis | string)[]
  datasets?: { path?: string; coordinateTransformations?: Transform[] }[]
  coordinateTransformations?: Transform[]
}

interface Omero {
  channels?: { window?: { start?: number; end?: number } }[]
}

/** Micrometres per unit of the OME-Zarr length units; no unit is taken for micrometres. */
const UNITS: Record<string, number> = {
  micrometer: 1,
  nanometer: 1e-3,
  angstrom: 1e-4,
  millimeter: 1e3,
  centimeter: 1e4,
  meter: 1e6,
}

/**
 * Opens the OME-Zarr image at `url` (relative to the page in a browser). Rejects with a message
 * naming the store when it is missing, unreachable or of a layout the viewer does not read.
 */
export async function openSlide(url: string, options: SlideOptions = {}): Promise<SlideSource> {
  const href = absolute(url).replace(/\/+$/, '')
  // a shard's index by a suffix range, not by a HEAD's length: a host that gzips (GitHub Pages)
  // reports the gzipped length (docs/viewer.md)
  const store = new zarr.FetchStore(href, {
    useSuffixRequest: true,
    fetch: indexFetch(options.fetch),
  })
  const fail = (message: string) => new Error(`the slide at ${href}: ${message}`)

  // the version by the root's metadata: Zarr v3 (zarr.json), else v2 (.zattrs)
  let version: ZarrVersion = 3
  let attrs = await readAttrs(store, href, '', 3)
  if (attrs === undefined) {
    version = 2
    attrs = await readAttrs(store, href, '', 2)
  }
  if (attrs === undefined) throw new Error(`no OME-Zarr image at ${href} (no zarr.json or .zattrs)`)
  let ome = unwrap(attrs, version)
  // bioformats2raw: the image is series 0
  let base = ''
  if ('bioformats2raw.layout' in ome && !('multiscales' in ome)) {
    base = '0'
    const series = await readAttrs(store, href, base, version)
    if (series === undefined) throw fail('it has the bioformats2raw layout but no series 0')
    ome = unwrap(series, version)
  }
  const multiscales = ome.multiscales
  if (!Array.isArray(multiscales) || multiscales.length === 0) {
    throw fail('it has no multiscales (not an OME-Zarr image)')
  }
  const ms = multiscales[0] as Multiscale
  const declared: unknown = version === 3 ? (ome.version ?? ms.version) : ms.version
  const omeVersion = typeof declared === 'string' ? declared : JSON.stringify(declared)
  if (omeVersion !== '0.4' && omeVersion !== '0.5') {
    throw fail(`OME-Zarr version ${omeVersion}; the viewer reads 0.4 and 0.5`)
  }
  if ((omeVersion === '0.5') !== (version === 3)) {
    throw fail(`OME-Zarr ${omeVersion} on Zarr v${String(version)}`)
  }

  // the axes: y and x, at most one channel axis, the others (t, z) of size 1 and dropped
  const axes = (ms.axes ?? []).map((a) => (typeof a === 'string' ? { name: a } : a))
  if (axes.length < 2) throw fail('its multiscale has no axes')
  const find = (name: string) => axes.findIndex((a) => a.name === name)
  const y = find('y')
  const x = find('x')
  const c = axes.findIndex((a) => a.type === 'channel' || a.name === 'c')
  if (y < 0 || x < 0) throw fail(`its axes are ${names(axes)}, without y and x`)
  const unitOf = (axis: Axis | undefined) => {
    const factor = UNITS[axis?.unit ?? 'micrometer']
    if (factor === undefined) throw fail(`its axis ${axis?.name ?? ''} is in ${axis?.unit ?? ''}`)
    return factor
  }
  const unit = [unitOf(axes[x]), unitOf(axes[y])] as const

  const datasets = ms.datasets ?? []
  if (datasets.length === 0) throw fail('its multiscale has no datasets')
  const global = transformsOf(ms.coordinateTransformations, axes.length, fail)
  const placed = datasets.map((d, k) => {
    const own = transformsOf(d.coordinateTransformations, axes.length, fail)
    if (!own.scale) throw fail(`dataset ${String(k)} has no scale`)
    const scale = (i: number, axis: 0 | 1) =>
      (own.scale?.[i] ?? 1) * (global.scale?.[i] ?? 1) * unit[axis]
    const translation = (i: number, axis: 0 | 1) =>
      own.translation
        ? (own.translation[i] ?? 0) * (global.scale?.[i] ?? 1) * unit[axis]
        : undefined
    return {
      path: [base, d.path ?? String(k)].filter(Boolean).join('/'),
      scale: [scale(x, 0), scale(y, 1)] as const,
      translation: [translation(x, 0), translation(y, 1)] as const,
    }
  })

  // the arrays of the levels
  const arrays = await Promise.all(
    placed.map(async ({ path }) => {
      try {
        const location = zarr.root(store).resolve(path)
        return version === 3
          ? await zarr.open.v3(location, { kind: 'array' })
          : await zarr.open.v2(location, { kind: 'array', attrs: false })
      } catch (error) {
        throw fail(`cannot open its level ${path}: ${String(error)}`)
      }
    }),
  )
  const first = arrays[0]
  if (!first) throw fail('it has no levels')
  const channels = c >= 0 ? (first.shape[c] ?? 0) : 1
  const dtype = first.dtype
  if (channels !== 1 && channels !== 3) {
    throw fail(`it has ${String(channels)} channels; the viewer shows RGB (3) or grey (1)`)
  }
  if (dtype !== 'uint8' && !(dtype === 'uint16' && channels === 1)) {
    throw fail(`its pixels are ${dtype}; the viewer shows uint8 RGB and uint8 or uint16 grey`)
  }
  arrays.forEach((array, k) => {
    if (array.shape.length !== axes.length) {
      throw fail(
        `level ${String(k)} has ${String(array.shape.length)} dimensions, not the ${String(axes.length)} axes ${names(axes)}`,
      )
    }
    if (array.dtype !== dtype) throw fail(`level ${String(k)} is ${array.dtype}, level 0 ${dtype}`)
    array.shape.forEach((n, i) => {
      if (i === y || i === x) return
      const expected = i === c ? channels : 1
      if (n !== expected) {
        throw fail(
          `its axis ${axes[i]?.name ?? ''} has ${String(n)} entries; the viewer reads one image`,
        )
      }
    })
  })

  const s0 = placed[0]?.scale[0] ?? 0
  const t0 = placed[0]?.translation ?? [undefined, undefined]
  const translated = placed.some((p) => p.translation[0] !== undefined)
  const levels: SlideLevel[] = placed.map((p, k) => {
    const array = arrays[k]
    if (!array) throw fail(`level ${String(k)} is missing`)
    const [sx, sy] = p.scale
    if (!(sx > 0) || Math.abs(sx - sy) > PIXEL_SIZE_TOLERANCE * sx) {
      throw fail(`level ${String(k)} has pixels of ${String(sx)} x ${String(sy)} um, not square`)
    }
    const origin = (axis: 0 | 1): number => {
      if (k === 0) return 0
      if (translated) return (p.translation[axis] ?? 0) - (t0[axis] ?? 0)
      return ((sx / s0 - 1) / 2) * s0
    }
    return {
      path: p.path,
      um_per_px: sx,
      shape: [array.shape[y] ?? 0, array.shape[x] ?? 0],
      tile: [array.chunks[y] ?? 1, array.chunks[x] ?? 1],
      origin_um: [origin(0), origin(1)],
    }
  })
  levels.forEach((level, k) => {
    const finer = levels[k - 1]
    if (finer && !(level.um_per_px > finer.um_per_px)) {
      throw fail(`level ${String(k)} is not coarser than level ${String(k - 1)}`)
    }
  })

  const omero = ome.omero as Omero | undefined
  const window = greyWindow(dtype, omero)
  const storeName = storeNameOf(href)
  // an empty name is none
  const given = ms.name?.replace(/^'(.*)'$/, '$1')
  const name = given !== undefined && given !== '' ? given : storeName

  const registered = registrationOf(attrs)

  return {
    url: href,
    name,
    storeName,
    version: omeVersion,
    ...(registered ? { registered } : {}),
    levels,
    channels,
    rgb: channels === 3,
    async tile(level, row, col, signal) {
      const array = arrays[level]
      const info = levels[level]
      if (!array || !info) throw new Error(`${href} has no level ${String(level)}`)
      const [rows, cols] = info.shape
      const [th, tw] = info.tile
      const r0 = row * th
      const c0 = col * tw
      if (
        !Number.isInteger(row) ||
        !Number.isInteger(col) ||
        row < 0 ||
        col < 0 ||
        r0 >= rows ||
        c0 >= cols
      ) {
        throw new Error(
          `${href}: level ${String(level)} has no tile (${String(row)}, ${String(col)})`,
        )
      }
      const r1 = Math.min(r0 + th, rows)
      const c1 = Math.min(c0 + tw, cols)
      const selection = axes.map((_, i) =>
        i === y ? zarr.slice(r0, r1) : i === x ? zarr.slice(c0, c1) : i === c ? null : 0,
      )
      signal?.throwIfAborted()
      const chunk = await zarr.get(array, selection, signal ? { signal } : {})
      // the axes left: those of y, x and the channel, in the array's order
      const kept = axes.map((_, i) => i).filter((i) => i === y || i === x || i === c)
      const stride = (axis: number) => chunk.stride[kept.indexOf(axis)] ?? 0
      return {
        level,
        row,
        col,
        rows: r1 - r0,
        cols: c1 - c0,
        data: rgba(chunk.data as Uint8Array | Uint16Array, r1 - r0, c1 - c0, {
          y: stride(y),
          x: stride(x),
          c: c >= 0 ? stride(c) : 0,
          channels,
          window,
        }),
      }
    },
  }
}

/**
 * The level drawn at `umPerScreenPx` (um per device pixel): the coarsest whose pixel is not
 * coarser than the screen's, so that the slide is never magnified while a finer level is there;
 * level 0 when even its pixel is coarser. Levels finest first.
 */
export function chooseLevel(
  levels: readonly { um_per_px: number }[],
  umPerScreenPx: number,
): number {
  let chosen = 0
  levels.forEach((level, k) => {
    if (level.um_per_px <= umPerScreenPx * (1 + PIXEL_SIZE_TOLERANCE)) chosen = k
  })
  return chosen
}

/**
 * The tiles of `level` which a box of the slide frame (um) touches: rows and cols `[first, end)`.
 */
export function tilesInBox(
  level: SlideLevel,
  box: { min: readonly [number, number]; max: readonly [number, number] },
): { rows: [number, number]; cols: [number, number] } {
  const range = (axis: 0 | 1): [number, number] => {
    const n = axis === 0 ? level.shape[1] : level.shape[0]
    const t = axis === 0 ? level.tile[1] : level.tile[0]
    const o = level.origin_um[axis]
    const s = level.um_per_px
    // pixel j covers [o + (j - 1/2) s, o + (j + 1/2) s); the box's max is not inside it
    const first = Math.max(Math.floor((box.min[axis] - o) / s + 0.5), 0)
    const last = Math.min(Math.ceil((box.max[axis] - o) / s + 0.5) - 1, n - 1)
    if (last < first) return [0, 0]
    return [Math.floor(first / t), Math.floor(last / t) + 1]
  }
  return { cols: range(0), rows: range(1) }
}

/** The frame a pyramid says it was resampled onto (the root `voxstrata`), or `undefined`. */
export function registrationOf(attrs: Record<string, unknown>): Registered | undefined {
  const own = attrs.voxstrata
  if (!own || typeof own !== 'object') return undefined
  const fields = own as Record<string, unknown>
  const named = fields.registered_to
  // the frame is matched against a name, so a stray space around it would refuse the slide
  const to = typeof named === 'string' ? named.trim() : ''
  if (to === '') return undefined
  // a residual is a distance: anything negative, infinite or NaN is not one, and is left out
  // rather than shown (a writer must omit what it could not measure, see docs/contracts.md)
  const um = (value: unknown) =>
    typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined
  const median = um(fields.nonrigid_median_um)
  const p95 = um(fields.nonrigid_p95_um)
  return {
    to,
    ...(median === undefined ? {} : { median_um: median }),
    ...(p95 === undefined ? {} : { p95_um: p95 }),
  }
}

/** The last part of `href` without `.ome.zarr` or `.zarr` (and its percent escapes). */
function storeNameOf(href: string): string {
  const last = href.split('/').pop() ?? ''
  let decoded = last
  try {
    decoded = decodeURIComponent(last)
  } catch {
    // a malformed escape: the name as it is written
  }
  const name = decoded.replace(/\.ome\.zarr$|\.zarr$/i, '')
  return name === '' ? href : name
}

/**
 * Why `slide` is not shown under a result whose root attributes give `meta`, or `undefined` when
 * it is: the result must lie in a slide's frame, with the slide's level-0 pixel size, and the
 * slide must be the result's, by its name or its store's. Both count: the series of the
 * bioformats2raw stores of the slide data carry the scanner's names (`Scene 1`), their stores
 * the slide's (`mouse_apap_281mg_m1_he.zarr`); slides of one scanner share a pixel size.
 */
export function slideMismatch(meta: { slide?: SlideMeta }, slide: SlideSource): string | undefined {
  const frame = meta.slide
  if (!frame) {
    return (
      `the result has no slide frame (its scene is not made from a slide), so the slide at ` +
      `${slide.url} is not shown`
    )
  }
  const size = slide.levels[0]?.um_per_px ?? NaN
  if (!(Math.abs(size - frame.um_per_px) <= PIXEL_SIZE_TOLERANCE * frame.um_per_px)) {
    return (
      `the slide at ${slide.url} has level-0 pixels of ${String(size)} um, not the ` +
      `${String(frame.um_per_px)} um of the scene's slide ${frame.name}, so it is not shown`
    )
  }
  if (
    slide.name !== frame.name &&
    slide.storeName !== frame.name &&
    slide.registered?.to !== frame.name
  ) {
    const named =
      slide.name === slide.storeName ? slide.name : `${slide.name} (its store ${slide.storeName})`
    const onto = slide.registered ? `, registered to ${slide.registered.to}` : ''
    return (
      `the slide at ${slide.url} is named ${named}${onto}, the result's slide ${frame.name}, ` +
      `so it is not shown`
    )
  }
  return undefined
}

/**
 * How a slide resampled onto the result's frame is described beside its name: `short` for the
 * toolbar's row, which stays narrow, and `full` for its title and the About panel. A slide of its
 * own gets `undefined`, and nothing is shown.
 */
export function registeredNote(slide: SlideSource): { short: string; full: string } | undefined {
  const on = slide.registered
  if (!on) return undefined
  // the residuals are tenths of a um; a reader compares them with a lobule, not with a pixel
  const um = (value: number) => `${String(Math.round(value * 10) / 10)}\u00a0µm`
  const median = on.median_um === undefined ? '' : `, median ${um(on.median_um)}`
  const p95 = on.p95_um === undefined ? '' : `, p95 ${um(on.p95_um)}`
  return { short: `registered${median}`, full: `registered to ${on.to}${median}${p95}` }
}

/**
 * The name of `slide` under a result it is shown under: the store's name where the store is the
 * result's slide, otherwise the name the pyramid gives itself. A registered sibling always keeps
 * its own name, whatever its store is called, so that it is named as the stain it is and never as
 * the frame it was put on.
 */
export function shownSlideName(meta: { slide?: SlideMeta }, slide: SlideSource): string {
  if (slide.registered) return slide.name
  const frame = meta.slide?.name
  return frame !== undefined && slide.storeName === frame ? slide.storeName : slide.name
}

/** The pixels of a tile as RGBA bytes: RGB as they are, grey in its window. */
function rgba(
  data: Uint8Array | Uint16Array,
  rows: number,
  cols: number,
  layout: { y: number; x: number; c: number; channels: number; window: [number, number] },
): Uint8Array {
  const out = new Uint8Array(rows * cols * 4)
  const { y, x, c, channels, window } = layout
  const [lo, hi] = window
  const span = hi > lo ? 255 / (hi - lo) : 0
  let k = 0
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const at = i * y + j * x
      if (channels === 3) {
        out[k] = data[at] ?? 0
        out[k + 1] = data[at + c] ?? 0
        out[k + 2] = data[at + 2 * c] ?? 0
      } else {
        const v = Math.round(Math.min(Math.max(((data[at] ?? 0) - lo) * span, 0), 255))
        out[k] = v
        out[k + 1] = v
        out[k + 2] = v
      }
      out[k + 3] = 255
      k += 4
    }
  }
  return out
}

/** The window of a grey image: its omero window, else the range of its type. */
function greyWindow(dtype: string, omero: Omero | undefined): [number, number] {
  const max = dtype === 'uint16' ? 65535 : 255
  const window = omero?.channels?.[0]?.window
  const start = window?.start
  const end = window?.end
  if (typeof start === 'number' && typeof end === 'number' && end > start) return [start, end]
  return [0, max]
}

/** The scale and translation of a list of coordinate transformations. */
function transformsOf(
  list: Transform[] | undefined,
  n: number,
  fail: (message: string) => Error,
): { scale?: number[]; translation?: number[] } {
  const out: { scale?: number[]; translation?: number[] } = {}
  for (const t of list ?? []) {
    if (t.type === 'identity') continue
    if (t.type !== 'scale' && t.type !== 'translation') {
      throw fail(
        `a coordinate transformation of type ${t.type}; the viewer applies scale and translation`,
      )
    }
    const values = t.type === 'scale' ? t.scale : t.translation
    if (!Array.isArray(values) || values.length !== n || values.some((v) => !Number.isFinite(v))) {
      throw fail(`a ${t.type} which is not ${String(n)} numbers inline`)
    }
    out[t.type] = values
  }
  return out
}

function names(axes: Axis[]): string {
  return axes.map((a) => a.name).join(', ')
}

/** The OME attributes: under `ome` in OME-Zarr 0.5 (Zarr v3), at the top in 0.4. */
function unwrap(attrs: Record<string, unknown>, version: ZarrVersion): Record<string, unknown> {
  const ome = attrs.ome
  if (version === 3 && ome && typeof ome === 'object') return ome as Record<string, unknown>
  return attrs
}

/** The attributes of the group at `path`, or `undefined` when it has no metadata there. */
async function readAttrs(
  store: Store,
  href: string,
  path: string,
  version: ZarrVersion,
): Promise<Record<string, unknown> | undefined> {
  const key = `/${path ? `${path}/` : ''}${version === 3 ? 'zarr.json' : '.zattrs'}` as const
  let bytes: Uint8Array | undefined
  try {
    bytes = await store.get(key)
  } catch (error) {
    const reason =
      error instanceof TypeError
        ? 'the URL is unreachable, or its server does not let this page read it (CORS)'
        : String(error)
    throw new Error(`cannot read the slide at ${href}: ${reason}`, { cause: error })
  }
  if (!bytes) return undefined
  let json: unknown
  try {
    json = JSON.parse(new TextDecoder().decode(bytes))
  } catch {
    throw new Error(`the slide at ${href}: ${key.slice(1)} is not JSON`)
  }
  if (!json || typeof json !== 'object') return {}
  if (version === 2) return json as Record<string, unknown>
  const node = json as { zarr_format?: unknown; node_type?: unknown; attributes?: unknown }
  if (node.zarr_format !== 3 || node.node_type !== 'group') {
    throw new Error(`the slide at ${href}: ${key.slice(1)} is not that of a Zarr v3 group`)
  }
  return (node.attributes ?? {}) as Record<string, unknown>
}

/** `url` as an absolute URL: relative to the page in a browser. */
function absolute(url: string): string {
  const base = typeof location === 'undefined' ? undefined : location.href
  return new URL(url, base).href
}

/** The tiles a shared slide keeps once loaded, for a panel which asks a moment later. */
const RECENT_TILES = 24

/**
 * `source` with its tiles shared by the panels which draw it: a tile asked for while it loads
 * loads once, and is cancelled once none of them waits for it any more; the last
 * `RECENT_TILES` loaded are kept for a panel which asks a frame later. The other members are
 * `source`'s.
 */
export function shareTiles(source: SlideSource): SlideSource {
  interface Load {
    promise: Promise<SlideTile>
    controller: AbortController
    waiters: number
  }
  const loads = new Map<string, Load>()
  const recent = new Map<string, SlideTile>()
  const keep = (key: string, tile: SlideTile) => {
    recent.delete(key)
    recent.set(key, tile)
    for (const old of recent.keys()) {
      if (recent.size <= RECENT_TILES) break
      recent.delete(old)
    }
  }
  // the source itself, with its tiles taken over: a copy made field by field would leave behind
  // whatever is added to SlideSource later, and the panels would read it as absent
  return {
    ...source,
    tile(level, row, col, signal) {
      if (signal?.aborted) return Promise.reject(signal.reason as Error)
      const key = `${String(level)}/${String(row)}/${String(col)}`
      const hit = recent.get(key)
      if (hit) {
        keep(key, hit)
        return Promise.resolve(hit)
      }
      let load = loads.get(key)
      if (!load) {
        const controller = new AbortController()
        const started: Load = {
          controller,
          waiters: 0,
          promise: source.tile(level, row, col, controller.signal).then(
            (tile) => {
              if (loads.get(key) === started) loads.delete(key)
              keep(key, tile)
              return tile
            },
            (error: unknown) => {
              if (loads.get(key) === started) loads.delete(key)
              throw error
            },
          ),
        }
        load = started
        loads.set(key, load)
      }
      const own = load
      own.waiters++
      return new Promise<SlideTile>((resolve, reject) => {
        let settled = false
        const leave = () => {
          if (settled) return
          settled = true
          signal?.removeEventListener('abort', onAbort)
        }
        const onAbort = () => {
          if (settled) return
          leave()
          reject(signal?.reason as Error)
          if (--own.waiters === 0) {
            if (loads.get(key) === own) loads.delete(key)
            own.controller.abort()
          }
        }
        signal?.addEventListener('abort', onAbort)
        own.promise.then(
          (tile) => {
            if (settled) return
            leave()
            resolve(tile)
          },
          (error: unknown) => {
            if (settled) return
            leave()
            reject(error instanceof Error ? error : new Error(String(error)))
          },
        )
      })
    },
  }
}
