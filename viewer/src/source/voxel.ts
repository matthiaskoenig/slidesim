// The source of a result/3 store of the voxel engine (docs/methods/voxel/store.md): its images as
// the variables of the FEM viewer, its frame in um, the times written so far and each variable's
// range, all from the store's metadata (voxel/store/open.ts); the engine reads the bricks through
// the source's one opened store. A store a run is still writing grows through `refresh()`.
import { openVoxelStore, type OpenOptions } from '../../voxel/store/open'
import type { VoxelImage, VoxelMeta } from '../../voxel/store/meta'
import type { Box3 } from '../slice/plane'
import { fileTitle } from '../ui/format'
import type { LayerOption } from '../ui/types'
import { IN_MEMORY } from './location'
import type { SourceCaps, StoreLocation, VoxelSource } from './types'

/** The images of the imaging: the MRI and the CT. */
const IMAGING = ['mri', 'ct']
/** The properties of the steady perfusion: the pressure and the velocity's components. */
const FLOW = ['pressure', 'velocity_x', 'velocity_y', 'velocity_z']
/** The prefix of the images of the cells (`cells.ged`). */
const CELLS = 'cells.'

type Kind = LayerOption['kind']

/** The variable of an image: `ged` the field, `cells.ged` the cells', `mri` the imaging, ... */
function kindOf(image: VoxelImage): Kind {
  if (IMAGING.includes(image.name)) return 'imaging'
  if (image.kind === 'field') return image.name.startsWith(CELLS) ? 'cells' : 'field'
  return FLOW.includes(image.name) ? 'flow' : 'property'
}

/** The key of an image's variable: `field:ged`, `cells:ged`, `imaging:mri`, `flow:pressure`. */
function keyOf(image: VoxelImage): string {
  const kind = kindOf(image)
  return `${kind}:${kind === 'cells' ? image.name.slice(CELLS.length) : image.name}`
}

/**
 * The variables of a voxel store, as the FEM viewer groups its own: the fields, the cells', the
 * imaging, the perfusion's and the other properties, each in the store's order. A variable's id is
 * its image's name, as the URL names it (`cells.ged`).
 */
export function voxelLayers(meta: VoxelMeta): LayerOption[] {
  const order: Kind[] = ['field', 'cells', 'imaging', 'flow', 'property']
  const images = [...meta.fields, ...meta.properties]
  return order.flatMap((kind) =>
    images
      .filter((image) => kindOf(image) === kind)
      .map((image) => ({
        key: keyOf(image),
        kind,
        id: image.name,
        units: image.units ?? image.info?.units ?? '',
        ...(image.info ? { hint: image.info.long_name } : {}),
      })),
  )
}

/**
 * The number of output times written: the leading times at which every field has a level
 * written (a store a run is still writing).
 */
function writtenOf(meta: VoxelMeta): number {
  const T = meta.times.length
  for (let t = 0; t < T; t++) {
    if (!meta.fields.every((f) => f.levels.some((l) => l.ranges[t] != null))) return t
  }
  return T
}

/**
 * The finest level of `image` written at every time of the `written` first (a property: the
 * finest with a range); undefined where none is.
 */
function finestEverywhere(image: VoxelImage, written: number): number | undefined {
  if (image.kind === 'property') {
    const level = image.levels.findIndex((l) => l.ranges[0] != null)
    return level < 0 ? undefined : level
  }
  if (written === 0) return undefined
  const level = image.levels.findIndex((l) => l.ranges.slice(0, written).every((r) => r != null))
  return level < 0 ? undefined : level
}

/** The box of the grid, um; a flat grid (one voxel along z) is 2D, its z from 0 to 0. */
function boxOf(meta: VoxelMeta): Box3 {
  const { minUm, voxelUm, dims } = meta.grid
  const max = minUm.map((m, a) => m + (dims[a] ?? 0) * voxelUm) as [number, number, number]
  if (dims[2] === 1) return { min: [minUm[0], minUm[1], 0], max: [max[0], max[1], 0] }
  return { min: [...minUm], max }
}

/**
 * The study's name in words: from the record of the run, else the store's own name (the folder
 * holding a `result.zarr`).
 */
function titleOf(meta: VoxelMeta): string {
  const study = meta.provenance?.simulation?.study.name
  if (study) return fileTitle(study)
  if (meta.href === IN_MEMORY) return meta.href
  const parts = meta.href.split(/[?#]/)[0]?.split('/').filter(Boolean) ?? []
  const last = parts.pop() ?? meta.href
  return last === 'result.zarr' ? (parts.pop() ?? last) : last.replace(/\.zarr$/, '')
}

/** Opens the result/3 store at `location` as a source; rejects naming it where it is not one. */
export async function openVoxelSource(
  location: StoreLocation,
  options: Pick<OpenOptions, 'fetch' | 'root'> = {},
): Promise<VoxelSource> {
  const store = await openVoxelStore(location, options)
  const { meta } = store
  const layers = voxelLayers(meta)
  const images = new Map(layers.map((l) => [l.key, l.id]))
  const properties = new Set(meta.properties.map((p) => p.name))
  const caps: SourceCaps = {
    edges: true,
    // no tag image of a store is read yet
    tags: false,
    flow: FLOW.every((name) => properties.has(name)),
    vessels: meta.vessels,
    slide: false,
    levels: true,
  }
  const listeners = new Set<() => void>()
  let refreshing = Promise.resolve()

  const imageOf = (key: string): string => {
    const name = images.get(key)
    if (name === undefined) throw new Error(`the store at ${meta.href} has no variable ${key}`)
    return name
  }

  return {
    kind: 'voxel',
    location,
    href: meta.href,
    // the record of the run names the study: it may come with a later refresh
    get title() {
      return titleOf(store.meta)
    },
    dimension: meta.grid.dims[2] === 1 ? 2 : 3,
    box: boxOf(meta),
    times: Float64Array.from(meta.times),
    caps,
    store,
    get meta() {
      return store.meta
    },
    layers: () => layers,
    written: () => writtenOf(store.meta),
    imageOf,
    extent(key, t) {
      const name = images.get(key)
      const image = [...store.meta.fields, ...store.meta.properties].find((i) => i.name === name)
      if (!image) return undefined
      const written = writtenOf(store.meta)
      const level = finestEverywhere(image, written)
      const ranges = level === undefined ? undefined : image.levels[level]?.ranges
      if (!ranges) return undefined
      if (image.kind === 'property') return ranges[0] ?? undefined
      if (t !== 'all') return t < written ? (ranges[t] ?? undefined) : undefined
      let lo = Infinity
      let hi = -Infinity
      for (const r of ranges.slice(0, written)) {
        if (!r) continue
        lo = Math.min(lo, r[0])
        hi = Math.max(hi, r[1])
      }
      return lo <= hi ? [lo, hi] : undefined
    },
    vessels: () => store.vessels(),
    // one read of the totals is shared by every caller: an abort leaves it running for the others
    async totals(signal) {
      signal?.throwIfAborted()
      const totals = await store.totals()
      signal?.throwIfAborted()
      return totals
    },
    // an abort rejects, as every read of a source does, never throws
    record: (signal) =>
      Promise.resolve().then(() => {
        signal?.throwIfAborted()
        const provenance = store.meta.provenance
        if (!provenance) return null
        return {
          kind: 'voxel' as const,
          provenance,
          inputUrl: (path: string) => store.inputUrl(path),
          input: (path: string) => store.input(path),
        }
      }),
    on(_event, fn) {
      listeners.add(fn)
      return () => {
        listeners.delete(fn)
      }
    },
    refresh() {
      // one refresh at a time: a second waits for the first and reads again, so that each growth
      // is told once
      const run = refreshing.then(async () => {
        if (await store.refresh()) for (const fn of [...listeners]) fn()
      })
      refreshing = run.catch(() => undefined)
      return run
    },
  }
}
