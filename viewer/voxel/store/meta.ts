// What the voxel viewer knows of a result/3 store before it reads a voxel
// (docs/methods/voxel/store.md): the grid, the output times, and per image (a field over time
// or a fixed property) its levels with their shapes and value ranges, all from the root's
// attributes and each level's `zarr.json`.

/** The voxel grid: its corner, the edge of a voxel, the voxels along x, y and z. */
export interface VoxelGrid {
  minUm: [number, number, number]
  voxelUm: number
  dims: [number, number, number]
}

/** One level of an image's pyramid. */
export interface VoxelLevel {
  level: number
  /** The array's shape: `[T, z, y, x]` for a field, `[z, y, x]` for a property. */
  shape: number[]
  /** The edge of a voxel of this level, um. */
  scaleUm: number
  /**
   * The value range: per output time for a field (`null` where the level is not written at that
   * time, or holds no finite value), one entry for a property.
   */
  ranges: ([number, number] | null)[]
}

/** A field (`fields/<name>`, over time) or a property (`properties/<name>`, fixed). */
export interface VoxelImage {
  name: string
  kind: 'field' | 'property'
  levels: VoxelLevel[]
  units?: string
}

export interface VoxelMeta {
  /** Where the store is: its URL, or the name of its local folder. */
  href: string
  grid: VoxelGrid
  times: number[]
  fields: VoxelImage[]
  properties: VoxelImage[]
  /** The level of `mri` that is the MRI volume, `null` without MRI. */
  mriLevel: number | null
}

/** The edge of a brick: the chunks of every level are 64^3 voxels (at one time). */
export const BRICK = 64

/** The image `name` of the store, field or property; undefined where it has none. */
export function imageOf(meta: VoxelMeta, name: string): VoxelImage | undefined {
  return meta.fields.find((f) => f.name === name) ?? meta.properties.find((p) => p.name === name)
}

/** The voxels of a level along x, y and z. */
export function levelDims(level: VoxelLevel): [number, number, number] {
  const s = level.shape
  const n = s.length
  return [s[n - 1] ?? 0, s[n - 2] ?? 0, s[n - 3] ?? 0]
}

/** The bricks of a level along x, y and z. */
export function levelBricks(level: VoxelLevel): [number, number, number] {
  const [x, y, z] = levelDims(level)
  return [Math.ceil(x / BRICK), Math.ceil(y / BRICK), Math.ceil(z / BRICK)]
}

/** Whether `level` of `image` holds data at output time `t` (a property: always). */
export function heldAt(image: VoxelImage, level: number, t: number): boolean {
  const l = image.levels[level]
  if (l === undefined) return false
  return image.kind === 'property' || l.ranges[t] != null
}

function isTriple(v: unknown): v is [number, number, number] {
  return Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === 'number')
}

function isRange(v: unknown): v is [number, number] {
  return Array.isArray(v) && v.length === 2 && v.every((x) => typeof x === 'number')
}

/** The root's attributes `slidesim` checked; throws naming what is wrong. */
export function rootMeta(
  attrs: Record<string, unknown>,
  error: (message: string) => Error,
): {
  grid: VoxelGrid
  times: number[]
  fields: string[]
  properties: string[]
  mriLevel: number | null
} {
  const s = attrs.slidesim as Record<string, unknown> | undefined
  const contract = s?.contract
  if (contract !== 'result/3') {
    throw error(
      `not a result/3 store of the voxel engine (contract ${JSON.stringify(contract ?? attrs.version ?? null)})`,
    )
  }
  const g = s?.grid as Record<string, unknown> | undefined
  const minUm = g?.min_um
  const voxelUm = g?.voxel_um
  const dims = g?.dims
  if (!isTriple(minUm) || typeof voxelUm !== 'number' || !isTriple(dims)) {
    throw error('the root attribute slidesim.grid lacks min_um, voxel_um or dims')
  }
  const names = (key: string): string[] => {
    const v = s?.[key]
    if (!Array.isArray(v) || !v.every((x): x is string => typeof x === 'string')) {
      throw error(`the root attribute slidesim.${key} is not a list of names`)
    }
    return v
  }
  const times = s?.times
  if (!Array.isArray(times) || !times.every((t): t is number => typeof t === 'number')) {
    throw error('the root attribute slidesim.times is not a list of numbers')
  }
  const mri = s?.mri_level
  return {
    grid: { minUm, voxelUm, dims },
    times,
    fields: names('fields'),
    properties: names('properties'),
    mriLevel: typeof mri === 'number' ? mri : null,
  }
}

/** A level from its array's metadata (`shape`, attributes `range`, `units`). */
export function levelMeta(
  kind: 'field' | 'property',
  level: number,
  scaleUm: number,
  shape: number[],
  attrs: Record<string, unknown>,
  times: number,
): VoxelLevel {
  const range = attrs.range
  let ranges: ([number, number] | null)[]
  if (kind === 'property') {
    ranges = [isRange(range) ? range : null]
  } else {
    ranges = Array.isArray(range)
      ? Array.from({ length: times }, (_, t) => {
          const r: unknown = range[t]
          return isRange(r) ? r : null
        })
      : Array.from({ length: times }, () => null)
  }
  return { level, shape, scaleUm, ranges }
}
