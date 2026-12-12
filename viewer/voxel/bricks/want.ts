// Which bricks a view wants, in the order it wants them: the coarsest level first (it covers the
// view at once, so a frame has something to draw), then each finer level down to the one whose
// voxel is about one screen pixel, nearest the view's centre (a slice) or the eye (a volume) first.
// A finer brick is only wanted under a wanted coarser one, so the levels refine the same region.
import { FOV_Y, type Vec3 } from '../../src/gpu3d/orbit'
import { BRICK, heldAt, imageOf, levelBricks, type VoxelMeta } from '../store/meta'
import type { BrickKey } from './key'

/** The levels of `image` held at output time `t`, finest first. */
function heldLevels(meta: VoxelMeta, image: string, t: number): number[] {
  const img = imageOf(meta, image)
  if (!img) return []
  return img.levels.map((l) => l.level).filter((l) => heldAt(img, l, t))
}

/**
 * The level a view of `umPerPixel` draws: the coarsest whose voxel is at most a pixel (so no
 * pixel shows less than the data has), among the levels held at `t`; where that level is not held
 * the next coarser held one, else the finest held one.
 */
export function levelFor(umPerPixel: number, meta: VoxelMeta, image: string, t: number): number {
  const held = heldLevels(meta, image, t)
  if (held.length === 0) return 0
  const ideal = Math.max(0, Math.floor(Math.log2(umPerPixel / meta.grid.voxelUm) + 1e-9))
  const coarser = held.filter((l) => l >= ideal)
  return coarser.length > 0 ? Math.min(...coarser) : Math.max(...held)
}

/** The axes in a plane normal to `axis`: x, y, z without it. */
function inPlane(axis: 0 | 1 | 2): [number, number] {
  return axis === 0 ? [1, 2] : axis === 1 ? [0, 2] : [0, 1]
}

export interface SliceView {
  /** The plane's normal: 0 x, 1 y, 2 z. */
  axis: 0 | 1 | 2
  /** The plane's position along its normal, um. */
  positionUm: number
  /** The visible part of the plane, um: `[u0, v0, u1, v1]` along its two in-plane axes. */
  viewBoxUm: [number, number, number, number]
  umPerPixel: number
}

export function wantedForSlice(
  view: SliceView,
  meta: VoxelMeta,
  image: string,
  t: number,
): BrickKey[] {
  const img = imageOf(meta, image)
  if (!img) return []
  const held = heldLevels(meta, image, t)
  const finest = levelFor(view.umPerPixel, meta, image, t)
  const [ua, va] = inPlane(view.axis)
  const { minUm, voxelUm } = meta.grid
  const time = img.kind === 'field' ? t : 0
  const centre = [
    (view.viewBoxUm[0] + view.viewBoxUm[2]) / 2,
    (view.viewBoxUm[1] + view.viewBoxUm[3]) / 2,
  ]
  const out: BrickKey[] = []
  for (const level of [...held].sort((a, b) => b - a)) {
    if (level < finest) break
    const lv = img.levels[level]
    if (!lv) continue
    const n = levelBricks(lv)
    const edge = BRICK * voxelUm * 2 ** level
    const index = (axis: number, um: number) => Math.floor((um - (minUm[axis] ?? 0)) / edge)
    // the last brick a box reaches into (its end excluded)
    const last = (axis: number, um: number) => Math.ceil((um - (minUm[axis] ?? 0)) / edge) - 1
    const w = index(view.axis, view.positionUm)
    if (w < 0 || w >= n[view.axis]) continue
    const u0 = Math.max(0, index(ua, view.viewBoxUm[0]))
    const u1 = Math.min((n[ua] ?? 0) - 1, last(ua, view.viewBoxUm[2]))
    const v0 = Math.max(0, index(va, view.viewBoxUm[1]))
    const v1 = Math.min((n[va] ?? 0) - 1, last(va, view.viewBoxUm[3]))
    const keys: { k: BrickKey; d: number }[] = []
    for (let u = u0; u <= u1; u++)
      for (let v = v0; v <= v1; v++) {
        const c: [number, number, number] = [0, 0, 0]
        c[view.axis] = w
        c[ua] = u
        c[va] = v
        const cu = (minUm[ua] ?? 0) + (u + 0.5) * edge
        const cv = (minUm[va] ?? 0) + (v + 0.5) * edge
        keys.push({
          k: { store: 0, image, level, time, x: c[0], y: c[1], z: c[2] },
          d: Math.hypot(cu - (centre[0] ?? 0), cv - (centre[1] ?? 0)),
        })
      }
    keys.sort((a, b) => a.d - b.d)
    out.push(...keys.map((e) => e.k))
  }
  return out
}

export interface VolumeView {
  eye: Vec3
  heightPx: number
}

/**
 * The bricks a volume view wants, at most `maxBricks`: the coarsest held level's whole grid, then
 * level by level each brick refined into its children where a voxel of the brick covers more than
 * a pixel at its distance from the eye, nearest first.
 */
export function wantedForVolume(
  view: VolumeView,
  meta: VoxelMeta,
  image: string,
  t: number,
  maxBricks: number,
): BrickKey[] {
  const img = imageOf(meta, image)
  if (!img) return []
  const held = heldLevels(meta, image, t).sort((a, b) => b - a)
  const coarsest = held[0]
  if (coarsest === undefined) return []
  const { minUm, voxelUm } = meta.grid
  const time = img.kind === 'field' ? t : 0
  const pxPerRad = view.heightPx / FOV_Y
  const [ex, ey, ez] = view.eye
  const [mx, my, mz] = minUm
  /** The distance from the eye to brick `b`'s box at `level` (0 inside it), um. */
  const distance = (level: number, b: [number, number, number]): number => {
    const edge = BRICK * voxelUm * 2 ** level
    const half = edge / 2
    return Math.hypot(
      Math.max(0, Math.abs(ex - (mx + (b[0] + 0.5) * edge)) - half),
      Math.max(0, Math.abs(ey - (my + (b[1] + 0.5) * edge)) - half),
      Math.max(0, Math.abs(ez - (mz + (b[2] + 0.5) * edge)) - half),
    )
  }
  const top = img.levels[coarsest]
  if (!top) return []
  const n = levelBricks(top)
  let current: [number, number, number][] = []
  for (let z = 0; z < n[2]; z++)
    for (let y = 0; y < n[1]; y++) for (let x = 0; x < n[0]; x++) current.push([x, y, z])
  const out: BrickKey[] = []
  const heldSet = new Set(held)
  let level = coarsest
  for (;;) {
    // each brick's distance worked out once (a turning view asks every frame), nearest first
    const at = level
    const ranked = current.map((b) => ({ b, d: distance(at, b) }))
    ranked.sort((a, b) => a.d - b.d)
    for (const { b } of ranked) {
      if (out.length >= maxBricks) return out
      out.push({ store: 0, image, level, time, x: b[0], y: b[1], z: b[2] })
    }
    // the next finer held level, refining the bricks whose voxels are larger than a pixel
    let finer = level - 1
    while (finer >= 0 && !heldSet.has(finer)) finer--
    if (finer < 0) return out
    const lv = img.levels[finer]
    if (!lv) return out
    const nf = levelBricks(lv)
    const step = 2 ** (level - finer)
    const next: [number, number, number][] = []
    for (const { b, d } of ranked) {
      const voxelPx = (voxelUm * 2 ** level * pxPerRad) / Math.max(d, 1e-9)
      if (voxelPx <= 1) continue
      for (let k = 0; k < step; k++)
        for (let j = 0; j < step; j++)
          for (let i = 0; i < step; i++) {
            const c: [number, number, number] = [b[0] * step + i, b[1] * step + j, b[2] * step + k]
            if (c[0] < nf[0] && c[1] < nf[1] && c[2] < nf[2]) next.push(c)
          }
    }
    if (next.length === 0) return out
    current = next
    level = finer
  }
}

/**
 * The level an iso view of `image` at `t` builds its surfaces at: the finest held level of at most
 * `maxBricks` bricks (one level over the whole grid, so the surfaces have no seams between
 * levels), else the coarsest held one.
 */
export function isoLevel(meta: VoxelMeta, image: string, t: number, maxBricks: number): number {
  const img = imageOf(meta, image)
  const held = heldLevels(meta, image, t).sort((a, b) => a - b)
  for (const level of held) {
    const lv = img?.levels[level]
    if (!lv) continue
    const n = levelBricks(lv)
    if (n[0] * n[1] * n[2] <= maxBricks) return level
  }
  return held.at(-1) ?? 0
}

/**
 * The bricks an iso view wants: every brick of each held level from the coarsest to
 * [`isoLevel`]'s, coarsest first (a coarser level's surfaces stand in until the finer level is
 * whole), each level in z, y, x order.
 */
export function wantedForIso(
  meta: VoxelMeta,
  image: string,
  t: number,
  maxBricks: number,
): BrickKey[] {
  const img = imageOf(meta, image)
  if (!img) return []
  const finest = isoLevel(meta, image, t, maxBricks)
  const time = img.kind === 'field' ? t : 0
  const out: BrickKey[] = []
  for (const level of heldLevels(meta, image, t).sort((a, b) => b - a)) {
    if (level < finest) break
    const lv = img.levels[level]
    if (!lv) continue
    const n = levelBricks(lv)
    for (let z = 0; z < n[2]; z++)
      for (let y = 0; y < n[1]; y++)
        for (let x = 0; x < n[0]; x++) out.push({ store: 0, image, level, time, x, y, z })
  }
  return out
}

/**
 * The bricks a view whose image's sample is still to come wants first (`sample`, the time index of
 * the sample; none where it has come): the image's coarsest level whole at that time (a property's
 * at time 0, its only one), where written then; a few bricks, its sample with the first picture
 * whatever level and time the view draws.
 */
export function wantedForSample(
  meta: VoxelMeta,
  image: string,
  sample: number | undefined,
): BrickKey[] {
  const img = imageOf(meta, image)
  if (sample === undefined || !img) return []
  const coarsest = img.levels.length - 1
  const time = img.kind === 'property' ? 0 : sample
  const lv = img.levels[coarsest]
  if (!lv || !heldAt(img, coarsest, time)) return []
  const [bx, by, bz] = levelBricks(lv)
  const out: BrickKey[] = []
  for (let z = 0; z < bz; z++)
    for (let y = 0; y < by; y++)
      for (let x = 0; x < bx; x++) out.push({ store: 0, image, level: coarsest, time, x, y, z })
  return out
}
