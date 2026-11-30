// The colormaps of the viewer: 256-entry sRGB tables (colormap-tables.ts), as RGBA bytes for the
// 1D colormap texture of the mesh pass and for the legend.
import { TABLES } from './colormap-tables'

export const COLORMAP_NAMES = ['viridis', 'cividis', 'magma', 'diverging', 'grey'] as const

export type ColormapName = (typeof COLORMAP_NAMES)[number]

/** The number of entries of every table. */
export const COLORMAP_SIZE = 256

function decode(hex: string): Uint8Array {
  if (hex.length !== COLORMAP_SIZE * 6) throw new Error('a colormap table has 256 colours')
  const table = new Uint8Array(COLORMAP_SIZE * 4)
  for (let k = 0; k < COLORMAP_SIZE; k++) {
    for (let c = 0; c < 3; c++) {
      table[4 * k + c] = parseInt(hex.slice(6 * k + 2 * c, 6 * k + 2 * c + 2), 16)
    }
    table[4 * k + 3] = 255
  }
  return table
}

/** `name` to its table: 256 entries of RGBA bytes, sRGB, alpha 255. */
export const colormaps: Record<ColormapName, Uint8Array> = {
  viridis: decode(TABLES.viridis),
  cividis: decode(TABLES.cividis),
  magma: decode(TABLES.magma),
  diverging: decode(TABLES.diverging),
  grey: decode(TABLES.grey),
}

/**
 * The colour of `table` at `t` in [0, 1] (clamped), as the mesh pass samples it: entry k at
 * t = k / 255, linear between the entries (the texture's linear filter between texel centres).
 * RGB, 0 to 255, not rounded.
 */
export function sampleColormap(table: Uint8Array, t: number): [number, number, number] {
  const x = Math.min(Math.max(t, 0), 1) * (COLORMAP_SIZE - 1)
  const k = Math.min(Math.floor(x), COLORMAP_SIZE - 2)
  const f = x - k
  const at = (i: number) => table[i] ?? 0
  const lerp = (c: number) => at(4 * k + c) * (1 - f) + at(4 * (k + 1) + c) * f
  return [lerp(0), lerp(1), lerp(2)]
}

/** The largest difference of a channel between neighbouring entries: one step of the table. */
export function tableStep(table: Uint8Array): number {
  let step = 0
  for (let k = 0; k + 1 < COLORMAP_SIZE; k++) {
    for (let c = 0; c < 3; c++) {
      step = Math.max(step, Math.abs((table[4 * k + c] ?? 0) - (table[4 * (k + 1) + c] ?? 0)))
    }
  }
  return step
}
