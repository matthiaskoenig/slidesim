import { describe, expect, test } from 'vitest'
import { COLORMAP_NAMES, colormaps, sampleColormap, tableStep } from '../src/gpu/colormap'

/** The published end colours of each map (sRGB bytes): matplotlib's `_cm_listed` and coolwarm. */
const ENDS = {
  viridis: [
    [68, 1, 84], // #440154
    [253, 231, 37], // #fde725
  ],
  cividis: [
    [0, 34, 78], // #00224e
    [254, 232, 56], // #fee838
  ],
  magma: [
    [0, 0, 4], // #000004
    [252, 253, 191], // #fcfdbf
  ],
  diverging: [
    [59, 76, 192], // #3b4cc0, Moreland's cool to warm
    [180, 4, 38], // #b40426
  ],
  grey: [
    [0, 0, 0],
    [255, 255, 255],
  ],
} as const

describe('colormaps', () => {
  test('colormap_tables_are_256_rgba', () => {
    expect([...COLORMAP_NAMES].sort()).toEqual(Object.keys(ENDS).sort())
    for (const name of COLORMAP_NAMES) {
      const table = colormaps[name]
      expect(table, name).toBeInstanceOf(Uint8Array)
      expect(table.length, name).toBe(256 * 4)
      for (let k = 0; k < 256; k++) expect(table[4 * k + 3], `${name} alpha ${String(k)}`).toBe(255)
      const [low, high] = ENDS[name]
      expect([...table.subarray(0, 3)], `${name} low`).toEqual(low)
      expect([...table.subarray(255 * 4, 255 * 4 + 3)], `${name} high`).toEqual(high)
    }
  })

  test('the maps are smooth: neighbouring entries differ by a few levels', () => {
    for (const name of COLORMAP_NAMES) {
      expect(tableStep(colormaps[name]), name).toBeLessThanOrEqual(6)
      expect(tableStep(colormaps[name]), name).toBeGreaterThanOrEqual(1)
    }
  })

  test('the diverging map is light and neutral in the middle', () => {
    const [r, g, b] = sampleColormap(colormaps.diverging, 0.5)
    expect(Math.max(r, g, b) - Math.min(r, g, b)).toBeLessThanOrEqual(2)
    expect(r).toBeGreaterThan(200)
  })

  test('sampling interpolates between the entries, as the texture filter does', () => {
    const table = colormaps.viridis
    expect(sampleColormap(table, 0)).toEqual([68, 1, 84])
    expect(sampleColormap(table, 1)).toEqual([253, 231, 37])
    expect(sampleColormap(table, -3)).toEqual([68, 1, 84])
    expect(sampleColormap(table, 7)).toEqual([253, 231, 37])
    // half way between entries 10 and 11
    const t = 10.5 / 255
    const mid = sampleColormap(table, t)
    for (let c = 0; c < 3; c++) {
      const a = table[40 + c] ?? 0
      const b = table[44 + c] ?? 0
      expect(mid[c]).toBeCloseTo((a + b) / 2, 9)
    }
  })
})
