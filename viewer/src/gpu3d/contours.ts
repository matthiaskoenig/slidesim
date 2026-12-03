// The look of the pressure lines of the 3D view (contour-pass.ts draws them; their levels and the
// CPU path are flow/pressure-levels.ts, shared with the 2D view).
import type { LineStyle } from '../gpu/line-pass'

/**
 * The look of the pressure lines: a thin white line in a dark casing, opaque (round caps, so that
 * the segments of a line join), the family of the edges' and the outlines' lines and unlike both
 * (the edges: a faint dark line; the outlines: a tag's colour, 2 px in a 4 px halo). A white core
 * of 1.25 CSS px in a 2.75 px casing of 85 % black reads on every colour of a map.
 */
export const PRESSURE_LINE_STYLES: readonly LineStyle[] = [
  { colour: [0.06, 0.06, 0.06, 1], width: 2.75, extend: 1.375 },
  { colour: [1, 1, 1, 1], width: 1.25, extend: 0.625 },
]

/** The ink of the page at first: the text colour of the light scheme (theme.css `--_fg`). */
export const DEFAULT_INK: readonly [number, number, number] = [27 / 255, 31 / 255, 36 / 255]

/**
 * Over the volume mode's see-through cloud: one faint line in the page's ink (its text colour, 0
 * to 1: dark on a light page, light on a dark one), as the outlines there are faint, so that the
 * cloud reads through it and the line stays where the cloud is clear.
 */
export function faintPressureLineStyle(ink: readonly [number, number, number]): LineStyle {
  return { colour: [ink[0], ink[1], ink[2], 0.6], width: 1.25, extend: 0 }
}
