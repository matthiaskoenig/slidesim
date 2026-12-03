// The look of the perfusion in the 2D view (flow2d-overlay.ts): the pressure lines and the flow
// arrows. Apart from the renderer, so that the legend and the tests use the same.
import type { ColormapName } from './colormap'
import type { LineStyle } from './line-pass'

/**
 * The pressure lines: white, 1.25 CSS px, over a soft dark halo 3.25 px wide, both translucent,
 * so that they read on every colour of a map, unlike the mesh edges (a faint dark 1 px line which
 * fades out where the triangles get small) and the walls (an opaque coloured 2 px line on an
 * opaque dark halo of 4 px).
 */
export const PRESSURE_LINE_STYLES: readonly LineStyle[] = [
  { colour: [0, 0, 0, 0.45], width: 3.25, extend: 0 },
  { colour: [1, 1, 1, 0.9], width: 1.25, extend: 0 },
]

/**
 * The flow arrows: coloured by speed through `colormap` over its share `span` (0 at `span[0]`,
 * the reference speed and faster at `span[1]`, on the length's log scale: magma's red to its
 * light yellow, none of them near the dark of the halo), with a dark halo of `halo` CSS px around
 * them. The shapes in CSS px: a shaft `shaft` wide, a head `headShare` of the arrow long but at
 * most `headMax`, its half-width `headWidth` of its length (shaders/arrow.wgsl).
 */
export const ARROW_STYLE = {
  colormap: 'magma' as ColormapName,
  span: [0.4, 1] as const,
  halo: 1.25,
  haloColour: [0.06, 0.06, 0.06, 0.85] as const,
  shaft: 1.5,
  headShare: 0.4,
  headMax: 9,
  headWidth: 0.5,
} as const
