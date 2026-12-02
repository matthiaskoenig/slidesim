// The look of the line layers: the mesh edges, and the outline colours of the tags. Apart from
// the renderer (no shaders here), so that the legend and the tests can use the colours.
import type { LineStyle } from './line-pass'

/** The mesh edges: a thin dark line, faded out where the triangles get small on screen. */
export const EDGE_STYLE: LineStyle = { colour: [0, 0, 0, 0.3], width: 1, extend: 0, fade: [3, 6] }

/**
 * The edges of a slice of tetrahedra: those of the mesh edges, faded out also where their cuts
 * get small on screen (below 2 CSS px, in over 8 more: `LineStyle.sizeFade`), as around a vertex
 * of the mesh near the plane, where many tiny cuts meet, and the two sides of a thin cut drawn
 * as one line.
 */
export const SLICE_EDGE_STYLE: LineStyle = { ...EDGE_STYLE, sizeFade: [2, 8] }

/** The halo of a tag outline, under its colour: it stands out on every colour of a map. */
const HALO: LineStyle['colour'] = [0.06, 0.06, 0.06, 1]

/** The outline colours of the tags of slidesim's scenes; other tags take one of `PALETTE`. */
export const TAG_COLOURS: Record<string, readonly [number, number, number]> = {
  portal_wall: [255, 110, 110],
  central_wall: [110, 198, 255],
  vessel_wall: [255, 209, 102],
  section_edge: [255, 255, 255],
  field_cut: [199, 146, 234],
}

const PALETTE: readonly (readonly [number, number, number])[] = [
  [255, 255, 255],
  [255, 209, 102],
  [199, 146, 234],
  [126, 231, 135],
  [255, 158, 100],
]

/** The outline colour of tag `name`, sRGB bytes: fixed per name. */
export function tagColour(name: string): readonly [number, number, number] {
  const known = TAG_COLOURS[name]
  if (known) return known
  let hash = 0
  for (let k = 0; k < name.length; k++) hash = (hash * 31 + name.charCodeAt(k)) >>> 0
  return PALETTE[hash % PALETTE.length] ?? [255, 255, 255]
}

export function tagStyles(name: string): LineStyle[] {
  const [r, g, b] = tagColour(name)
  return [
    { colour: HALO, width: 4, extend: 2 },
    { colour: [r / 255, g / 255, b / 255, 1], width: 2, extend: 1 },
  ]
}
