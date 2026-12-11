// What the legend of the flow arrows says in the 2D and the 3D view (FlowLegend.vue): the speeds of
// its ticks, the constants of the length, and where the arrows stand. On or off and their opacity
// as flow-view.ts keeps them (`arrows=1`, `aop=`). A voxel store's flow lines and arrows have a
// legend of their own (`voxelFlowLegend`): the voxel engine colours them by the log of the speed
// over a range, and sizes its arrows by it.
import { speedPlace, type ArrowScale } from '../flow/reference-speed'
import type { ArrowLayout } from '../gpu3d/arrows'
import { formatNumber, formatQuantity } from './format'

/** A tick of the legend: its place on the bar, 0 to 1, and its speed's text (um/s). */
export interface SpeedTick {
  at: number
  text: string
}

/** What the legend of the arrows says. */
export interface ArrowLegendText {
  /**
   * 0, a tenth of the reference speed vmax and vmax, read "≥ vmax", at their places on the log
   * scale of the colour (that of the length), a faster speed of the top colour.
   */
  ticks: SpeedTick[]
  /** The constants of the length `a ln(1 + |v| / v0)`. */
  scale: string
  /** The grid of the arrows, and which way they point. */
  grid: string
}

const NBSP = '\u00a0'

/**
 * Where the arrows of a legend stand: on the cut face or in the volume of the 3D view, on the 2D
 * view's slice of a 3D result, or in the plane of a 2D result.
 */
export type ArrowsWhere = ArrowLayout | 'slice' | 'plane'

/**
 * The legend of the arrows of `scale` standing `where`, the same in the 2D and the 3D view: on a
 * cut or a slice an arrow is the projection of the velocity on its plane (ruling R15).
 */
export function arrowLegend(scale: ArrowScale, where: ArrowsWhere): ArrowLegendText {
  // the spacing is 10 um times a power of two: its whole digits all shown (10 240, not 10 200)
  const digits = Math.max(3, Math.floor(Math.log10(scale.spacing)) + 1)
  const every = `One every ${formatQuantity(scale.spacing, 'um', digits)}`
  const projection = 'the length of the speed in its plane, the colour of the speed'
  return {
    ticks: [
      { at: 0, text: '0' },
      { at: speedPlace(scale.vmax / 10, scale.vmax), text: formatNumber(scale.vmax / 10) },
      { at: 1, text: `\u2265${NBSP}${formatNumber(scale.vmax)}` },
    ],
    scale:
      `a${NBSP}=${NBSP}${formatQuantity(scale.a, 'um')}, ` +
      `v\u2080${NBSP}=${NBSP}${formatQuantity(scale.v0, 'um/s')}`,
    grid:
      where === 'cut' || where === 'slice'
        ? `${every} on the ${where}: ${projection}`
        : where === 'volume'
          ? `${every} in the volume`
          : every,
  }
}

/** The flow a voxel panel draws: its lines, its arrows, and the speed's range of their colour. */
export interface VoxelFlowDrawn {
  /** The speeds of the colour's ends, um/s: a slower or faster speed of the end's colour. */
  range: [number, number]
  lines: boolean
  arrows: boolean
  /** The arrows' spacing at the view's zoom, um, where known. */
  spacing?: number | undefined
}

/** What the legend of a voxel panel's flow says. */
export interface VoxelFlowLegendText {
  /** What is drawn: `Flow lines`, `Flow arrows`, `Flow lines and arrows`. */
  title: string
  /**
   * The ends, read "≤ lo" and "≥ hi", and the geometric middle (where `lo` is above 0), at their
   * places on the log bar.
   */
  ticks: SpeedTick[]
  /** The colour's scale, and the arrows' grid and length. */
  notes: string[]
}

/**
 * The legend of the flow of a voxel panel (`voxel/render/engine.ts`, `flowlines.wgsl`): the lines
 * and the arrows coloured by the log of the speed over `range` (magma); an arrow 0.9 of the
 * spacing long times 0.25 + 0.75 of the speed's place in its plane on that log scale.
 */
export function voxelFlowLegend(flow: VoxelFlowDrawn): VoxelFlowLegendText {
  const [lo, hi] = flow.range
  const title = flow.lines ? (flow.arrows ? 'Flow lines and arrows' : 'Flow lines') : 'Flow arrows'
  const notes = ['Colour log of the speed']
  if (flow.arrows) {
    const spacing = flow.spacing
    notes.push(
      spacing !== undefined && spacing > 0
        ? `Arrows one every ${formatQuantity(spacing, 'um')} on the slice: their length from ` +
            `${formatNumber(0.9 * 0.25 * spacing)} to ${formatQuantity(0.9 * spacing, 'um')}, ` +
            'log of the speed in its plane'
        : 'Arrows on the slice: their length log of the speed in its plane',
    )
  }
  return {
    title,
    ticks: [
      { at: 0, text: `\u2264${NBSP}${formatNumber(lo)}` },
      // no log of a speed of 0 or below (the engine clamps it): the bar's ends alone
      ...(lo > 0 && hi > lo ? [{ at: 0.5, text: formatNumber(Math.sqrt(lo * hi)) }] : []),
      { at: 1, text: `\u2265${NBSP}${formatNumber(hi)}` },
    ],
    notes,
  }
}

/** What a legend of the perfusion says of the arrows of a panel: their scale (none: no flow). */
export interface ArrowsOfPanel {
  scale: ArrowScale | undefined
  where: ArrowsWhere
}

/** A legend of the perfusion (FlowLegend.vue): the step of the pressure lines, the arrows. */
export interface FlowLegendOf {
  key: string
  lines: number | undefined
  arrows: ArrowsOfPanel | undefined
  /** The panel's name, where the panels' arrows differ. */
  panel: string | undefined
}

/**
 * The legends of the perfusion of the panels: one, or one per panel which draws arrows (named by
 * `label`) where their arrows differ (another scale, or where they stand); the pressure lines'
 * step `lines` (Pa; none: none drawn) in the first. None where nothing is drawn.
 */
export function flowLegends(
  lines: number | undefined,
  panels: readonly { key: string; arrows: ArrowsOfPanel | undefined }[],
  label: (key: string) => string,
): FlowLegendOf[] {
  const drawn = panels.filter((p) => p.arrows !== undefined)
  const distinct = new Set(drawn.map((p) => JSON.stringify(p.arrows)))
  if (distinct.size > 1) {
    return drawn.map((p, k) => ({
      key: p.key,
      lines: k === 0 ? lines : undefined,
      arrows: p.arrows,
      panel: label(p.key),
    }))
  }
  if (lines === undefined && drawn.length === 0) return []
  return [{ key: 'all', lines, arrows: drawn[0]?.arrows, panel: undefined }]
}
