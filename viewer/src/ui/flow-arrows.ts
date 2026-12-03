// What the legend of the flow arrows of the 3D view says (ArrowLegend.vue): the speeds of its
// ticks, the constants of the length, and the grid. On or off and their opacity as flow-view.ts
// keeps them (`arrows=1`, `aop=`).
import type { ArrowLayout, ArrowScale } from '../gpu3d/arrows'
import { formatNumber, formatQuantity } from './format'

/** A tick of the legend: its place on the bar, 0 to 1, and its speed's text (um/s). */
export interface SpeedTick {
  at: number
  text: string
}

/** What the legend of the arrows says. */
export interface ArrowLegendText {
  /** 0, half the fastest speed and the fastest: the colour is linear in the speed. */
  ticks: SpeedTick[]
  /** The constants of the length `a ln(1 + |v| / v0)`. */
  scale: string
  /** The grid of the arrows, and which way they point. */
  grid: string
}

const NBSP = '\u00a0'

/** The legend of the arrows of `scale` in `layout`, as the 2D view's states its own. */
export function arrowLegend(scale: ArrowScale, layout: ArrowLayout): ArrowLegendText {
  return {
    ticks: [
      { at: 0, text: '0' },
      { at: 0.5, text: formatNumber(scale.vmax / 2) },
      { at: 1, text: formatNumber(scale.vmax) },
    ],
    scale:
      `a${NBSP}=${NBSP}${formatQuantity(scale.a, 'um')}, ` +
      `v\u2080${NBSP}=${NBSP}${formatQuantity(scale.v0, 'um/s')}`,
    grid:
      layout === 'cut'
        ? `One every ${formatQuantity(scale.spacing, 'um')} on the cut: the length of the speed ` +
          'in its plane, the colour of the speed'
        : `One every ${formatQuantity(scale.spacing, 'um')} in the volume`,
  }
}
