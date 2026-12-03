// The flow arrows of the 3D view in the page's URL and in the shell: `arrows=1` (on; else off) and
// `aop=<0..1>` (their opacity; else opaque). A value which is none of these is shown as the
// default, with a note, as those of view3d.ts. `useFlowArrows` keeps both: the host's values
// shown, the user's reported as the URL holds them. `arrowLegend` is what the legend of the
// arrows says (ArrowLegend.vue): the speeds of its ticks, the constants of the length, and the
// grid.
import { computed, ref, watch, type ComputedRef, type Ref } from 'vue'
import type { ArrowLayout, ArrowScale } from '../gpu3d/arrows'
import { formatNumber, formatQuantity } from './format'
import type { Parsed } from './view3d'

/** On for `arrows=1`, off for `0` or none; else off, said. */
export function parseArrows(text: string | undefined): Parsed<boolean> {
  if (text === '1' || text === '0' || !text) return { value: text === '1', note: '' }
  return {
    value: false,
    note: `The arrows ${text} are neither 1 nor 0: the flow arrows are off.`,
  }
}

/** `arrows=` of the arrows on (`1`) or off (none). */
export function formatArrows(on: boolean): string {
  return on ? '1' : ''
}

/** The opacity of `aop=`, 0 to 1; none: 1; else 1, said. */
export function parseArrowOpacity(text: string | undefined): Parsed<number> {
  if (!text) return { value: 1, note: '' }
  const value = Number(text)
  if (text.trim() !== '' && value >= 0 && value <= 1) return { value, note: '' }
  return {
    value: 1,
    note: `The arrows' opacity ${text} is no number from 0 to 1: the flow arrows are opaque.`,
  }
}

/** `aop=` of the opacity `a`, to 0.01; none for 1. */
export function formatArrowOpacity(a: number): string {
  const r = Math.round(a * 100) / 100
  return r === 1 ? '' : String(r)
}

/** The arrows on and their opacity, as the shell keeps them, and the notes of the URL's. */
export interface FlowArrowsState {
  on: Ref<boolean>
  opacity: Ref<number>
  notes: ComputedRef<string[]>
}

/**
 * The arrows of the host's `arrows` and `aop` (`given`), reported back as shown when they are
 * not (`report`); the user's changes reported as the URL holds them; the host's later values
 * shown, not reported.
 */
export function useFlowArrows(
  given: () => { arrows: string | undefined; aop: string | undefined },
  report: (name: 'arrows' | 'aop', text: string) => void,
): FlowArrowsState {
  const first = given()
  const arrows = parseArrows(first.arrows)
  const aop = parseArrowOpacity(first.aop)
  const on = ref(arrows.value)
  const opacity = ref(aop.value)
  const noted = ref({ arrows: arrows.note, aop: aop.note })
  /** What the URL holds, as last given or reported. */
  const held = { arrows: first.arrows ?? '', aop: first.aop ?? '' }
  const tell = (name: 'arrows' | 'aop', text: string) => {
    if (held[name] === text) return
    held[name] = text
    report(name, text)
  }
  tell('arrows', formatArrows(on.value))
  tell('aop', formatArrowOpacity(opacity.value))
  watch(
    () => given().arrows,
    (text) => {
      if ((text ?? '') === held.arrows) return
      held.arrows = text ?? ''
      const parsed = parseArrows(text)
      on.value = parsed.value
      noted.value = { ...noted.value, arrows: parsed.note }
    },
  )
  watch(
    () => given().aop,
    (text) => {
      if ((text ?? '') === held.aop) return
      held.aop = text ?? ''
      const parsed = parseArrowOpacity(text)
      opacity.value = parsed.value
      noted.value = { ...noted.value, aop: parsed.note }
    },
  )
  watch(on, (value) => {
    noted.value = { ...noted.value, arrows: '' }
    tell('arrows', formatArrows(value))
  })
  watch(opacity, (value) => {
    noted.value = { ...noted.value, aop: '' }
    tell('aop', formatArrowOpacity(value))
  })
  const notes = computed(() => [noted.value.arrows, noted.value.aop].filter(Boolean))
  return { on, opacity, notes }
}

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
