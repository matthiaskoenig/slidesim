// The perfusion drawn over the view and its state in the page's URL: `plines=1` (the pressure
// lines on), `arrows=1` (the flow arrows on), `aop=<0..1>` (the arrows' opacity, default 1). None
// is off; switched off by the user, `0`, so that a page whose viewer has them on (the examples of
// the docs) keeps them off on a reload. The opacity 1 leaves `aop` out. A value the view does not
// take is shown as it takes it (off, or the opacity 1) and the address is told so.
import { ref, watch, type Ref } from 'vue'

/** The URL's parameters of the perfusion. */
export type FlowParam = 'plines' | 'arrows' | 'aop'

/** `1` is on; anything else (`0`), or none, off. */
export function parseOn(text: string | undefined): boolean {
  return text === '1'
}

export function formatOn(on: boolean): string {
  return on ? '1' : '0'
}

/** An opacity within 0 and 1; anything else, or none, 1. */
export function parseArrowOpacity(text: string | undefined): number {
  if (!text) return 1
  const value = Number(text)
  return Number.isFinite(value) && value >= 0 && value <= 1 ? value : 1
}

/** The opacity to 0.01 (the slider's steps without the rounding of their sums); 1 is none. */
export function formatArrowOpacity(opacity: number): string {
  const rounded = Math.round(opacity * 100) / 100
  return rounded === 1 ? '' : String(rounded)
}

/** The perfusion's state of a view. */
export interface FlowView {
  plines: Ref<boolean>
  arrows: Ref<boolean>
  aop: Ref<number>
}

/**
 * The state of the host's parameters (`params()`, as the URL holds them): their changes shown, the
 * user's reported by `report` as the URL takes them (not those the host gave, nor its echo of
 * what was reported).
 */
export function useFlowView(
  params: () => {
    plines?: string | undefined
    arrows?: string | undefined
    aop?: string | undefined
  },
  report: (name: FlowParam, text: string) => void,
): FlowView {
  const plines = ref(parseOn(params().plines))
  const arrows = ref(parseOn(params().arrows))
  const aop = ref(parseArrowOpacity(params().aop))
  const bind = <T>(
    name: FlowParam,
    state: Ref<T>,
    parse: (text: string | undefined) => T,
    format: (value: T) => string,
  ) => {
    const given = () => params()[name]
    /** A value given which is not as the view shows it: told how it shows it. */
    const tell = (text: string | undefined) => {
      const shown = format(state.value)
      if (text !== undefined && text !== shown) report(name, shown)
    }
    tell(given())
    // the host's: shown, and told back only when the view takes it otherwise
    let hosted = false
    watch(given, (text) => {
      const value = parse(text)
      if (value !== state.value) {
        hosted = true
        state.value = value
      }
      tell(text)
    })
    // the user's: reported, unless it is what the host gave
    watch(state, (value) => {
      if (hosted) {
        hosted = false
        return
      }
      const shown = format(value)
      if (shown !== (given() ?? '')) report(name, shown)
    })
  }
  bind('plines', plines, parseOn, formatOn)
  bind('arrows', arrows, parseOn, formatOn)
  bind('aop', aop, parseArrowOpacity, formatArrowOpacity)
  return { plines, arrows, aop }
}
