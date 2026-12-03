// A parameter of the view in the page's URL which the shell keeps (the perfusion's `plines`,
// `arrows` and `aop`, flow-view.ts; the vessel trees' `trees`, `vop` and `wtrees`, vessels.ts):
// how it is read (`parse`: a value the view does not take is shown as the default, with a note,
// as those of view3d.ts) and written (`format`), and its state in a viewer (`useViewParam`).
import { computed, ref, watch, type Ref, type WritableComputedRef } from 'vue'
import type { Parsed } from './view3d'

/** How a parameter of the URL is read and written. */
export interface ViewParam<T> {
  parse(text: string | undefined): Parsed<T>
  format(value: T): string
}

/**
 * A switch: `1` on; absent, empty or `0` off; another value off, said (`what` names it, plural:
 * `The pressure lines`). Off is written `0`, so that a page whose viewer has it on (the examples
 * of the docs) keeps it off on a reload once the user switched it off.
 */
export function switchParam(what: string): ViewParam<boolean> {
  return {
    parse(text) {
      if (text === '1') return { value: true, note: '' }
      if (!text || text === '0') return { value: false, note: '' }
      return { value: false, note: `${what} ${text} are neither 1 nor 0: they are off.` }
    },
    format: (on) => (on ? '1' : '0'),
  }
}

/**
 * An opacity: a share from 0 to 1; absent or empty 1, another value 1, said (`what` names it:
 * `The arrows' opacity`). Written to 0.01 (the sliders' steps without the rounding of their sums),
 * left out at 1.
 */
export function opacityParam(what: string): ViewParam<number> {
  return {
    parse(text) {
      if (!text) return { value: 1, note: '' }
      const value = Number(text)
      if (text.trim() !== '' && value >= 0 && value <= 1) return { value, note: '' }
      return { value: 1, note: `${what} ${text} is not a share from 0 to 1: they are opaque.` }
    },
    format(opacity) {
      const rounded = Math.round(opacity * 100) / 100
      return rounded === 1 ? '' : String(rounded)
    },
  }
}

/**
 * The state of `param` in a viewer, from the host's value (`given`, as the URL holds it): shown,
 * and reported back (`report`) only when the view takes it otherwise, which `note` says. The
 * user's choice (setting the returned value) is reported as the URL holds it and clears the note;
 * the host's later values are shown, not reported back, nor is its echo of what was reported.
 */
export function useViewParam<T>(
  param: ViewParam<T>,
  given: () => string | undefined,
  report: (text: string) => void,
  note: (note: string) => void,
): WritableComputedRef<T> {
  const first = given()
  const parsed = param.parse(first)
  const state = ref(parsed.value) as Ref<T>
  note(parsed.note)
  /** Tells the address what is shown, where the host gave something else. */
  const tell = (text: string | undefined) => {
    const shown = param.format(state.value)
    if (text !== undefined && text !== shown) report(shown)
  }
  tell(first)
  watch(given, (text) => {
    if ((text ?? '') === param.format(state.value)) return
    const next = param.parse(text)
    state.value = next.value
    note(next.note)
    tell(text)
  })
  return computed({
    get: () => state.value,
    set: (next) => {
      state.value = next
      note('')
      report(param.format(next))
    },
  })
}
