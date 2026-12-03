// The pressure lines of the 3D view (gpu3d/contour-pass.ts) in the shell: on or off, in the page's
// URL as `plines=1` (on; absent or `0`: off; another value is off, said), drawn where the result
// has a perfusion (its steady pressure, `source.flow`) at the levels of contours.ts
// (`contourLevels`: about ten, at round values, evenly spaced over the pressure's range), whose
// spacing the legend says.
import { ref, watch, type Ref } from 'vue'
import type { PressureField } from '../gpu3d/contour-pass'
import { contourLevels } from '../flow/pressure-levels'
import type { Flow } from '../source/types'
import type { Parsed } from './view3d'

/** The pressure lines of `plines=`: `1` on; absent, empty or `0` off; another off, said. */
export function parsePressureLines(text: string | undefined): Parsed<boolean> {
  if (text === '1') return { value: true, note: '' }
  if (text === undefined || text === '' || text === '0') return { value: false, note: '' }
  return {
    value: false,
    note: `The pressure lines ${text} are neither 1 nor 0: they are off.`,
  }
}

/** The pressure lines as the URL holds them: `1` on, empty (left out) off. */
export function formatPressureLines(on: boolean): string {
  return on ? '1' : ''
}

/** The lines of a result's pressure: the field the renderers take, and the levels' spacing, Pa. */
export interface PressureLinesOf {
  field: PressureField
  step: number
}

/** The lines of the pressure of `flow`; none without a flow, or of a pressure the same everywhere. */
export function pressureLinesOf(flow: Flow | undefined): PressureLinesOf | undefined {
  if (!flow) return undefined
  const levels = contourLevels(flow.pressure)
  if (!levels || levels.levels.length === 0) return undefined
  return { field: { pressure: flow.pressure, levels: levels.levels }, step: levels.step }
}

/**
 * The state of the pressure lines of a viewer: on or off (`on`), from the URL as the host gives it
 * (`given`, shown and not reported back, as the other parameters of the view), and as the user
 * chooses it (`choose`, reported as the URL holds it); what the URL gave that is none (`note`);
 * the lines of `flow` (`lines`, none without a perfusion).
 */
export function usePressureLines(
  given: () => string | undefined,
  report: (text: string) => void,
  flow: Flow | undefined,
): {
  on: Ref<boolean>
  note: Ref<string>
  lines: PressureLinesOf | undefined
  choose: (on: boolean) => void
} {
  const first = parsePressureLines(given())
  const on = ref(first.value)
  const note = ref(first.note)
  // a value which is none leaves the address as the view shows it
  const shown = formatPressureLines(on.value)
  if (given() !== undefined && given() !== shown) report(shown)
  watch(given, (text) => {
    if ((text ?? '') === formatPressureLines(on.value)) return
    const parsed = parsePressureLines(text)
    on.value = parsed.value
    note.value = parsed.note
  })
  const choose = (next: boolean) => {
    on.value = next
    note.value = ''
    report(formatPressureLines(next))
  }
  return { on, note, lines: pressureLinesOf(flow), choose }
}
