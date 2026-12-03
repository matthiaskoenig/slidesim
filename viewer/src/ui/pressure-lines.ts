// The pressure lines of the 3D view (gpu3d/contour-pass.ts) of a result: drawn where it has a
// perfusion (its steady pressure, `source.flow`) at the levels of flow/pressure-levels.ts
// (`contourLevels`: about ten, at round values, evenly spaced over the pressure's range), whose
// spacing the legend says. On or off as flow-view.ts keeps them (`plines=1`).
import type { PressureField } from '../gpu3d/contour-pass'
import { contourLevels } from '../flow/pressure-levels'
import type { Flow } from '../source/types'

/** The lines of a result's pressure: the field the renderers take, and the levels' spacing, Pa. */
export interface PressureLinesOf {
  field: PressureField
  step: number
}

/**
 * The lines of the pressure of `flow`; none without a flow, or of a pressure the same everywhere.
 */
export function pressureLinesOf(flow: Flow | undefined): PressureLinesOf | undefined {
  if (!flow) return undefined
  const levels = contourLevels(flow.pressure)
  if (!levels || levels.levels.length === 0) return undefined
  return { field: { pressure: flow.pressure, levels: levels.levels }, step: levels.step }
}
