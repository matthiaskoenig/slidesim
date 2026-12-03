// What a plot over the output times (CoursePlot.vue) draws: lanes of their own values and units,
// each with its lines, a line by its number (its colour, the palette of the pinned points).
import type { CoursePoint } from './types'

/** A line of a lane. */
export interface PlotLine {
  /** Its number: its colour, the number at its end, what a highlight names. */
  n: number
  /** Its name, in the title of its points. */
  name: string
  /** Attributes of its element, which say what it is (`data-pin`, `data-total`). */
  data: Record<string, string>
  /** The points, by time; empty while they load. */
  points: CoursePoint[]
}

/** A lane: its own values and units. */
export interface PlotLane {
  key: string
  label: string
  units: string
  lines: PlotLine[]
}
