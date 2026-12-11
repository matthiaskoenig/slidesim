// Playback: one written output time after the other; at the last, the first again when looping,
// else the end. A run still going on loops over the times written (or computed) so far. Its speeds
// (output times per second), the session's choice. And the time of `?time=` (s): snapped to the
// nearest output time.

/** Playback's speeds, output times per second. */
export const SPEEDS: readonly number[] = [0.5, 1, 2, 5, 10]

/** Playback's speed until the user chooses another. */
export const DEFAULT_SPEED = 2

/** The time index after `t` among `written` times; undefined: playback stops. */
export function nextTime(t: number, written: number, loop: boolean): number | undefined {
  if (written < 2) return undefined
  if (t < written - 1) return t + 1
  return loop ? 0 : undefined
}

/**
 * The index of the output time nearest `seconds` among `times` (ascending, s): a time before the
 * first or after the last snaps to that end, one halfway between two to the earlier. Undefined
 * without times.
 */
export function snapTime(times: ArrayLike<number>, seconds: number): number | undefined {
  if (times.length === 0) return undefined
  let best = 0
  for (let k = 1; k < times.length; k++) {
    if (Math.abs((times[k] ?? 0) - seconds) < Math.abs((times[best] ?? 0) - seconds)) best = k
  }
  return best
}

/** The time of `?time=` (s): a finite number; else undefined (empty, or not a number). */
export function parseTime(text: string | null | undefined): number | undefined {
  const trimmed = text?.trim() ?? ''
  if (trimmed === '') return undefined
  const seconds = Number(trimmed)
  return Number.isFinite(seconds) ? seconds : undefined
}

/** A time (s) as `?time=` holds it: to 12 significant digits, without trailing zeros. */
export function formatTimeParam(seconds: number): string {
  return String(Number(seconds.toPrecision(12)))
}
