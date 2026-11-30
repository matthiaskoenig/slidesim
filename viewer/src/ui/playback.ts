// Playback: one written output time after the other; at the last, the first again when looping,
// else the end. A run still going on loops over the times written (or computed) so far.

/** The time index after `t` among `written` times; undefined: playback stops. */
export function nextTime(t: number, written: number, loop: boolean): number | undefined {
  if (written < 2) return undefined
  if (t < written - 1) return t + 1
  return loop ? 0 : undefined
}
