// A call at most every `ms`: the first at once, the last of those within an interval at its end.
// What the range over all times uses to widen as frames arrive, a few times a second.

export interface Throttled {
  (): void
  /** A pending call now. */
  flush(): void
  /** A pending call dropped. */
  cancel(): void
}

export function throttle(fn: () => void, ms: number): Throttled {
  let last = -Infinity
  let timer: ReturnType<typeof setTimeout> | undefined
  const run = () => {
    timer = undefined
    last = Date.now()
    fn()
  }
  const throttled = () => {
    if (timer !== undefined) return
    const wait = last + ms - Date.now()
    if (wait <= 0) run()
    else timer = setTimeout(run, wait)
  }
  throttled.flush = () => {
    if (timer === undefined) return
    clearTimeout(timer)
    run()
  }
  throttled.cancel = () => {
    clearTimeout(timer)
    timer = undefined
  }
  return throttled
}
