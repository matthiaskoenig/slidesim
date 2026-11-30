import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'
import { throttle } from '../src/ui/throttle'

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
})

describe('throttle', () => {
  test('the_first_call_at_once_then_at_most_one_per_interval', () => {
    const calls: number[] = []
    const run = throttle(() => calls.push(Date.now()), 250)
    run()
    expect(calls).toHaveLength(1)
    // many calls within the interval: one more, at its end
    for (let k = 0; k < 10; k++) {
      vi.advanceTimersByTime(20)
      run()
    }
    expect(calls).toHaveLength(1)
    vi.advanceTimersByTime(50)
    expect(calls).toHaveLength(2)
    expect((calls[1] ?? 0) - (calls[0] ?? 0)).toBe(250)
    // quiet: nothing more
    vi.advanceTimersByTime(1000)
    expect(calls).toHaveLength(2)
  })

  test('flush_runs_a_pending_call_now_and_cancel_drops_it', () => {
    let calls = 0
    const run = throttle(() => calls++, 250)
    run()
    run()
    run.flush()
    expect(calls).toBe(2)
    vi.advanceTimersByTime(500)
    expect(calls).toBe(2)
    run()
    run()
    run.cancel()
    vi.advanceTimersByTime(500)
    expect(calls).toBe(3)
  })
})
