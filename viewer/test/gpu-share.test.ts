import { describe, expect, test } from 'vitest'
import {
  ATTEMPTS,
  parseFdinfo,
  QUIET_WINDOW_MS,
  QuietGpu,
  sharedBy,
  shareBetween,
  snapshot,
  type DrmClient,
  type ProcFs,
  type QuietDeps,
  type Snapshot,
} from '../e2e/gpu-share'

/** The fdinfo of an i915 client with `render` ns on the render engine and `video` on video. */
function i915(id: number, render: number, video = 0, pdev = '0000:00:02.0'): string {
  return [
    'pos:\t0',
    'flags:\t02104002',
    'drm-driver:\ti915',
    `drm-client-id:\t${String(id)}`,
    `drm-pdev:\t${pdev}`,
    'drm-total-system0:\t1540580 KiB',
    `drm-engine-render:\t${String(render)} ns`,
    'drm-engine-copy:\t0 ns',
    `drm-engine-video:\t${String(video)} ns`,
    'drm-engine-capacity-video:\t2',
  ].join('\n')
}

/** The fdinfo of an xe client with `cycles` of `total` on the render class. */
function xe(id: number, cycles: number, total: number): string {
  return [
    'drm-driver:\txe',
    `drm-client-id:\t${String(id)}`,
    'drm-pdev:\t0000:03:00.0',
    `drm-cycles-rcs:\t${String(cycles)}`,
    `drm-total-cycles-rcs:\t${String(total)}`,
  ].join('\n')
}

/** A snapshot at `at` ms of the clients `[process name, fdinfo]` of the other processes. */
function snap(at: number, clients: [string, string][]): Snapshot {
  const map = new Map<string, { name: string; client: DrmClient }>()
  for (const [name, text] of clients) {
    const client = parseFdinfo(text)
    if (client) map.set(client.key, { name, client })
  }
  return { at, clients: map }
}

describe('fdinfo', () => {
  test('an_i915_fdinfo_gives_its_engines_ns_and_capacity', () => {
    const client = parseFdinfo(i915(26, 649825589920, 7))
    expect(client?.key).toBe('0000:00:02.0/26')
    expect(client?.engines.get('render')).toEqual({ ns: 649825589920n, capacity: 1 })
    expect(client?.engines.get('video')).toEqual({ ns: 7n, capacity: 2 })
  })

  test('another_file_is_no_client', () => {
    expect(parseFdinfo('pos:\t0\nflags:\t02\nmnt_id:\t15\n')).toBeUndefined()
  })

  test('the_same_client_id_on_two_devices_is_two_clients', () => {
    const before = snap(0, [
      ['a', i915(3, 0)],
      ['b', i915(3, 0, 0, '0000:03:00.0')],
    ])
    const after = snap(1000, [
      ['a', i915(3, 0.1e9)],
      ['b', i915(3, 0.2e9, 0, '0000:03:00.0')],
    ])
    expect(before.clients.size).toBe(2)
    // each device's render engine its own, the sum of the two
    expect(shareBetween(before, after)?.share).toBeCloseTo(0.3)
  })
})

describe('the share between two snapshots', () => {
  test('is_the_busiest_engine_summed_over_the_clients', () => {
    // over 1 s: firefox 450 ms and gnome-shell 50 ms of the render engine, a video engine of two
    // half busy (a quarter of the class)
    const before = snap(0, [
      ['firefox-bin', i915(51, 1e9, 0)],
      ['gnome-shell', i915(26, 2e9)],
    ])
    const after = snap(1000, [
      ['firefox-bin', i915(51, 1.45e9, 0.5e9)],
      ['gnome-shell', i915(26, 2.05e9)],
    ])
    const share = shareBetween(before, after)
    expect(share?.share).toBeCloseTo(0.5)
    expect(share?.users.map(({ name }) => name)).toEqual(['firefox-bin', 'gnome-shell'])
    expect(share?.users[0]?.share).toBeCloseTo(0.45)
    expect(sharedBy(share)).toBe(
      'other processes used 50 % of the GPU (firefox-bin 45 %, gnome-shell 5 %)',
    )
  })

  test('sums_the_clients_of_a_process_name', () => {
    const before = snap(0, [
      ['firefox-bin', i915(1, 0)],
      ['firefox-bin', i915(2, 0)],
    ])
    const after = snap(1000, [
      ['firefox-bin', i915(1, 0.1e9)],
      ['firefox-bin', i915(2, 0.15e9)],
    ])
    expect(shareBetween(before, after)?.users).toEqual([{ name: 'firefox-bin', share: 0.25 }])
  })

  test('xe_cycles_are_shares_of_the_total_cycles', () => {
    const before = snap(0, [['chrome', xe(3, 100, 1000)]])
    const after = snap(500, [['chrome', xe(3, 400, 2000)]])
    expect(shareBetween(before, after)?.share).toBeCloseTo(0.3)
  })

  test('a_client_opened_in_the_window_counts_all_its_time', () => {
    // a page which opened its client during the window and drew 600 ms of its 1 s: seen
    const before = snap(0, [['gnome-shell', i915(26, 5e9)]])
    const after = snap(1000, [
      ['gnome-shell', i915(26, 5.05e9)],
      ['chrome', i915(80, 0.6e9)],
    ])
    expect(shareBetween(before, after)?.share).toBeCloseTo(0.65)
    // never more than the whole engine
    const late = snap(1000, [['chrome', i915(81, 9e9)]])
    expect(shareBetween(before, late)?.share).toBe(1)
  })

  test('a_client_closed_in_the_window_is_left_out', () => {
    const before = snap(0, [['old', i915(1, 5e9)]])
    const after = snap(1000, [])
    expect(shareBetween(before, after)?.share).toBe(0)
  })

  test('a_counter_which_went_back_counts_as_a_new_client', () => {
    // client id 7 closed and reused by another within the window: its time since it opened
    const before = snap(0, [['old', i915(7, 5e9)]])
    const after = snap(1000, [['new', i915(7, 0.3e9)]])
    expect(shareBetween(before, after)?.share).toBeCloseTo(0.3)
    // xe's cycles which went back: none
    const cycles = shareBetween(
      snap(0, [['a', xe(3, 500, 1000)]]),
      snap(500, [['b', xe(3, 100, 2000)]]),
    )
    expect(cycles?.share).toBe(0)
  })

  test('an_engine_on_one_side_alone', () => {
    const was = parseFdinfo(i915(4, 1e9))
    const now = parseFdinfo(i915(4, 1.1e9))
    if (!was || !now) throw new Error('no client')
    // the video engine only after (new in the window: all its time) and the copy engine only
    // before (left out)
    was.engines.delete('video')
    now.engines.delete('copy')
    now.engines.set('video', { ns: 400_000_000n, capacity: 1 })
    const before: Snapshot = {
      at: 0,
      clients: new Map([[was.key, { name: 'p', client: was }]]),
    }
    const after: Snapshot = {
      at: 1000,
      clients: new Map([[now.key, { name: 'p', client: now }]]),
    }
    expect(shareBetween(before, after)?.share).toBeCloseTo(0.4)
  })

  test('no_client_of_another_process_is_unknown_not_none', () => {
    const nothing = shareBetween(snap(0, []), snap(1000, []))
    expect(nothing).toBeUndefined()
    expect(sharedBy(nothing)).toBe("the GPU's other users unknown (no DRM client statistics)")
    // another process's client seen, idle: none
    const idle = shareBetween(
      snap(0, [['gnome-shell', i915(26, 1e9)]]),
      snap(1000, [['gnome-shell', i915(26, 1e9)]]),
    )
    expect(sharedBy(idle)).toBe('other processes used 0 % of the GPU (none)')
  })
})

/** A fake /proc of `processes`: pid to [parent, name, fds: fd to [link, fdinfo]]. */
function fakeProc(
  processes: Record<number, [number, string, Record<string, [string, string]>] | 'denied'>,
): ProcFs {
  const denied = () => Object.assign(new Error('EACCES'), { code: 'EACCES' })
  const parts = (path: string) => path.split('/').slice(2)
  return {
    root: '/proc',
    readdir: (path) => {
      const [proc, sub] = parts(path)
      if (proc === undefined) return Promise.resolve(Object.keys(processes).concat('self'))
      const entry = processes[Number(proc)]
      if (entry === 'denied') return Promise.reject(denied())
      if (!entry || sub !== 'fd') return Promise.reject(new Error('ENOENT'))
      return Promise.resolve(Object.keys(entry[2]))
    },
    readFile: (path) => {
      const [proc, sub, fd] = parts(path)
      const entry = processes[Number(proc)]
      if (!entry) return Promise.reject(new Error('ENOENT'))
      if (sub === 'stat') {
        const [parent, name] = entry === 'denied' ? [1, 'secret'] : entry
        return Promise.resolve(`${String(proc)} (${name}) S ${String(parent)} 1 1 0`)
      }
      if (entry === 'denied') return Promise.reject(denied())
      const file = fd === undefined ? undefined : entry[2][fd]
      return file ? Promise.resolve(file[1]) : Promise.reject(new Error('ENOENT'))
    },
    readlink: (path) => {
      const [proc, , fd] = parts(path)
      const entry = processes[Number(proc)]
      if (!entry || entry === 'denied' || fd === undefined)
        return Promise.reject(new Error('ENOENT'))
      const file = entry[2][fd]
      return file ? Promise.resolve(file[0]) : Promise.reject(new Error('ENOENT'))
    },
  }
}

describe('snapshot', () => {
  test('reads_the_clients_of_the_other_processes_but_not_its_own', async () => {
    const fs = fakeProc({
      1: [0, 'systemd', {}],
      // the test (100), its browser (101) and the browser's GPU process (102)
      100: [1, 'node', {}],
      101: [100, 'chrome', {}],
      102: [101, 'chrome (gpu)', { '30': ['/dev/dri/renderD128', i915(90, 5e9)] }],
      // others: the desktop, with a file which is no DRM device and one which is no client
      200: [
        1,
        'gnome-shell',
        {
          '3': ['/dev/dri/card1', i915(26, 7e9)],
          '4': ['/home/user/log', 'pos:\t0'],
          '5': ['/dev/dri/renderD128', 'pos:\t0\nflags:\t02'],
        },
      ],
      // two files of one client: one client
      300: [
        1,
        'firefox-bin',
        {
          '8': ['/dev/dri/renderD128', i915(51, 1e9)],
          '9': ['/dev/dri/renderD128', i915(51, 1e9)],
        },
      ],
      // another user's process: its files cannot be read
      400: 'denied',
    })
    let clock = 10
    const taken = await snapshot(fs, 100, () => (clock += 10))
    expect([...taken.clients.keys()].sort()).toEqual(['0000:00:02.0/26', '0000:00:02.0/51'])
    expect([...taken.clients.values()].map(({ name }) => name).sort()).toEqual([
      'firefox-bin',
      'gnome-shell',
    ])
    // the middle of the reads
    expect(taken.at).toBe(25)
  })

  test('its_own_clients_alone_visible_is_unknown', async () => {
    // /proc with hidepid, or the other users' processes not readable: the test's own browser alone
    const fs = fakeProc({
      100: [1, 'node', {}],
      102: [100, 'chrome (gpu)', { '30': ['/dev/dri/renderD128', i915(90, 5e9)] }],
      200: 'denied',
      300: 'denied',
    })
    const before = await snapshot(fs, 100)
    const after = await snapshot(fs, 100)
    expect(before.clients.size).toBe(0)
    expect(sharedBy(shareBetween(before, after))).toBe(
      "the GPU's other users unknown (no DRM client statistics)",
    )
  })

  test('no_proc_is_no_client_seen', async () => {
    const fs: ProcFs = {
      root: '/proc',
      readdir: () => Promise.reject(new Error('ENOENT')),
      readFile: () => Promise.reject(new Error('ENOENT')),
      readlink: () => Promise.reject(new Error('ENOENT')),
    }
    const taken = await snapshot(fs, 100)
    expect(taken.clients.size).toBe(0)
    expect(shareBetween(taken, taken)).toBeUndefined()
  })
})

/**
 * A machine whose other process keeps `busy` of the GPU busy (changed by the test), on a fake
 * clock which the sleeps and the measurements move: the deps of `QuietGpu`, its log, and the
 * measurement (`ms` long).
 */
function machine(ms = 3_000, seen = 1) {
  const state = { busy: 0, clock: 0, ns: 0, snapshots: 0, measured: 0, log: [] as string[] }
  const advance = (by: number) => {
    state.ns += by * 1e6 * state.busy
    state.clock += by
  }
  const deps: QuietDeps = {
    snapshot: () => {
      state.snapshots++
      return Promise.resolve(snap(state.clock, seen ? [['firefox-bin', i915(51, state.ns)]] : []))
    },
    sleep: (by) => {
      advance(by)
      return Promise.resolve()
    },
    now: () => state.clock,
    log: (text) => state.log.push(text),
  }
  const measure = () => {
    advance(ms)
    state.measured++
    return Promise.resolve(state.measured)
  }
  return { state, deps, measure }
}

describe('QuietGpu', () => {
  test('off_a_gpu_it_just_measures', async () => {
    const { state, deps, measure } = machine()
    const measured = await new QuietGpu(false, 60_000, deps).measure(measure)
    expect(measured).toEqual({ value: 1, others: 'the GPU not watched', shared: false })
    expect(state.snapshots).toBe(0)
  })

  test('on_a_quiet_gpu_it_measures_once', async () => {
    const { state, deps, measure } = machine()
    state.busy = 0.05
    const measured = await new QuietGpu(true, 60_000, deps).measure(measure)
    expect(measured.value).toBe(1)
    expect(measured.shared).toBe(false)
    expect(measured.others).toBe('other processes used 5 % of the GPU (firefox-bin 5 %)')
    expect(state.log).toEqual([])
  })

  test('a_gpu_which_stays_busy_ends_in_the_last_measurement_shared', async () => {
    const { state, deps, measure } = machine()
    state.busy = 0.5
    const quiet = new QuietGpu(true, 20_000, deps)
    const measured = await quiet.measure(measure)
    // the budget spent waiting before the first measurement: no attempt again
    expect(state.measured).toBe(1)
    expect(measured.shared).toBe(true)
    expect(measured.others).toBe('other processes used 50 % of the GPU (firefox-bin 50 %)')
    expect(state.clock).toBeLessThan(20_000 + QUIET_WINDOW_MS + 3_000 + 1)
    expect(state.log).toEqual([
      'waiting for a quiet GPU: other processes used 50 % of the GPU (firefox-bin 50 %)',
      'no more waiting for a quiet GPU: the budget of the test spent',
    ])
    // the next measurement of the test: no more waiting, measured once
    const clock = state.clock
    const next = await quiet.measure(measure)
    expect(next.shared).toBe(true)
    expect(state.measured).toBe(2)
    expect(state.clock - clock).toBe(3_000)
  })

  test('a_gpu_busy_during_each_measurement_is_measured_attempts_times', async () => {
    const { state, deps } = machine()
    // quiet while it waits, busy while it measures
    const measure = () => {
      state.busy = 0.4
      state.ns += 3_000 * 1e6 * state.busy
      state.clock += 3_000
      state.busy = 0
      state.measured++
      return Promise.resolve(state.measured)
    }
    const measured = await new QuietGpu(true, 60_000, deps).measure(measure)
    expect(state.measured).toBe(ATTEMPTS)
    expect(measured.value).toBe(ATTEMPTS)
    expect(measured.shared).toBe(true)
    expect(state.log.filter((line) => line.startsWith('measured again'))).toHaveLength(ATTEMPTS - 1)
  })

  test('a_gpu_busy_for_a_while_is_waited_for', async () => {
    const { state, deps, measure } = machine()
    state.busy = 0.6
    const wait = deps.sleep
    // quiet after 5 s
    deps.sleep = async (by) => {
      await wait(by)
      if (state.clock >= 5_000) state.busy = 0
    }
    const measured = await new QuietGpu(true, 60_000, deps).measure(measure)
    expect(measured.shared).toBe(false)
    expect(state.measured).toBe(1)
    expect(state.log).toEqual([
      'waiting for a quiet GPU: other processes used 60 % of the GPU (firefox-bin 60 %)',
    ])
  })

  test('the_share_unknown_it_measures_once_and_says_so', async () => {
    const { state, deps, measure } = machine(3_000, 0)
    const measured = await new QuietGpu(true, 60_000, deps).measure(measure)
    expect(measured.shared).toBe(false)
    expect(measured.others).toBe("the GPU's other users unknown (no DRM client statistics)")
    expect(state.measured).toBe(1)
    expect(state.clock).toBe(QUIET_WINDOW_MS + 3_000)
  })
})
