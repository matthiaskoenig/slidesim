import { describe, expect, test } from 'vitest'
import {
  parseFdinfo,
  sharedBy,
  shareBetween,
  type DrmClient,
  type Snapshot,
} from '../e2e/gpu-share'

/** The fdinfo of an i915 client with `render` ns on the render engine and `video` on video. */
function i915(id: number, render: number, video = 0): string {
  return [
    'pos:\t0',
    'flags:\t02104002',
    'drm-driver:\ti915',
    `drm-client-id:\t${String(id)}`,
    'drm-pdev:\t0000:00:02.0',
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

function snapshot(at: number, clients: [string, string][]): Snapshot {
  const map = new Map<string, { name: string; client: DrmClient }>()
  for (const [name, text] of clients) {
    const client = parseFdinfo(text)
    if (client) map.set(client.key, { name, client })
  }
  return { at, clients: map }
}

describe('gpu share', () => {
  test('an_i915_fdinfo_gives_its_engines_ns_and_capacity', () => {
    const client = parseFdinfo(i915(26, 649825589920, 7))
    expect(client?.key).toBe('0000:00:02.0/26')
    expect(client?.engines.get('render')).toEqual({ ns: 649825589920n, capacity: 1 })
    expect(client?.engines.get('video')).toEqual({ ns: 7n, capacity: 2 })
  })

  test('another_file_is_no_client', () => {
    expect(parseFdinfo('pos:\t0\nflags:\t02\nmnt_id:\t15\n')).toBeUndefined()
  })

  test('the_share_is_the_busiest_engine_summed_over_the_clients', () => {
    // over 1 s: firefox 450 ms and gnome-shell 50 ms of the render engine, a video engine of two
    // half busy (a quarter of the class)
    const before = snapshot(0, [
      ['firefox-bin', i915(51, 1e9, 0)],
      ['gnome-shell', i915(26, 2e9)],
    ])
    const after = snapshot(1000, [
      ['firefox-bin', i915(51, 1.45e9, 0.5e9)],
      ['gnome-shell', i915(26, 2.05e9)],
    ])
    const share = shareBetween(before, after)
    expect(share.share).toBeCloseTo(0.5)
    expect(share.users.map(({ name }) => name)).toEqual(['firefox-bin', 'gnome-shell'])
    expect(share.users[0]?.share).toBeCloseTo(0.45)
    expect(sharedBy(share)).toBe(
      'other processes used 50 % of the GPU (firefox-bin 45 %, gnome-shell 5 %)',
    )
  })

  test('xe_cycles_are_shares_of_the_total_cycles', () => {
    const before = snapshot(0, [['chrome', xe(3, 100, 1000)]])
    const after = snapshot(500, [['chrome', xe(3, 400, 2000)]])
    expect(shareBetween(before, after).share).toBeCloseTo(0.3)
  })

  test('a_client_of_one_snapshot_alone_counts_nothing', () => {
    const before = snapshot(0, [['old', i915(1, 5e9)]])
    const after = snapshot(1000, [['new', i915(2, 9e9)]])
    const share = shareBetween(before, after)
    expect(share.share).toBe(0)
    expect(sharedBy(share)).toBe('other processes used 0 % of the GPU (none)')
  })
})
