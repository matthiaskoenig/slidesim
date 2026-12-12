// The 3D pick of the voxel engine: where a ray enters the box a volume view keeps (`rayEntry`), the
// queue of a pointer's picks (`PickQueue`), and what the probe keeps of a pick told
// (src/ui/probe3d.ts): a pick of another time is never shown, a new time drops only a pick on an
// iso-surface.
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'
import type { Vec3 } from '../src/gpu3d/orbit'
import { probeAtNewTime, voxelPickTold, type Probe3d } from '../src/ui/probe3d'
import { PickQueue, rayEntry, type VoxelPick } from '../voxel/gpu/pick-pass'

const BOX = { min: [0, 0, 0] as Vec3, max: [100, 50, 20] as Vec3 }

describe('where a ray enters the box', () => {
  test('a_ray_from_above_enters_through_the_top_face_exactly_on_it', () => {
    const p = rayEntry([30, 10, 120], [36, 13, -80], BOX)
    expect(p?.[2]).toBe(20)
    expect(p?.[0]).toBeCloseTo(33, 12)
    expect(p?.[1]).toBeCloseTo(11.5, 12)
  })

  test('a_ray_entering_through_a_side_takes_that_face', () => {
    // from beside x = 0, down a little: it meets x = 0 before the top's plane
    const p = rayEntry([-50, 25, 15], [150, 25, 5], BOX)
    expect(p).toEqual([0, 25, 12.5])
    // from beside x = 100, the other way
    expect(rayEntry([300, 25, 10], [-100, 25, 10], BOX)).toEqual([100, 25, 10])
  })

  test('a_ray_beside_the_box_or_ending_before_it_meets_nothing', () => {
    expect(rayEntry([-50, 60, 10], [150, 60, 10], BOX)).toBeUndefined()
    // parallel to y, outside the box's x
    expect(rayEntry([120, -10, 10], [120, 80, 10], BOX)).toBeUndefined()
    // the segment ends before the box
    expect(rayEntry([50, 25, 100], [50, 25, 40], BOX)).toBeUndefined()
  })

  test('a_ray_starting_within_the_box_enters_at_its_start', () => {
    expect(rayEntry([50, 25, 10], [50, 25, -100], BOX)).toEqual([50, 25, 10])
  })
})

describe('the picks of a pointer', () => {
  /** The animation frames asked for, run by `frame`. */
  let frames: Map<number, FrameRequestCallback>
  let next = 1
  const frame = async (): Promise<void> => {
    const now = [...frames.values()]
    frames.clear()
    for (const fn of now) fn(0)
    // the picks run settle
    await new Promise((resolve) => setTimeout(resolve, 0))
  }

  beforeEach(() => {
    frames = new Map()
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => {
      const id = next++
      frames.set(id, fn)
      return id
    })
    vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id))
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  /** A queue whose picks wait until released, and what it told. */
  function held() {
    const runs: { at: [number, number]; release: (v: string) => void; fail: (e: Error) => void }[] =
      []
    const told: [string | undefined, [number, number]][] = []
    const queue = new PickQueue<string>(
      (at) =>
        new Promise<string>((release, fail) => {
          runs.push({ at, release, fail })
        }),
      (result, at) => told.push([result, at]),
    )
    return { queue, runs, told }
  }

  test('the_asks_of_a_frame_are_one_pick_at_the_last_position', async () => {
    const { queue, runs, told } = held()
    queue.ask([1, 1])
    queue.ask([2, 2])
    queue.ask([3, 3])
    expect(runs).toHaveLength(0)
    await frame()
    expect(runs.map((r) => r.at)).toEqual([[3, 3]])
    runs[0]?.release('c')
    await frame()
    expect(told).toEqual([['c', [3, 3]]])
  })

  test('asks_while_a_pick_runs_wait_for_it_and_only_the_last_runs', async () => {
    const { queue, runs, told } = held()
    queue.ask([1, 1])
    await frame()
    queue.ask([2, 2])
    queue.ask([3, 3])
    await frame()
    // one in flight
    expect(runs).toHaveLength(1)
    runs[0]?.release('a')
    await frame()
    await frame()
    expect(runs.map((r) => r.at)).toEqual([
      [1, 1],
      [3, 3],
    ])
    runs[1]?.release('c')
    await frame()
    expect(told).toEqual([
      ['a', [1, 1]],
      ['c', [3, 3]],
    ])
  })

  test('a_pick_in_flight_when_cleared_is_not_told', async () => {
    const { queue, runs, told } = held()
    queue.ask([1, 1])
    await frame()
    queue.ask([2, 2])
    queue.clear()
    runs[0]?.release('a')
    await frame()
    await frame()
    // neither the one in flight nor the one asked
    expect(told).toEqual([])
    expect(runs).toHaveLength(1)
  })

  test('a_pick_which_fails_is_told_as_none_and_said', async () => {
    const said = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const { queue, runs, told } = held()
    queue.ask([1, 1])
    await frame()
    runs[0]?.fail(new Error('a buffer destroyed'))
    await frame()
    expect(told).toEqual([[undefined, [1, 1]]])
    expect(said).toHaveBeenCalledTimes(1)
    expect(String(said.mock.calls[0]?.[1])).toContain('a buffer destroyed')
    // and the next picks again
    queue.ask([2, 2])
    await frame()
    runs[1]?.release('b')
    await frame()
    expect(told.at(-1)).toEqual(['b', [2, 2]])
  })
})

describe('the probe of a voxel store in the 3D view', () => {
  const pick = (surface: VoxelPick['surface']): VoxelPick => ({
    um: [1, 2, 3],
    ray: [0, 0, -1],
    reach: 1,
    surface,
  })
  const held: Probe3d = { um: [5, 5, 5], panel: 'field:ged', surface: 'entry' }

  test('a_pick_of_the_time_shown_is_the_probe', () => {
    expect(voxelPickTold(held, 'cells:ged', pick('tube'), 4, 4)).toEqual({
      um: [1, 2, 3],
      panel: 'cells:ged',
      surface: 'tube',
    })
    // nothing picked there, or the pointer away: no probe, also where another panel holds the
    // point (only the panel with the mouse or the last tap picks: a tap on nothing there clears
    // the point the tap before picked elsewhere)
    expect(voxelPickTold(held, 'cells:ged', null, 4, 4)).toBeUndefined()
    expect(voxelPickTold(held, 'field:ged', null, 4, 4)).toBeUndefined()
  })

  test('a_pick_in_flight_across_a_time_change_is_not_shown', () => {
    // asked in the view of time 3, told once time 4 is shown: the probe stays as it was
    expect(voxelPickTold(held, 'cells:ged', pick('iso'), 3, 4)).toBe(held)
    expect(voxelPickTold(held, 'cells:ged', null, 3, 4)).toBe(held)
    expect(voxelPickTold(undefined, 'cells:ged', pick('entry'), 3, 4)).toBeUndefined()
  })

  test('a_new_time_drops_a_point_on_an_iso_surface_only', () => {
    // an iso-surface is of its time; where a ray enters the grid and the tubes are the same at
    // every time; the FEM viewer's points (no surface said) stay
    expect(probeAtNewTime({ ...held, surface: 'iso' })).toBeUndefined()
    expect(probeAtNewTime(held)).toBe(held)
    const tube: Probe3d = { ...held, surface: 'tube', vessel: { segment: 1, tree: 'A', radius: 2 } }
    expect(probeAtNewTime(tube)).toBe(tube)
    const fem: Probe3d = { um: [1, 1, 1], panel: 'u' }
    expect(probeAtNewTime(fem)).toBe(fem)
    expect(probeAtNewTime(undefined)).toBeUndefined()
  })
})
