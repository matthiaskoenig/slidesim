import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'
import { acquireDevice, currentDevice, releaseDevice, shareDevice } from '../src/gpu/device'

interface FakeDevice {
  id: number
  destroyed: number
  lose: () => void
  destroy: () => void
  lost: Promise<{ reason: string; message: string }>
  addEventListener: () => void
}

let made: FakeDevice[] = []

/** A device whose loss the test triggers. */
function fakeDevice(): FakeDevice {
  let lose: (info: { reason: string; message: string }) => void = () => undefined
  const lost = new Promise<{ reason: string; message: string }>((done) => (lose = done))
  const device: FakeDevice = {
    id: made.length,
    destroyed: 0,
    lost,
    lose: () => {
      lose({ reason: 'unknown', message: 'reset' })
    },
    destroy: () => {
      device.destroyed++
      lose({ reason: 'destroyed', message: '' })
    },
    addEventListener: () => undefined,
  }
  made.push(device)
  return device
}

beforeEach(() => {
  made = []
  vi.stubGlobal('navigator', {
    gpu: {
      requestAdapter: () => Promise.resolve({ requestDevice: () => Promise.resolve(fakeDevice()) }),
    },
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
})

/** The microtasks of a loss settled. */
const settle = () => new Promise((done) => setTimeout(done, 0))

describe('the device the renderers share', () => {
  test('one_device_for_all_renderers', async () => {
    const [a, b] = await Promise.all([shareDevice(), shareDevice()])
    expect(a).toBe(b)
    expect(made).toHaveLength(1)
    expect(await shareDevice()).toBe(a)
    expect(made).toHaveLength(1)
    releaseDevice()
    releaseDevice()
    expect(made[0]?.destroyed).toBe(0)
    releaseDevice()
    await settle()
    expect(made[0]?.destroyed).toBe(1)
  })

  test('a_lost_device_is_replaced_once_for_all', async () => {
    const first = await shareDevice()
    await shareDevice()
    made[0]?.lose()
    await settle()
    const [a, b] = await Promise.all([currentDevice(), currentDevice()])
    expect(a).toBe(b)
    expect(a).not.toBe(first)
    expect(made).toHaveLength(2)
    releaseDevice()
    releaseDevice()
    await settle()
    expect(made[1]?.destroyed).toBe(1)
  })

  test('a_renderer_which_takes_the_place_of_the_last_in_its_task_keeps_the_device', async () => {
    // the panels of one view switched for those of another: released and shared in one task
    const first = await shareDevice()
    releaseDevice()
    const second = await shareDevice()
    await settle()
    expect(second).toBe(first)
    expect(made).toHaveLength(1)
    expect(made[0]?.destroyed).toBe(0)
    releaseDevice()
    await settle()
    expect(made[0]?.destroyed).toBe(1)
  })

  test('a_release_a_share_and_a_release_before_the_end_destroy_the_device_once', async () => {
    const first = await shareDevice()
    releaseDevice()
    expect(await shareDevice()).toBe(first)
    releaseDevice()
    await settle()
    expect(made).toHaveLength(1)
    expect(made[0]?.destroyed).toBe(1)
  })

  test('a_device_lost_while_its_end_waits_is_not_destroyed', async () => {
    await shareDevice()
    releaseDevice()
    // lost before the timer of its end: forgotten by the loss, nothing left to destroy
    made[0]?.lose()
    await settle()
    expect(made[0]?.destroyed).toBe(0)
    const next = await shareDevice()
    expect(made).toHaveLength(2)
    expect(next).toBe(made[1])
    releaseDevice()
    await settle()
    expect(made[1]?.destroyed).toBe(1)
  })

  test('the_last_release_lets_the_next_share_start_anew', async () => {
    const first = await shareDevice()
    releaseDevice()
    await settle()
    const second = await shareDevice()
    expect(second).not.toBe(first)
    expect(made).toHaveLength(2)
    releaseDevice()
    await settle()
  })

  test('the_device_asks_for_the_adapter_s_largest_buffers', async () => {
    // a voxel atlas of 512 MiB needs a buffer of its size (the texture's clear) where the
    // default device allows 256 MiB: the GPU was lost at ?budget=512 on an Intel iGPU whose
    // adapter allows 4 GiB
    let asked: GPUDeviceDescriptor | undefined
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: () =>
          Promise.resolve({
            limits: { maxBufferSize: 4294967292, maxStorageBufferBindingSize: 2147483644 },
            requestDevice: (descriptor?: GPUDeviceDescriptor) => {
              asked = descriptor
              return Promise.resolve(fakeDevice())
            },
          }),
      },
    })
    await acquireDevice()
    expect(asked?.requiredLimits).toEqual({
      maxBufferSize: 4294967292,
      maxStorageBufferBindingSize: 2147483644,
    })
  })

  test('an_adapter_that_reports_neither_limit_gets_a_device_of_the_defaults', async () => {
    let asked: GPUDeviceDescriptor | undefined
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: () =>
          Promise.resolve({
            limits: {},
            requestDevice: (descriptor?: GPUDeviceDescriptor) => {
              asked = descriptor
              return Promise.resolve(fakeDevice())
            },
          }),
      },
    })
    const device = await acquireDevice()
    expect(device).toBeDefined()
    expect(asked?.requiredLimits).toEqual({})
  })
})
