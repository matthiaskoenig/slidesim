// What the larger device limits (src/gpu/device.ts asks for the adapter's largest buffers) do and
// do not change: the voxel atlas's budget is held to the device's largest buffer, with a note
// where it is cut (voxel/gpu/atlas.ts `atlasBudget`); the 3D iso-surfaces' buffer grows to its
// own bound, not to the device's (src/gpu3d/iso-pass.ts `isoBufferBytes`).
import { describe, expect, test } from 'vitest'
import { isoBufferBytes } from '../src/gpu3d/iso-pass'
import { atlasBudget } from '../voxel/gpu/atlas'

const MIB = 1024 ** 2

describe('the limits of the device', () => {
  test('the_atlas_budget_is_held_to_the_largest_buffer_and_says_so', () => {
    expect(atlasBudget(512 * MIB, { maxBufferSize: 4 * 1024 * MIB })).toEqual({
      bytes: 512 * MIB,
      note: '',
    })
    const cut = atlasBudget(1024 * MIB, { maxBufferSize: 256 * MIB })
    expect(cut.bytes).toBe(256 * MIB)
    expect(cut.note).toBe('the GPU holds an atlas of at most 256 MiB: ?budget=1024 taken as 256')
  })

  test('the_iso_surfaces_grow_to_their_own_bound_whatever_the_device_allows', () => {
    // 128 MiB, as the default device had it: 4 GiB would starve the atlas of an integrated GPU
    expect(
      isoBufferBytes({
        maxBufferSize: 4 * 1024 * MIB,
        maxStorageBufferBindingSize: 2 * 1024 * MIB,
      }),
    ).toBe(128 * MIB)
    expect(isoBufferBytes({ maxBufferSize: 64 * MIB, maxStorageBufferBindingSize: 64 * MIB })).toBe(
      64 * MIB,
    )
  })
})
