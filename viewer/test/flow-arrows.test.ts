// The legend of the flow arrows of the 3D view (src/ui/flow-arrows.ts): its ticks, the constants
// of the length and the grid. Their state in the URL: flow-view.test.ts.
import { describe, expect, test } from 'vitest'
import { arrowScale } from '../src/gpu3d/arrows'
import { arrowLegend } from '../src/ui/flow-arrows'

describe('the legend of the flow arrows', () => {
  test('its_ticks_are_0_half_the_fastest_and_the_fastest', () => {
    const scale = arrowScale(13, 25)
    if (!scale) throw new Error('no scale')
    const legend = arrowLegend(scale, 'cut')
    // the colour is linear in the speed: 0, half the fastest, the fastest
    expect(legend.ticks).toEqual([
      { at: 0, text: '0' },
      { at: 0.5, text: '6.50' },
      { at: 1, text: '13.0' },
    ])
    expect(legend.scale).toBe('a = 4.33 µm, v₀ = 0.130 µm/s')
    expect(legend.grid).toBe(
      'One every 25.0 µm on the cut: the length of the speed in its plane, the colour of the speed',
    )
    expect(arrowLegend(scale, 'volume').grid).toBe('One every 25.0 µm in the volume')
  })
})
