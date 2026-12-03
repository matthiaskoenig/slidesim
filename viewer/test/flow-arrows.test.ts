// The legend of the flow arrows of the 2D and the 3D view (src/ui/flow-arrows.ts): its ticks, the constants
// of the length and the grid. Their state in the URL: flow-view.test.ts.
import { describe, expect, test } from 'vitest'
import { arrowScale } from '../src/gpu3d/arrows'
import { arrowLegend, flowLegends } from '../src/ui/flow-arrows'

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

describe('the legends of the perfusion of the panels', () => {
  const scale = arrowScale(13, 25)
  const label = (key: string) => `panel ${key}`

  test('one_for_the_panels_alike_the_lines_in_it', () => {
    const arrows = { scale, where: 'cut' as const }
    expect(
      flowLegends(
        200,
        [
          { key: 'S', arrows },
          { key: 'P', arrows: { ...arrows } },
        ],
        label,
      ),
    ).toEqual([{ key: 'all', lines: 200, arrows, panel: undefined }])
    // the lines alone, and nothing
    expect(flowLegends(50, [{ key: 'S', arrows: undefined }], label)).toEqual([
      { key: 'all', lines: 50, arrows: undefined, panel: undefined },
    ])
    expect(flowLegends(undefined, [{ key: 'S', arrows: undefined }], label)).toEqual([])
  })

  test('one_per_panel_named_where_their_arrows_differ', () => {
    const near = { scale, where: 'cut' as const }
    const far = { scale: arrowScale(13, 50), where: 'cut' as const }
    expect(
      flowLegends(
        200,
        [
          { key: 'S', arrows: near },
          { key: 'P', arrows: undefined },
          { key: 'Q', arrows: far },
        ],
        label,
      ),
    ).toEqual([
      { key: 'S', lines: 200, arrows: near, panel: 'panel S' },
      { key: 'Q', lines: undefined, arrows: far, panel: 'panel Q' },
    ])
  })
})
