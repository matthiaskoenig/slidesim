import { describe, expect, test } from 'vitest'
import { nextTick, reactive } from 'vue'
import {
  formatArrowOpacity,
  formatOn,
  parseArrowOpacity,
  parseOn,
  useFlowView,
} from '../src/ui/flow-view'

describe('the perfusion in the URL', () => {
  test('on_is_1_anything_else_off', () => {
    expect(parseOn('1')).toBe(true)
    for (const text of [undefined, '', '0', 'yes', 'on']) expect(parseOn(text)).toBe(false)
    expect(formatOn(true)).toBe('1')
    // off by the user: said, so that a page whose viewer has them on keeps them off
    expect(formatOn(false)).toBe('0')
  })

  test('the_arrows_opacity_within_0_and_1_else_1', () => {
    expect(parseArrowOpacity('0.35')).toBe(0.35)
    expect(parseArrowOpacity('0')).toBe(0)
    expect(parseArrowOpacity('1')).toBe(1)
    for (const text of [undefined, '', 'x', '-0.5', '1.5', 'NaN']) {
      expect(parseArrowOpacity(text)).toBe(1)
    }
    expect(formatArrowOpacity(1)).toBe('')
    expect(formatArrowOpacity(0.35)).toBe('0.35')
    // the slider's steps of 0.05, without the rounding of their sum
    expect(formatArrowOpacity(0.1 + 0.2)).toBe('0.3')
  })

  test('the_host_choice_shown_the_user_choice_reported_once', async () => {
    const props = reactive<{
      plines?: string | undefined
      arrows?: string | undefined
      aop?: string | undefined
    }>({ arrows: '1' })
    const reported: string[] = []
    const view = useFlowView(
      () => props,
      (name, text) => reported.push(`${name}=${text}`),
    )
    expect([view.plines.value, view.arrows.value, view.aop.value]).toEqual([false, true, 1])
    // the user
    view.plines.value = true
    view.aop.value = 0.5
    await nextTick()
    expect(reported).toEqual(['plines=1', 'aop=0.5'])
    // the host echoes what was reported: nothing more
    props.plines = '1'
    props.aop = '0.5'
    await nextTick()
    expect(reported).toEqual(['plines=1', 'aop=0.5'])
    // the host's own choice: shown, not reported back
    props.arrows = undefined
    await nextTick()
    expect(view.arrows.value).toBe(false)
    expect(reported).toEqual(['plines=1', 'aop=0.5'])
    // a value the view does not take: shown as it takes it, and the address told so
    props.aop = '7'
    await nextTick()
    expect(view.aop.value).toBe(1)
    expect(reported).toEqual(['plines=1', 'aop=0.5', 'aop='])
    // the user switches the lines off: said, as the host's page may have them on
    reported.length = 0
    view.plines.value = false
    await nextTick()
    expect(reported).toEqual(['plines=0'])
    props.plines = '0'
    await nextTick()
    expect(reported).toEqual(['plines=0'])
    expect(view.plines.value).toBe(false)
  })

  test('a_value_given_at_first_which_the_view_does_not_take_is_told', () => {
    const reported: string[] = []
    const view = useFlowView(
      () => ({ plines: 'yes', arrows: '0', aop: '2' }),
      (name, text) => reported.push(`${name}=${text}`),
    )
    expect([view.plines.value, view.arrows.value, view.aop.value]).toEqual([false, false, 1])
    expect(reported).toEqual(['plines=0', 'aop='])
  })
})
