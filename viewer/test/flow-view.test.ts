import { describe, expect, test } from 'vitest'
import { nextTick, reactive } from 'vue'
import { ARROW_OPACITY, FLOW_ARROWS, PRESSURE_LINES, useFlowView } from '../src/ui/flow-view'

describe('the perfusion in the URL', () => {
  test('on_is_1_off_is_0_or_none_anything_else_off_and_said', () => {
    for (const [param, what] of [
      [PRESSURE_LINES, 'pressure lines'],
      [FLOW_ARROWS, 'flow arrows'],
    ] as const) {
      expect(param.parse('1')).toEqual({ value: true, note: '' })
      for (const text of [undefined, '', '0']) {
        expect(param.parse(text)).toEqual({ value: false, note: '' })
      }
      expect(param.parse('yes')).toEqual({
        value: false,
        note: `The ${what} yes are neither 1 nor 0: they are off.`,
      })
      expect(param.format(true)).toBe('1')
      // off by the user: said, so that a page whose viewer has them on keeps them off
      expect(param.format(false)).toBe('0')
    }
  })

  test('the_arrows_opacity_within_0_and_1_else_1_and_said', () => {
    expect(ARROW_OPACITY.parse('0.35')).toEqual({ value: 0.35, note: '' })
    expect(ARROW_OPACITY.parse('0')).toEqual({ value: 0, note: '' })
    expect(ARROW_OPACITY.parse('1')).toEqual({ value: 1, note: '' })
    expect(ARROW_OPACITY.parse(undefined)).toEqual({ value: 1, note: '' })
    expect(ARROW_OPACITY.parse('')).toEqual({ value: 1, note: '' })
    for (const text of ['x', '-0.5', '1.5', 'NaN', ' ']) {
      expect(ARROW_OPACITY.parse(text)).toEqual({
        value: 1,
        note: `The arrows' opacity ${text} is not a share from 0 to 1: they are opaque.`,
      })
    }
    expect(ARROW_OPACITY.format(1)).toBe('')
    expect(ARROW_OPACITY.format(0.35)).toBe('0.35')
    expect(ARROW_OPACITY.format(0)).toBe('0')
    // the slider's steps of 0.05, without the rounding of their sum
    expect(ARROW_OPACITY.format(0.1 + 0.2)).toBe('0.3')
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

  test('a_value_given_at_first_which_the_view_does_not_take_is_told_and_said', () => {
    const reported: string[] = []
    const notes: Record<string, string> = {}
    const view = useFlowView(
      () => ({ plines: 'yes', arrows: '0', aop: '2' }),
      (name, text) => reported.push(`${name}=${text}`),
      (name, note) => (notes[name] = note),
    )
    expect([view.plines.value, view.arrows.value, view.aop.value]).toEqual([false, false, 1])
    expect(reported).toEqual(['plines=0', 'aop='])
    expect(notes).toEqual({
      plines: 'The pressure lines yes are neither 1 nor 0: they are off.',
      arrows: '',
      aop: "The arrows' opacity 2 is not a share from 0 to 1: they are opaque.",
    })
    // the user's choice ends the note of its own parameter
    view.aop.value = 0.5
    expect(notes.aop).toBe('')
    expect(notes.plines).not.toBe('')
  })
})
