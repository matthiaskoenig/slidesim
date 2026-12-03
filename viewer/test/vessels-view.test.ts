import { describe, expect, test } from 'vitest'
import { nextTick, ref } from 'vue'
import {
  formatTrees,
  formatWholeTrees,
  parseTrees,
  parseWholeTrees,
  VESSEL_OPACITY,
  vesselView,
} from '../src/ui/vessels'

const TREES = ['A', 'P', 'V', 'B']

describe('the trees shown in the address', () => {
  test('none_given_all_shown', () => {
    expect(parseTrees(undefined, TREES)).toEqual({ value: TREES, note: '' })
    expect(parseTrees('', TREES)).toEqual({ value: TREES, note: '' })
  })

  test('those_given_in_the_order_of_the_result', () => {
    expect(parseTrees('V,A', TREES)).toEqual({ value: ['A', 'V'], note: '' })
  })

  test('none_by_its_word', () => {
    expect(parseTrees('none', TREES)).toEqual({ value: [], note: '' })
  })

  test('a_tree_the_result_has_not_is_left_out_and_said', () => {
    expect(parseTrees('A,Q', TREES)).toEqual({
      value: ['A'],
      note: 'The result has no vessel tree Q (it has A, P, V, B).',
    })
    // none it has: all of them shown, as without the parameter
    expect(parseTrees('Q,R', TREES)).toEqual({
      value: TREES,
      note: 'The result has no vessel trees Q, R (it has A, P, V, B): all are shown.',
    })
  })

  test('as_the_address_holds_them', () => {
    expect(formatTrees(TREES, TREES)).toBe('')
    expect(formatTrees(['V', 'A'], TREES)).toBe('A,V')
    expect(formatTrees([], TREES)).toBe('none')
    for (const shown of [['A'], ['P', 'B'], [], TREES]) {
      expect(parseTrees(formatTrees(shown, TREES), TREES).value).toEqual(
        TREES.filter((t) => shown.includes(t)),
      )
    }
  })
})

describe('the opacity of the vessels in the address', () => {
  test('none_given_opaque', () => {
    expect(VESSEL_OPACITY.parse(undefined)).toEqual({ value: 1, note: '' })
    expect(VESSEL_OPACITY.parse('')).toEqual({ value: 1, note: '' })
  })

  test('a_share_from_0_to_1', () => {
    expect(VESSEL_OPACITY.parse('0.35')).toEqual({ value: 0.35, note: '' })
    expect(VESSEL_OPACITY.parse('0')).toEqual({ value: 0, note: '' })
  })

  test('another_value_is_opaque_and_said', () => {
    for (const text of ['1.5', '-0.1', 'half', 'NaN']) {
      expect(VESSEL_OPACITY.parse(text)).toEqual({
        value: 1,
        note: `The vessels' opacity ${text} is not a share from 0 to 1: they are opaque.`,
      })
    }
  })

  test('as_the_address_holds_it', () => {
    expect(VESSEL_OPACITY.format(1)).toBe('')
    expect(VESSEL_OPACITY.format(0.35)).toBe('0.35')
    expect(VESSEL_OPACITY.format(0)).toBe('0')
  })
})

describe('the whole trees in the address', () => {
  test('off_without_it_on_with_1', () => {
    expect(parseWholeTrees(undefined)).toEqual({ value: false, note: '' })
    expect(parseWholeTrees('')).toEqual({ value: false, note: '' })
    expect(parseWholeTrees('1')).toEqual({ value: true, note: '' })
    expect(parseWholeTrees('0')).toEqual({ value: false, note: '' })
  })

  test('another_value_is_off_and_said', () => {
    expect(parseWholeTrees('yes')).toEqual({
      value: false,
      note: "The whole trees yes is neither 1 nor 0: the trees are cut by the mesh's box.",
    })
  })

  test('as_the_address_holds_them', () => {
    expect(formatWholeTrees(true)).toBe('1')
    expect(formatWholeTrees(false)).toBe('')
  })
})

describe('the vessels of the view and the address', () => {
  /** A view of the host's `given`, and what it reported and said. */
  function made(
    given: { trees: string | undefined; vop: string | undefined; wtrees?: string | undefined },
    trees = TREES,
  ) {
    const host = ref(given)
    const reported: [string, string][] = []
    const notes: Record<string, string> = {}
    const view = vesselView(
      trees,
      () => host.value,
      (name, text) => reported.push([name, text]),
      (name, note) => (notes[name] = note),
    )
    return { host, reported, notes, view }
  }

  test('the_hosts_values_shown_nothing_reported', () => {
    const { view, reported, notes } = made({ trees: 'V,A', vop: '0.4' })
    expect(view.shown.value).toEqual(['A', 'V'])
    expect(view.opacity.value).toBe(0.4)
    // the order of the result's trees is the address's
    expect(reported).toEqual([['trees', 'A,V']])
    expect(notes).toEqual({ trees: '', vop: '', wtrees: '' })
  })

  test('what_the_view_does_not_take_is_said_and_the_address_takes_what_it_shows', () => {
    const { view, reported, notes } = made({ trees: 'A,Q', vop: '2' })
    expect(view.shown.value).toEqual(['A'])
    expect(view.opacity.value).toBe(1)
    expect(reported).toEqual([
      ['trees', 'A'],
      ['vop', ''],
    ])
    expect(notes.trees).toMatch(/no vessel tree Q/)
    expect(notes.vop).toMatch(/not a share/)
  })

  test('the_users_choices_reported_their_notes_gone', () => {
    const { view, reported, notes } = made({ trees: 'Q', vop: undefined })
    view.shown.value = ['B', 'P']
    view.opacity.value = 0.25
    expect(view.shown.value).toEqual(['P', 'B'])
    expect(reported.slice(-2)).toEqual([
      ['trees', 'P,B'],
      ['vop', '0.25'],
    ])
    expect(notes).toEqual({ trees: '', vop: '', wtrees: '' })
    view.shown.value = []
    expect(reported.at(-1)).toEqual(['trees', 'none'])
  })

  test('the_hosts_later_values_shown', async () => {
    const { host, view, reported } = made({ trees: undefined, vop: undefined })
    host.value = { trees: 'P', vop: '0.5' }
    await nextTick()
    expect(view.shown.value).toEqual(['P'])
    expect(view.opacity.value).toBe(0.5)
    expect(reported).toEqual([])
  })

  test('the_whole_trees_of_the_host_and_of_the_user', () => {
    const { view, reported } = made({ trees: undefined, vop: undefined, wtrees: '1' })
    expect(view.whole.value).toBe(true)
    view.whole.value = false
    expect(reported).toEqual([['wtrees', '']])
  })

  test('a_result_without_trees_says_nothing', () => {
    const { reported, notes } = made({ trees: 'A', vop: 'x' }, [])
    expect(reported).toEqual([])
    expect(Object.values(notes).filter(Boolean)).toEqual([])
  })
})
