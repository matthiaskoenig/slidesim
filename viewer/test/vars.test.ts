import { describe, expect, test } from 'vitest'
import type { LayerOption } from '../src/ui/types'
import { formatVars, parseVars, selectionOf } from '../src/ui/vars'

const option = (kind: 'field' | 'cells', id: string): LayerOption => ({
  key: `${kind}:${id}`,
  kind,
  id,
  units: '',
})

const LAYERS = [
  option('field', 'S'),
  option('field', 'P'),
  option('cells', 'protein'),
  // a cell value of the same name as a field
  option('cells', 'S'),
]

describe('the selected variables in the URL', () => {
  test('names_are_fields_first', () => {
    expect(parseVars('S,P', LAYERS)).toEqual(['field:S', 'field:P'])
    expect(parseVars('protein', LAYERS)).toEqual(['cells:protein'])
    // the cell value S by its key
    expect(parseVars('cells:S,S', LAYERS)).toEqual(['cells:S', 'field:S'])
  })

  test('unknown_empty_and_repeated_names_are_dropped', () => {
    expect(parseVars('X, P,,P, field:P ', LAYERS)).toEqual(['field:P'])
    expect(parseVars('', LAYERS)).toEqual([])
    expect(parseVars(null, LAYERS)).toEqual([])
    expect(parseVars('field:protein', LAYERS)).toEqual([])
  })

  test('format_names_and_keys_where_a_name_is_ambiguous', () => {
    expect(formatVars(['field:S', 'cells:protein'], LAYERS)).toBe('S,protein')
    expect(formatVars(['cells:S', 'field:P'], LAYERS)).toBe('cells:S,P')
  })

  test('round_trip', () => {
    for (const keys of [
      ['field:S'],
      ['field:P', 'field:S'],
      ['cells:S', 'cells:protein', 'field:S', 'field:P'],
    ]) {
      expect(parseVars(formatVars(keys, LAYERS), LAYERS)).toEqual(keys)
    }
    for (const text of ['S', 'P,S', 'protein,cells:S']) {
      expect(formatVars(parseVars(text, LAYERS), LAYERS)).toBe(text)
    }
  })

  test('the_selection_is_the_first_variable_without_a_known_one', () => {
    expect(selectionOf('P,protein', LAYERS)).toEqual(['field:P', 'cells:protein'])
    expect(selectionOf('X', LAYERS)).toEqual(['field:S'])
    expect(selectionOf(undefined, LAYERS)).toEqual(['field:S'])
    expect(selectionOf('S', [])).toEqual([])
  })
})
