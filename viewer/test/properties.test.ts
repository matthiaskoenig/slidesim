// The fixed properties of a run as variables of the viewer: time-independent, per vertex or per
// cell of the mesh, their units and their description.
import { describe, expect, test } from 'vitest'
import type { Property, ResultSource } from '../src/source/types'
import { displayUnits } from '../src/ui/format'
import { frameKey, FrameLoader, isSteady } from '../src/ui/frames'
import { layerOf, sample } from '../src/ui/panel'
import { placementOf, propertyLabel, propertyOptions } from '../src/ui/properties'
import { parseVars } from '../src/ui/vars'

const PROPERTIES: Property[] = [
  {
    name: 'mesh.volume',
    units: 'um^3',
    description: 'the volume of each cell',
    location: 'cell',
    values: Float64Array.of(1, 2, 3),
  },
  {
    name: 'zonation',
    units: '1',
    description: 'portal 0 to central 1',
    location: 'point',
    values: Float64Array.of(0, 0.5, 1, 0.25),
  },
]

describe('the properties as variables', () => {
  test('properties_are_variables_with_units_and_a_hint', () => {
    expect(propertyOptions(PROPERTIES)).toEqual([
      {
        key: 'property:mesh.volume',
        kind: 'property',
        id: 'mesh.volume',
        label: 'element volume',
        units: 'um^3',
        hint: 'the volume of each cell (mesh.volume)',
      },
      // a number without units: none shown
      {
        key: 'property:zonation',
        kind: 'property',
        id: 'zonation',
        label: 'zonation',
        units: '',
        hint: 'portal 0 to central 1 (zonation)',
      },
    ])
    expect(propertyOptions(undefined)).toEqual([])
  })

  test('properties_are_named_in_words', () => {
    expect(propertyLabel('mesh.volume', 'um^2')).toBe('element area')
    expect(propertyLabel('mesh.volume', 'um^3')).toBe('element volume')
    expect(propertyLabel('mesh.porosity', '1')).toBe('vessel porosity')
    expect(propertyLabel('perfusion.permeability_along', 'um^2')).toBe('permeability along')
    expect(propertyLabel('perfusion.permeability_across', 'um^2')).toBe('permeability across')
    expect(propertyLabel('S.diffusion', 'um^2/s')).toBe('S diffusion')
    expect(propertyLabel('zonation', '1')).toBe('zonation')
  })

  test('a_property_is_steady_and_lies_where_its_location_says', () => {
    const volume = layerOf('property:mesh.volume')
    const zonation = layerOf('property:zonation')
    if (!volume || !zonation) throw new Error('no layer')
    expect(isSteady(volume)).toBe(true)
    expect(frameKey(volume, 3)).toBe('property:mesh.volume')
    expect(placementOf(volume, PROPERTIES)).toBe('cell')
    expect(placementOf(zonation, PROPERTIES)).toBe('vertex')
    expect(placementOf({ kind: 'cells', id: 'protein' }, PROPERTIES)).toBe('element')
    expect(placementOf({ kind: 'field', id: 'S' }, PROPERTIES)).toBe('vertex')
    expect(placementOf({ kind: 'flow', id: 'pressure' }, PROPERTIES)).toBe('vertex')
  })

  test('a_property_is_sampled_in_its_cell_or_between_its_vertices', () => {
    const hit = { cell: 1, corners: [0, 1, 2], weights: [0.5, 0.25, 0.25] }
    const cellIndex = Int32Array.of(-1, -1, -1)
    const at = (key: string) => {
      const layer = layerOf(key)
      if (!layer) throw new Error('no layer')
      const values = PROPERTIES.find((p) => `property:${p.name}` === key)?.values
      return sample(layer, values ?? new Float64Array(), hit, cellIndex, PROPERTIES)
    }
    expect(at('property:mesh.volume')).toBe(2)
    expect(at('property:zonation')).toBe(0.5 * 0 + 0.25 * 0.5 + 0.25 * 1)
  })

  test('the_loader_gives_the_values_of_a_property_without_a_read', async () => {
    const source = { properties: PROPERTIES } as unknown as ResultSource
    const loader = new FrameLoader(source)
    const values = await loader.load({ kind: 'property', id: 'zonation' }, 0)
    expect(values).toBe(PROPERTIES[1]?.values)
    await expect(loader.load({ kind: 'property', id: 'porosity' }, 0)).rejects.toThrow(
      /the result has no property porosity/,
    )
  })

  test('the_address_names_a_property_after_the_others_of_its_name', () => {
    const layers = [
      { key: 'field:S', kind: 'field' as const, id: 'S', units: 'mM' },
      ...propertyOptions(PROPERTIES),
      { key: 'property:S', kind: 'property' as const, id: 'S', units: '' },
    ]
    expect(parseVars('zonation,mesh.volume,S', layers)).toEqual([
      'property:zonation',
      'property:mesh.volume',
      'field:S',
    ])
    expect(parseVars('property:S', layers)).toEqual(['property:S'])
  })

  test('units_are_shown_with_powers_and_products', () => {
    expect(displayUnits('um^3')).toBe('µm³')
    expect(displayUnits('um^2/s')).toBe('µm²/s')
    expect(displayUnits('mM*um^3')).toBe('mM·µm³')
    expect(displayUnits('mM*um^2/s')).toBe('mM·µm²/s')
    expect(displayUnits('um/s')).toBe('µm/s')
    expect(displayUnits('umol')).toBe('umol')
    expect(displayUnits('1/s')).toBe('1/s')
  })
})
