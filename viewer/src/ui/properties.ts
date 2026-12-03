// The fixed properties of a run (`properties/<name>`: the cell volumes, the zonation, the
// coefficients over a map, the permeabilities) as variables of the viewer: the same at every
// time, per vertex (`point`, drawn and sampled as a field) or per cell of the mesh (`cell`, a
// value per triangle or tetrahedron, as it is), with their units, a name in words (`element
// volume`, `S diffusion`) and their description with their id as the variable's hint.
import type { Property } from '../source/types'
import { readable } from './format'
import type { Layer } from './frames'
import type { LayerOption } from './types'

/**
 * The name of the property `name` (of `units`) in words: `element area` and `element volume`
 * (`mesh.volume` in 2D and 3D), `vessel porosity` (`mesh.porosity`), `permeability along` and
 * `across`, `S diffusion` (a field's coefficient over a map), a map by its id (`zonation`).
 */
export function propertyLabel(name: string, units: string): string {
  if (name === 'mesh.volume') return units === 'um^2' ? 'element area' : 'element volume'
  if (name === 'mesh.porosity') return 'vessel porosity'
  const [first = '', ...rest] = name.split('.')
  if (first === 'perfusion' && rest.length > 0) return readable(rest.join(' '))
  return readable([first, ...rest].join(' '))
}

/** What a property is: its description, and its id where its name in words differs from it. */
function hintOf(p: Property, label: string): string {
  if (label === p.name) return p.description
  return p.description ? `${p.description} (${p.name})` : p.name
}

/** The variables of `properties`, in their order; a number without units (`1`) shows none. */
export function propertyOptions(properties: readonly Property[] | undefined): LayerOption[] {
  return (properties ?? []).map((p) => ({
    key: `property:${p.name}`,
    kind: 'property' as const,
    id: p.name,
    label: propertyLabel(p.name, p.units),
    units: p.units === '1' ? '' : p.units,
    hint: hintOf(p, propertyLabel(p.name, p.units)),
  }))
}

/**
 * How the values of `layer` lie on the mesh: one per vertex (`vertex`: a field, the pressure, a
 * property of the points), one per cell of the mesh (`cell`: a property of the cells) or one per
 * element which holds cells (`element`: a cell value, `cells/`, by the cell index of the mesh).
 */
export type Placement = 'vertex' | 'cell' | 'element'

/** The placement of the values of `layer`, among the run's `properties`. */
export function placementOf(layer: Layer, properties: readonly Property[] | undefined): Placement {
  if (layer.kind === 'cells') return 'element'
  if (layer.kind !== 'property') return 'vertex'
  return properties?.find((p) => p.name === layer.id)?.location === 'cell' ? 'cell' : 'vertex'
}
