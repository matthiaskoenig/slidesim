// The fixed properties of a run (`properties/<name>`: the cell volumes, the zonation, the
// coefficients over a map, the permeabilities) as variables of the viewer: the same at every
// time, per vertex (`point`, drawn and sampled as a field) or per cell of the mesh (`cell`, a
// value per triangle or tetrahedron, as it is), with their units and their description as the
// variable's hint.
import type { Property } from '../source/types'
import type { Layer } from './frames'
import type { LayerOption } from './types'

/** The variables of `properties`, in their order; a number without units (`1`) shows none. */
export function propertyOptions(properties: readonly Property[] | undefined): LayerOption[] {
  return (properties ?? []).map((p) => ({
    key: `property:${p.name}`,
    kind: 'property' as const,
    id: p.name,
    units: p.units === '1' ? '' : p.units,
    hint: p.description,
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
