// What the two sources of a result on a mesh (a result/2 store, zarr.ts; a live run, live.ts)
// share: their variables, their box and what they can show, from the root attributes and the mesh.
import { box3, type Box3 } from '../slice/plane'
import { propertyOptions } from '../ui/properties'
import type { LayerOption } from '../ui/types'
import {
  PRESSURE_UNITS,
  type Flow,
  type Mesh,
  type Property,
  type ResultMeta,
  type SourceCaps,
  type Vessels,
} from './types'

/**
 * The variables: the fields, the cell values, the steady pressure of a perfusion, the properties.
 */
export function meshLayers(
  meta: ResultMeta,
  flow: Flow | undefined,
  properties: readonly Property[] | undefined,
): LayerOption[] {
  return [
    ...meta.fields.map((f) => ({
      key: `field:${f.id}`,
      kind: 'field' as const,
      id: f.id,
      units: f.units,
    })),
    ...meta.cell_values.map((name) => ({
      key: `cells:${name}`,
      kind: 'cells' as const,
      id: name,
      units: '',
    })),
    ...(flow
      ? [{ key: 'flow:pressure', kind: 'flow' as const, id: 'pressure', units: PRESSURE_UNITS }]
      : []),
    ...propertyOptions(properties),
  ]
}

/** The box of the mesh, um; z from 0 to 0 for a mesh of triangles. */
export function meshBox(mesh: Mesh): Box3 {
  if (mesh.dimension === 3) return box3(mesh.vertices)
  const { vertices } = mesh
  const min: [number, number, number] = [Infinity, Infinity, 0]
  const max: [number, number, number] = [-Infinity, -Infinity, 0]
  for (let k = 0; k + 1 < vertices.length; k += 2) {
    const x = vertices[k] ?? 0
    const y = vertices[k + 1] ?? 0
    if (x < min[0]) min[0] = x
    if (x > max[0]) max[0] = x
    if (y < min[1]) min[1] = y
    if (y > max[1]) max[1] = y
  }
  return vertices.length < 2 ? { min: [0, 0, 0], max: [0, 0, 0] } : { min, max }
}

/** What a result on a mesh can show. */
export function meshCaps(
  meta: ResultMeta,
  flow: Flow | undefined,
  vessels: Vessels | undefined,
): SourceCaps {
  return {
    edges: true,
    tags: meta.tags.length > 0,
    flow: flow !== undefined,
    vessels: vessels !== undefined,
    slide: meta.slide !== undefined,
    levels: false,
  }
}
