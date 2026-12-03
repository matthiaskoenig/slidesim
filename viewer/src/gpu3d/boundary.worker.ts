// The worker of `surfaceInWorker`: the surface of the mesh it is sent, its arrays moved back.
import { surfaceOf, type Surface } from './boundary'

self.onmessage = (
  e: MessageEvent<{
    vertices: Float64Array
    cells: Uint32Array
    facets: { vertices: Uint32Array }[]
  }>,
) => {
  const surface: Surface = surfaceOf(e.data)
  const arrays = [
    surface.triangles,
    surface.cell,
    surface.tags,
    ...[surface.edges, surface.innerEdges, surface.features].flatMap((e) => [
      e.segments,
      e.faces,
      e.sizes,
    ]),
  ]
  self.postMessage(surface, { transfer: arrays.map((a) => a.buffer) })
}
