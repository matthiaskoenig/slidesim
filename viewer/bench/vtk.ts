// Candidate C: vtk.js draws the slice. vtk.js has no unstructured grid (no tetrahedra: its data
// sets are image data and poly data), its `vtkCutter` cuts poly data into lines, and its GPU
// `vtkCutterMapper` draws the contour of surfaces; none of them fills the section of a volume.
// Its best route is the slice of the CPU slicer (A's worker) as a `vtkPolyData` (the
// triangles, the field per point or the cell value per triangle, the cut of the facet tags as
// lines), coloured through a `vtkColorTransferFunction` of the viewer's viridis table, the
// scalars interpolated before the mapping (exact P1, as the mesh pass), under a parallel camera,
// in its WebGL2 view or its WebGPU view.
import '@kitware/vtk.js/Rendering/Profiles/Geometry'
// the views register themselves by API name (newAPISpecificView)
import '@kitware/vtk.js/Rendering/OpenGL/RenderWindow'
import '@kitware/vtk.js/Rendering/WebGPU/RenderWindow'
import vtkDataArray from '@kitware/vtk.js/Common/Core/DataArray'
import vtkPolyData from '@kitware/vtk.js/Common/DataModel/PolyData'
import vtkActor from '@kitware/vtk.js/Rendering/Core/Actor'
import vtkColorTransferFunction from '@kitware/vtk.js/Rendering/Core/ColorTransferFunction'
import vtkMapper from '@kitware/vtk.js/Rendering/Core/Mapper'
import vtkRenderWindow from '@kitware/vtk.js/Rendering/Core/RenderWindow'
import vtkRenderer from '@kitware/vtk.js/Rendering/Core/Renderer'
import { colormaps } from '../src/gpu/colormap'
import { tagColour } from '../src/gpu/style'

export type VtkApi = 'WebGL' | 'WebGPU'

interface ApiView {
  setContainer(el: HTMLElement | null): void
  setSize(x: number, y: number): boolean
  getContext(): WebGL2RenderingContext | GPUCanvasContext | null
  getDevice?: () => { getHandle(): GPUDevice | null } | null
  getInitialized(): boolean
  onInitialized?: (fn: () => void) => { unsubscribe(): void }
  initialize(): void
  delete(): void
}

export class VtkSlice {
  private readonly window = vtkRenderWindow.newInstance()
  private readonly renderer = vtkRenderer.newInstance({ background: [0.965, 0.969, 0.973] })
  private readonly view: ApiView
  private readonly surface = vtkPolyData.newInstance()
  private readonly mapper = vtkMapper.newInstance()
  private readonly lines = new Map<string, vtkPolyData>()
  private readonly lut = vtkColorTransferFunction.newInstance()
  private fitted = false

  constructor(
    container: HTMLElement,
    private readonly api: VtkApi,
    size: { width: number; height: number },
    /** The names of the mesh's tags (style.ts `tagNamesOf`), which their colours depend on. */
    private readonly names: readonly string[],
  ) {
    this.window.addRenderer(this.renderer)
    this.view = this.window.newAPISpecificView(api) as ApiView
    this.view.setContainer(container)
    this.view.setSize(size.width, size.height)
    this.window.addView(this.view)
    const table = colormaps.viridis
    for (let k = 0; k < 256; k++) {
      this.lut.addRGBPoint(
        k / 255,
        (table[4 * k] ?? 0) / 255,
        (table[4 * k + 1] ?? 0) / 255,
        (table[4 * k + 2] ?? 0) / 255,
      )
    }
    this.mapper.setInputData(this.surface)
    this.mapper.setLookupTable(this.lut)
    this.mapper.setUseLookupTableScalarRange(false)
    this.mapper.setInterpolateScalarsBeforeMapping(true)
    const actor = vtkActor.newInstance()
    actor.setMapper(this.mapper)
    actor.getProperty().setLighting(false)
    this.renderer.addActor(actor)
    const camera = this.renderer.getActiveCamera()
    camera.setParallelProjection(true)
  }

  /** Resolves once the view can draw (the WebGPU view gets its device asynchronously). */
  async ready(): Promise<void> {
    if (this.view.getInitialized()) return
    const { onInitialized } = this.view
    if (!onInitialized) {
      this.view.initialize()
      return
    }
    await new Promise<void>((resolve) => {
      const subscription = onInitialized(() => {
        subscription.unsubscribe()
        resolve()
      })
      this.view.initialize()
    })
  }

  /** The slice: points (`[p, 2]` um), triangles, and the segments of each facet tag's cut. */
  setSlice(
    points: Float64Array,
    triangles: Uint32Array,
    outlines: { name: string; segments: Float64Array }[],
  ): void {
    this.surface.getPoints().setData(lift(points), 3)
    this.surface.getPolys().setData(cellArray(triangles, 3))
    this.surface.modified()
    for (const { name, segments } of outlines) {
      let line = this.lines.get(name)
      if (!line) {
        line = vtkPolyData.newInstance()
        const mapper = vtkMapper.newInstance()
        mapper.setInputData(line)
        mapper.setScalarVisibility(false)
        const actor = vtkActor.newInstance()
        actor.setMapper(mapper)
        const [r, g, b] = tagColour(name, this.names)
        actor.getProperty().setColor(r / 255, g / 255, b / 255)
        actor.getProperty().setLineWidth(2)
        actor.getProperty().setLighting(false)
        this.renderer.addActor(actor)
        this.lines.set(name, line)
      }
      line.getPoints().setData(lift(segments), 3)
      line.getLines().setData(cellArray(identity(segments.length / 2), 2))
      line.modified()
    }
    if (!this.fitted) {
      this.renderer.resetCamera()
      this.fitted = true
    }
  }

  /** Colours by values per point (`nodal`) or per triangle, normalised to `range`. */
  setValues(values: Float64Array, perTriangle: boolean, range: readonly [number, number]): void {
    const scalars = vtkDataArray.newInstance({
      name: 'value',
      numberOfComponents: 1,
      values: Float32Array.from(values),
    })
    const data = perTriangle ? this.surface.getCellData() : this.surface.getPointData()
    const other = perTriangle ? this.surface.getPointData() : this.surface.getCellData()
    other.removeAllArrays()
    data.setScalars(scalars)
    if (perTriangle) this.mapper.setScalarModeToUseCellData()
    else this.mapper.setScalarModeToUsePointData()
    // the transfer function spans [0, 1]: the range maps onto it
    this.lut.setMappingRange(0, 1)
    this.mapper.setScalarRange(range[0], range[1])
    this.mapper.setColorModeToMapScalars()
    this.surface.modified()
  }

  /** Pans by `(dx, dy)` CSS px. */
  pan(dx: number, dy: number): void {
    const camera = this.renderer.getActiveCamera()
    const scale = (2 * camera.getParallelScale()) / 600
    const [fx, fy, fz] = camera.getFocalPoint()
    const [px, py, pz] = camera.getPosition()
    camera.setFocalPoint(fx - dx * scale, fy + dy * scale, fz)
    camera.setPosition(px - dx * scale, py + dy * scale, pz)
  }

  /** Renders; resolves once the GPU has done it. */
  async render(): Promise<void> {
    this.window.render()
    const context = this.view.getContext()
    if (this.api === 'WebGL') {
      // a read of one pixel waits for the frame
      const gl = context as WebGL2RenderingContext
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4))
      return
    }
    const device = this.view.getDevice?.()?.getHandle()
    if (device) await device.queue.onSubmittedWorkDone()
  }

  destroy(): void {
    this.view.delete()
    this.window.delete()
  }
}

/** `[p, 2]` points as `[p, 3]` f32 in the plane z = 0. */
function lift(points: Float64Array): Float32Array {
  const out = new Float32Array((3 * points.length) / 2)
  for (let p = 0; p < points.length / 2; p++) {
    out[3 * p] = points[2 * p] ?? 0
    out[3 * p + 1] = points[2 * p + 1] ?? 0
  }
  return out
}

/** A vtk cell array of cells of `size` vertices: `[size, ...vertices]` each. */
function cellArray(indices: Uint32Array, size: number): Uint32Array {
  const count = indices.length / size
  const out = new Uint32Array(count * (size + 1))
  for (let c = 0; c < count; c++) {
    out[c * (size + 1)] = size
    out.set(indices.subarray(c * size, c * size + size), c * (size + 1) + 1)
  }
  return out
}

function identity(count: number): Uint32Array {
  return Uint32Array.from({ length: count }, (_, k) => k)
}
