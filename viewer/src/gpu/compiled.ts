// The shader modules, bind group layouts, pipeline layouts and pipelines of the renderers: one of
// each descriptor on a device, made by the first renderer which asks for it and taken by the
// others. WebGPU builds a pipeline when it is made (on SwiftShader, the CPU's Vulkan of the
// tests, it compiles its shaders then and at its first draw: about a second for those of a 3D
// panel), so that a renderer made again, as the panels of a view switched for those of another
// are, would build them all again. They are immutable, so one serves every renderer; they live as
// long as their device (device.ts keeps it while a renderer holds it).
//
// A descriptor names the objects it is made of (a pipeline its modules and layout, a pipeline
// layout its bind group layouts): those must come from here too, so that equal descriptors are
// equal keys. Another object in a descriptor is an error, as it would make a new key, and a new
// pipeline, every time.

/** The objects made on each device, by the key of their descriptor. */
const made = new WeakMap<GPUDevice, Map<string, object>>()
/** The number of each object made here, which stands for it in the keys of descriptors. */
const numbers = new WeakMap<object, number>()
let count = 0

/**
 * The key of `descriptor` of an object of `kind`: its JSON, each string in it marked `s`, each
 * object made here by its number marked `o`, and each number JSON has no form of (NaN and the
 * infinities, which it writes as null) marked `n`: so that no two descriptors share a key.
 */
function keyOf(kind: string, descriptor: object): string {
  const json = JSON.stringify(descriptor, (_name, value: unknown) => {
    if (typeof value === 'string') return `s${value}`
    if (typeof value === 'number') return Number.isFinite(value) ? value : `n${String(value)}`
    if (typeof value !== 'object' || value === null || Array.isArray(value)) return value
    if (Object.getPrototypeOf(value) === Object.prototype) return value
    const number = numbers.get(value)
    if (number === undefined) {
      throw new Error(`a descriptor of ${kind} names an object not made by compiled.ts`)
    }
    return `o${String(number)}`
  })
  return `${kind} ${json}`
}

/** The object of `kind` on `device` for `descriptor`: made by `make` the first time. */
function once<T extends object>(
  device: GPUDevice,
  kind: string,
  descriptor: object,
  make: () => T,
): T {
  let objects = made.get(device)
  if (!objects) {
    objects = new Map()
    made.set(device, objects)
  }
  const key = keyOf(kind, descriptor)
  let object = objects.get(key) as T | undefined
  if (!object) {
    object = make()
    objects.set(key, object)
    numbers.set(object, count++)
  }
  return object
}

/** The shader module of `descriptor` on `device`. */
export function shaderModule(
  device: GPUDevice,
  descriptor: GPUShaderModuleDescriptor,
): GPUShaderModule {
  return once(device, 'shader module', descriptor, () => device.createShaderModule(descriptor))
}

/** The bind group layout of `descriptor` on `device`. */
export function bindGroupLayout(
  device: GPUDevice,
  descriptor: GPUBindGroupLayoutDescriptor,
): GPUBindGroupLayout {
  return once(device, 'bind group layout', descriptor, () =>
    device.createBindGroupLayout(descriptor),
  )
}

/** The pipeline layout of `descriptor` (its bind group layouts from here) on `device`. */
export function pipelineLayout(
  device: GPUDevice,
  descriptor: GPUPipelineLayoutDescriptor,
): GPUPipelineLayout {
  return once(device, 'pipeline layout', descriptor, () => device.createPipelineLayout(descriptor))
}

/** The render pipeline of `descriptor` (its modules and layout from here) on `device`. */
export function renderPipeline(
  device: GPUDevice,
  descriptor: GPURenderPipelineDescriptor,
): GPURenderPipeline {
  return once(device, 'render pipeline', descriptor, () => device.createRenderPipeline(descriptor))
}

/** The compute pipeline of `descriptor` (its module and layout from here) on `device`. */
export function computePipeline(
  device: GPUDevice,
  descriptor: GPUComputePipelineDescriptor,
): GPUComputePipeline {
  return once(device, 'compute pipeline', descriptor, () =>
    device.createComputePipeline(descriptor),
  )
}
