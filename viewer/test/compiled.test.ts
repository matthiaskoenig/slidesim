import { describe, expect, test } from 'vitest'
import {
  bindGroupLayout,
  computePipeline,
  madeRenderPipeline,
  pipelineLayout,
  renderPipeline,
  renderPipelineAsync,
  shaderModule,
} from '../src/gpu/compiled'

/** A device which counts what it makes; each object a new one, as WebGPU's are. */
function fakeDevice(): { device: GPUDevice; made: () => number } {
  let made = 0
  class Made {
    constructor(readonly descriptor: unknown) {
      made++
    }
  }
  const make = (descriptor: unknown) => new Made(descriptor)
  const device = {
    createShaderModule: make,
    createBindGroupLayout: make,
    createPipelineLayout: make,
    createRenderPipeline: make,
    createRenderPipelineAsync: (descriptor: unknown) => Promise.resolve(make(descriptor)),
    createComputePipeline: make,
  } as unknown as GPUDevice
  return { device, made: () => made }
}

const entries: GPUBindGroupLayoutEntry[] = [
  { binding: 0, visibility: 1, buffer: { type: 'uniform' } },
]

/** A render pipeline of the shader `code`, built as a renderer builds its own. */
function pipelineOf(device: GPUDevice, code: string, format: GPUTextureFormat): GPURenderPipeline {
  const module = shaderModule(device, { label: 'mesh', code })
  const layout = bindGroupLayout(device, { label: 'mesh', entries })
  return renderPipeline(device, {
    label: 'mesh',
    layout: pipelineLayout(device, { bindGroupLayouts: [layout] }),
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    multisample: { count: 4 },
  })
}

describe('the pipelines of the renderers', () => {
  test('a_renderer_made_again_takes_the_pipelines_made_before', () => {
    const { device, made } = fakeDevice()
    const first = pipelineOf(device, 'code', 'bgra8unorm')
    expect(made()).toBe(4)
    expect(pipelineOf(device, 'code', 'bgra8unorm')).toBe(first)
    expect(made()).toBe(4)
  })

  test('another_descriptor_another_pipeline', () => {
    const { device, made } = fakeDevice()
    const first = pipelineOf(device, 'code', 'bgra8unorm')
    // another format: the same module and layouts, a new pipeline
    expect(pipelineOf(device, 'code', 'rgba8unorm')).not.toBe(first)
    expect(made()).toBe(5)
    // other code: a new module, so a new pipeline too
    expect(pipelineOf(device, 'other', 'bgra8unorm')).not.toBe(first)
    expect(made()).toBe(7)
  })

  test('each_device_its_own', () => {
    const a = fakeDevice()
    const b = fakeDevice()
    expect(pipelineOf(a.device, 'code', 'bgra8unorm')).not.toBe(
      pipelineOf(b.device, 'code', 'bgra8unorm'),
    )
    expect(a.made()).toBe(4)
    expect(b.made()).toBe(4)
  })

  test('descriptors_which_json_writes_alike_are_other_keys', () => {
    const { device, made } = fakeDevice()
    // NaN and the infinities, all null in JSON
    const constant = (value: number) =>
      computePipeline(device, {
        layout: 'auto',
        compute: { module: shaderModule(device, { code: 'code' }), constants: { k: value } },
      })
    const nan = constant(NaN)
    expect(constant(Infinity)).not.toBe(nan)
    expect(constant(-Infinity)).not.toBe(nan)
    expect(constant(NaN)).toBe(nan)
    expect(made()).toBe(4)
  })

  test('an_object_not_made_here_in_a_descriptor_is_an_error', () => {
    const { device } = fakeDevice()
    const own = device.createShaderModule({ code: 'code' })
    expect(() =>
      computePipeline(device, { layout: 'auto', compute: { module: own, entryPoint: 'main' } }),
    ).toThrow(/not made by compiled\.ts/)
  })

  test('a_pipeline_made_ahead_is_the_one_asked_for_after', async () => {
    const { device, made } = fakeDevice()
    const module = shaderModule(device, { label: 'mesh', code: 'code' })
    const layout = pipelineLayout(device, {
      bindGroupLayouts: [bindGroupLayout(device, { label: 'mesh', entries })],
    })
    const descriptor: GPURenderPipelineDescriptor = {
      label: 'mesh',
      layout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'bgra8unorm' }] },
    }
    const ahead = renderPipelineAsync(device, descriptor)
    // asked for twice while it compiles: one compile
    expect(renderPipelineAsync(device, descriptor)).toBe(ahead)
    expect(madeRenderPipeline(device, descriptor)).toBeUndefined()
    const pipeline = await ahead
    expect(madeRenderPipeline(device, descriptor)).toBe(pipeline)
    expect(renderPipeline(device, descriptor)).toBe(pipeline)
    expect(made()).toBe(4)
  })
})
