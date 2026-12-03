// The boundary surface of the iso mode as a see-through shell (surface-pass.ts
// `SurfaceFrame.shell`, shaders/surface.wgsl with `two_sided`), drawn over the opaque iso-surfaces
// already in the colour and depth targets. Each side of it is drawn twice by one pipeline (depth
// `less-equal`, written): its depth first (instance 1: the fragment shader writes no colour), the
// nearest of the side's faces and what is there, then its colour (instance 0) where its depth is
// still that depth: so only the nearest face of the side is blended, whatever the order of its
// triangles, also on a mesh with holes, and none behind an iso-surface. One pipeline, so that both
// draws' depths are the same to the bit: two pipelines (a depth pass and a colour pass `equal`)
// may compute them apart, as SwiftShader does on some CPUs (its depth test early in one, late in
// the other), and leave samples of the nearest face out. The inner side (the faces turned away
// from the camera, the far walls where the clip opens the box) first, then the outer side over it.
// An opaque shell is so exactly the nearest face, as the cutaway's surface; the depth left behind
// is that of the nearest of all, which hides the lines behind it.
import { PREMULTIPLIED } from '../gpu/mesh-pass'
import { DEPTH_FORMAT, PICK_FORMAT } from './surface-pass'

/** The pipelines of the shell: each side's (its depth, then its colour), its picks (both sides). */
export interface ShellPipelines {
  inner: GPURenderPipeline
  outer: GPURenderPipeline
  pick: GPURenderPipeline
}

/**
 * The shell's pipelines of the surface shader `module` with the bind group layouts `layouts`
 * (the surface's, then the picks'), drawing into `format` at `sampleCount`.
 */
export function shellPipelines(
  device: GPUDevice,
  module: GPUShaderModule,
  layouts: [GPUBindGroupLayout, GPUBindGroupLayout],
  { format, sampleCount }: { format: GPUTextureFormat; sampleCount: number },
): ShellPipelines {
  const [surface, picks] = layouts
  const layout = device.createPipelineLayout({ bindGroupLayouts: [surface] })
  /** A side (`cullMode` culls the other): its depth and its colour at that depth. */
  const side = (label: string, cullMode: GPUCullMode) =>
    device.createRenderPipeline({
      label: `shell ${label}`,
      layout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      primitive: { topology: 'triangle-list', cullMode, frontFace: 'ccw' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less-equal' },
      multisample: { count: sampleCount },
    })
  return {
    inner: side('inner', 'front'),
    outer: side('outer', 'back'),
    pick: device.createRenderPipeline({
      label: 'shell pick',
      layout: device.createPipelineLayout({ bindGroupLayouts: [surface, picks] }),
      vertex: { module, entryPoint: 'vs_pick' },
      fragment: { module, entryPoint: 'fs_pick', targets: [{ format: PICK_FORMAT }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    }),
  }
}

/** Draws the shell's `count` vertices into `pass`, its bind group set. */
export function encodeShell(
  pass: GPURenderPassEncoder,
  pipelines: ShellPipelines,
  count: number,
): void {
  for (const pipeline of [pipelines.inner, pipelines.outer]) {
    pass.setPipeline(pipeline)
    // the depth (instance 1, no colour), then the colour at it
    pass.draw(count, 1, 0, 1)
    pass.draw(count, 1, 0, 0)
  }
}
