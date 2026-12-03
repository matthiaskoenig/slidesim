// The boundary surface of the iso mode as a see-through shell (surface-pass.ts
// `SurfaceFrame.shell`, shaders/surface.wgsl with `two_sided`), drawn over the opaque iso-surfaces
// already in the colour and depth targets. Each side of it is drawn in two passes: its depth first
// (the nearest of the side's faces and what is there, no colour), then its colour where its depth
// is that depth (`equal`): so only the nearest face of the side is blended, whatever the order of
// its triangles, also on a mesh with holes, and none behind an iso-surface. The inner side (the
// faces turned away from the camera, the far walls where the clip opens the box) first, then the
// outer side over it. An opaque shell is so exactly the nearest face, as the cutaway's surface;
// the depth left behind is that of the nearest of all, which hides the lines behind it. The
// vertex position is `@invariant`, so that the passes' depths are the same.
import { PREMULTIPLIED } from '../gpu/mesh-pass'
import { DEPTH_FORMAT, PICK_FORMAT } from './surface-pass'

/** The pipelines of the shell: each side's depth and colour, and its picks (both sides). */
export interface ShellPipelines {
  innerDepth: GPURenderPipeline
  inner: GPURenderPipeline
  outerDepth: GPURenderPipeline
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
  /** A side (`cullMode` culls the other): its depth only, or its colour at that depth. */
  const side = (label: string, cullMode: GPUCullMode, depth: boolean) =>
    device.createRenderPipeline({
      label: `shell ${label}`,
      layout,
      vertex: { module, entryPoint: 'vs' },
      fragment: {
        module,
        entryPoint: 'fs',
        targets: [depth ? { format, writeMask: 0 } : { format, blend: PREMULTIPLIED }],
      },
      primitive: { topology: 'triangle-list', cullMode, frontFace: 'ccw' },
      depthStencil: depth
        ? { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' }
        : { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'equal' },
      multisample: { count: sampleCount },
    })
  return {
    innerDepth: side('inner depth', 'front', true),
    inner: side('inner', 'front', false),
    outerDepth: side('outer depth', 'back', true),
    outer: side('outer', 'back', false),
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
  for (const pipeline of [
    pipelines.innerDepth,
    pipelines.inner,
    pipelines.outerDepth,
    pipelines.outer,
  ]) {
    pass.setPipeline(pipeline)
    pass.draw(count)
  }
}
