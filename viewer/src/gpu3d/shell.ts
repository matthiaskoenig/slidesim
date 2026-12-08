// The boundary surface of the iso mode as a see-through shell (surface-pass.ts
// `SurfaceFrame.shell`, shaders/surface.wgsl with `two_sided`), drawn over the opaque iso-surfaces
// already in the colour and depth targets. Each side of it is drawn twice by one pipeline (depth
// `less-equal`, written): its depth first (instance 1: the fragment shader writes no colour), the
// nearest of the side's faces and what is there, then its colour (instance 0) where its depth is
// still that depth: so only the nearest face of the side is blended, whatever the order of its
// triangles, also on a mesh with holes, and none behind an iso-surface. One pipeline, so that both
// draws' depths are the same to the bit by construction, not by two pipelines (a depth pass and a
// colour pass `equal`) computing them alike, which WebGPU does not promise. The inner side (the
// faces turned away from the camera, the far walls where the clip opens the box) first, then the
// outer side over it.
// The inner side is moved back by a pixel of its own depth slope (and a unit): at the silhouette
// it meets the outer side seen edge-on, so steep that its depth in a sample of a pixel the
// silhouette crosses (SwiftShader's, at least, not exact there) came out nearer than the outer
// face's, and the edge-on face, lit by the ambient light alone, darkened the outline. An opaque
// shell is so exactly the nearest face, as the cutaway's surface, to the pixels of its outline;
// the depth left behind is that of the nearest of all, which hides the lines behind it.
import { PREMULTIPLIED } from '../gpu/mesh-pass'
import { DEPTH_FORMAT, PICK_FORMAT } from './surface-pass'
import { pipelineLayout, renderPipeline } from '../gpu/compiled'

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
  const layout = pipelineLayout(device, { bindGroupLayouts: [surface] })
  /**
   * A side (`cullMode` culls the other): its depth and its colour at that depth, its depth moved
   * back by `bias`.
   */
  const side = (label: string, cullMode: GPUCullMode, bias: Partial<GPUDepthStencilState>) =>
    renderPipeline(device, {
      label: `shell ${label}`,
      layout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend: PREMULTIPLIED }] },
      primitive: { topology: 'triangle-list', cullMode, frontFace: 'ccw' },
      depthStencil: {
        format: DEPTH_FORMAT,
        depthWriteEnabled: true,
        depthCompare: 'less-equal',
        ...bias,
      },
      multisample: { count: sampleCount },
    })
  return {
    // behind the outer side by a pixel of its own slope, where they meet at the silhouette
    inner: side('inner', 'front', { depthBias: 1, depthBiasSlopeScale: 1 }),
    outer: side('outer', 'back', {}),
    pick: renderPipeline(device, {
      label: 'shell pick',
      layout: pipelineLayout(device, { bindGroupLayouts: [surface, picks] }),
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
