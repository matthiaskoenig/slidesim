// The see-through vessels (gpu3d/tubes.ts): the nearest layer of the tubes, drawn opaque into a
// target of their own and its depth (multisampled as the frame), drawn over the frame per sample
// at `opacity` (premultiplied) and at its depth, depth-tested: so a tube blends over what the frame
// drew before it and behind it (the iso-surfaces, the cloud beyond it), not over what lies in
// front of it, and what is drawn after it (the tissue) is depth-tested against it. A sample
// without a tube is left as it is.

@group(0) @binding(0) var colour: texture_multisampled_2d<f32>;
@group(0) @binding(1) var depth: texture_depth_multisampled_2d;
@group(0) @binding(2) var<uniform> opacity: f32;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  // (-1, -1), (3, -1), (-1, 3): the canvas within it
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

struct Drawn {
  @builtin(frag_depth) depth: f32,
  @location(0) colour: vec4f,
}

@fragment
fn fs(@builtin(position) position: vec4f, @builtin(sample_index) sample: u32) -> Drawn {
  let at = vec2i(position.xy);
  let c = textureLoad(colour, at, i32(sample));
  if (c.a <= 0.0) {
    discard;
  }
  return Drawn(textureLoad(depth, at, i32(sample)), vec4f(c.rgb, 1.0) * opacity);
}
