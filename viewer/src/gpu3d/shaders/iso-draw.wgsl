// The iso-surfaces of the 3D view (iso-draw.ts): the triangles of an extraction (iso-pass.ts, one
// vertex buffer of all levels, drawn by its indirect arguments), opaque, each coloured by its
// level in the colormap, flat, and lit by the light at the camera as the boundary surface is
// (surface.wgsl: Lambert plus ambient), on either side: a surface of constant value is seen from
// both, and its normal (the field's gradient in its tetrahedron) points to the larger values,
// whichever side the camera is on. So the colour of an iso-surface is its level's in the legend
// times the light, and nothing else.
//
// Clipped by the plane of the clip as the boundary surface is: the samples on its removed side
// are discarded, and those of a triangle lying in the plane (within the slicer's tolerance).
//
// `vs_pick` and `fs_pick` draw them for a pick (renderer3d.ts), as surface.wgsl does: the picked
// pixel of the canvas fills a texel of the picks' target, which gets the depth and the id 3.
//
// The functions `iso_level` and `iso_normal` of a vertex are iso-vertex.wgsl's, which iso-draw.ts
// prepends.

struct Uniforms {
  view_proj: mat4x4f,
  // the unit vector towards the camera, the direction the light comes from
  to_eye: vec3f,
  // the ambient light, and the diffuse light of a face facing the camera
  light: vec2f,
  // the clip: x[axis] - position on the side `side` (1: above is removed, -1: below, 0: no clip),
  // a vertex within `tol` lies on the plane
  clip_axis: u32,
  clip_position: f32,
  clip_side: f32,
  clip_tol: f32,
  // each level's place in the colour range, 0 to 1, by its index
  levels: vec4f,
}

struct Pick {
  // the picked pixel's centre in NDC, and the canvas in px
  centre: vec2f,
  scale: vec2f,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var colormap: texture_2d<f32>;
@group(0) @binding(2) var colormap_sampler: sampler;
@group(1) @binding(0) var<uniform> pick: Pick;

const ENTRIES: f32 = 256.0;

struct Vertex {
  @location(0) position: vec3f,
  @location(1) packed: u32,
}

struct Varyings {
  @builtin(position) position: vec4f,
  // the level's place in the colour range, and the light, of the triangle
  @location(0) @interpolate(flat) t: f32,
  @location(1) @interpolate(flat) light: f32,
  // the distance into the removed side, per sample
  @location(2) @interpolate(perspective, sample) removed: f32,
}

fn vary(v: Vertex) -> Varyings {
  var out: Varyings;
  out.position = u.view_proj * vec4f(v.position, 1.0);
  out.t = u.levels[min(iso_level(v.packed), 3u)];
  let normal = iso_normal(v.packed);
  out.light = u.light.x + u.light.y * abs(dot(normal, u.to_eye));
  var d = v.position[u.clip_axis] - u.clip_position;
  if (abs(d) <= u.clip_tol) {
    d = 0.0;
  }
  out.removed = d * u.clip_side;
  return out;
}

@vertex
fn vs(v: Vertex) -> Varyings {
  return vary(v);
}

@vertex
fn vs_pick(v: Vertex) -> Varyings {
  var out = vary(v);
  let xy = (out.position.xy - pick.centre * out.position.w) * pick.scale;
  out.position = vec4f(xy, out.position.zw);
  return out;
}

@fragment
fn fs(in: Varyings) -> @location(0) vec4f {
  if (u.clip_side != 0.0 && in.removed >= 0.0) {
    discard;
  }
  // entry k sits at the centre of texel k: t = 0 on the first, t = 1 on the last, linear between
  let x = (clamp(in.t, 0.0, 1.0) * (ENTRIES - 1.0) + 0.5) / ENTRIES;
  let colour = textureSampleLevel(colormap, colormap_sampler, vec2f(x, 0.5), 0.0).rgb;
  return vec4f(colour * in.light, 1.0);
}

@fragment
fn fs_pick(in: Varyings) -> @location(0) vec2f {
  if (u.clip_side != 0.0 && in.removed >= 0.0) {
    discard;
  }
  return vec2f(in.position.z, 3.0);
}
