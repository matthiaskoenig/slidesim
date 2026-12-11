// The mesh pass: one draw of the fine triangles (3 vertices each, pulled from storage buffers),
// coloured by a value normalised to the range (0 low, 1 high) through the colormap texture.
// Nodal values (P1) are interpolated linearly within each triangle, and the colour is looked up
// per fragment, which is exact P1; element values are flat per triangle. In a log colour scale
// the place of the interpolated value is taken per fragment too (log-place.wgsl). A triangle with
// a missing value (below INVALID_BELOW) is not drawn.

struct Uniforms {
  // clip = (position - offset) * scale, position relative to the scene's centre (view.ts)
  scale: vec2f,
  offset: vec2f,
  opacity: f32,
  // 1: one value per triangle; 0: one per vertex
  per_triangle: u32,
  // a log colour scale: hi / lo of the range; 0: linear
  log_ratio: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var colormap: texture_2d<f32>;
@group(0) @binding(5) var colormap_sampler: sampler;

const INVALID_BELOW: f32 = -1e29;
const ENTRIES: f32 = 256.0;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) value: f32,
  @location(1) @interpolate(flat) flat_value: f32,
  @location(2) @interpolate(flat) valid: u32,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Varyings {
  let triangle = i / 3u;
  let vertex = triangles[i];
  var out: Varyings;
  out.position = vec4f((positions[vertex] - u.offset) * u.scale, 0.0, 1.0);
  if (u.per_triangle == 1u) {
    let value = values[triangle];
    out.value = value;
    out.flat_value = value;
    out.valid = select(1u, 0u, value < INVALID_BELOW);
  } else {
    out.value = values[vertex];
    out.flat_value = out.value;
    // the triangle is drawn only when all three of its values are there
    let a = values[triangles[3u * triangle]];
    let b = values[triangles[3u * triangle + 1u]];
    let c = values[triangles[3u * triangle + 2u]];
    out.valid = select(1u, 0u, min(a, min(b, c)) < INVALID_BELOW);
  }
  return out;
}

@fragment
fn fs(in: Varyings) -> @location(0) vec4f {
  if (in.valid == 0u) {
    discard;
  }
  let linear = select(in.value, in.flat_value, u.per_triangle == 1u);
  let t = clamp(log_place(linear, u.log_ratio), 0.0, 1.0);
  // entry k sits at the centre of texel k: t = 0 on the first, t = 1 on the last, linear between
  let x = (t * (ENTRIES - 1.0) + 0.5) / ENTRIES;
  let colour = textureSampleLevel(colormap, colormap_sampler, vec2f(x, 0.5), 0.0);
  return vec4f(colour.rgb * u.opacity, u.opacity);
}
