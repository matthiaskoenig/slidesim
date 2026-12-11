// The cut face of the clip: the slice of the mesh by the clip plane, as the shared slicer made it
// (slice/gpu-slice.ts), drawn in 3D. Its points are 2D, in the picture of the slice relative to
// the plane's centre (plane.ts: the plane's two axes in increasing order, the second negated on
// the slices across x and y); here they are lifted back onto the plane, relative to the mesh's
// centre as the surface. Coloured as the 2D slice is (gpu/shaders/mesh.wgsl): the normalised
// values of the panel's colours, per point (P1, interpolated) or per triangle (cell values, flat),
// unlit, so the colours are those of the legend. A triangle with a missing value is the page
// (transparent), as the slice leaves it out, but it hides what lies behind it.
//
// `vs_pick` and `fs_pick` draw the frame's cut face for a pick (renderer3d.ts), as surface.wgsl
// draws the surface: the depth and the id 2, or the id 0 (the page) where the value is missing.

struct Uniforms {
  view_proj: mat4x4f,
  // the plane: its axis, its position relative to the mesh's centre, the sign of the picture's
  // second axis (plane.ts `pictureSign`)
  axis: u32,
  position: f32,
  sign: f32,
  opacity: f32,
  // 1: one value per triangle; 0: one per point
  per_triangle: u32,
  // a log colour scale: hi / lo of the range; 0: linear (log-place.wgsl)
  log_ratio: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var colormap: texture_2d<f32>;
@group(0) @binding(5) var colormap_sampler: sampler;
@group(1) @binding(0) var<uniform> pick: Pick;

struct Pick {
  // the picked pixel's centre in NDC, and the canvas in px
  centre: vec2f,
  scale: vec2f,
}

const INVALID_BELOW: f32 = -1e29;
const ENTRIES: f32 = 256.0;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) value: f32,
  @location(1) @interpolate(flat) flat_value: f32,
  @location(2) @interpolate(flat) valid: u32,
}

// the point of the plane of the picture's point `p`
fn lift(p: vec2f) -> vec3f {
  var x = vec3f(0.0);
  x[u.axis] = u.position;
  // the plane's axes in increasing order (slice.ts `planeAxes`)
  let first = select(0u, 1u, u.axis == 0u);
  let second = select(2u, 1u, u.axis == 2u);
  x[first] = p.x;
  x[second] = u.sign * p.y;
  return x;
}

fn vary(i: u32) -> Varyings {
  let triangle = i / 3u;
  let vertex = triangles[i];
  var out: Varyings;
  out.position = u.view_proj * vec4f(lift(positions[vertex]), 1.0);
  if (u.per_triangle == 1u) {
    let value = values[triangle];
    out.value = value;
    out.flat_value = value;
    out.valid = select(1u, 0u, value < INVALID_BELOW);
  } else {
    out.value = values[vertex];
    out.flat_value = out.value;
    // the triangle is coloured only when all three of its values are there
    let a = values[triangles[3u * triangle]];
    let b = values[triangles[3u * triangle + 1u]];
    let c = values[triangles[3u * triangle + 2u]];
    out.valid = select(1u, 0u, min(a, min(b, c)) < INVALID_BELOW);
  }
  return out;
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Varyings {
  return vary(i);
}

// the clip position of the picks' target for `position` of the canvas (`Pick`)
fn picked(position: vec4f) -> vec4f {
  let xy = (position.xy - pick.centre * position.w) * pick.scale;
  return vec4f(xy, position.zw);
}

@vertex
fn vs_pick(@builtin(vertex_index) i: u32) -> Varyings {
  var out = vary(i);
  out.position = picked(out.position);
  return out;
}

@fragment
fn fs(in: Varyings) -> @location(0) vec4f {
  if (in.valid == 0u) {
    return vec4f(0.0);
  }
  let linear = select(in.value, in.flat_value, u.per_triangle == 1u);
  let t = clamp(log_place(linear, u.log_ratio), 0.0, 1.0);
  // entry k sits at the centre of texel k: t = 0 on the first, t = 1 on the last, linear between
  let x = (t * (ENTRIES - 1.0) + 0.5) / ENTRIES;
  let colour = textureSampleLevel(colormap, colormap_sampler, vec2f(x, 0.5), 0.0);
  return vec4f(colour.rgb * u.opacity, u.opacity);
}

@fragment
fn fs_pick(in: Varyings) -> @location(0) vec2f {
  return vec2f(in.position.z, select(0.0, 2.0, in.valid == 1u));
}
