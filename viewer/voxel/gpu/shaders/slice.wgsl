// A slice of the voxel grid: an axis-aligned plane over the grid's extent, each fragment sampling
// the atlas (atlas.wgsl, prepended) at its position. Value mode writes the value and the level
// drawn (r, g); colour mode maps the value through the range (linear or log) to the colormap, NaN to
// the background colour.

struct Slice {
  viewProj: mat4x4f,
  lo: vec3f,
  axis: u32,
  hi: vec3f,
  position: f32,
  range: vec2f,
  logMode: u32,
  valueMode: u32,
  nanColour: vec4f,
}

@group(0) @binding(0) var<uniform> slice: Slice;
@group(0) @binding(1) var colormap: texture_2d<f32>;

struct Out {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
  // the plane's corners: two triangles over the grid's extent in its two in-plane axes
  let uv = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0),
  )[i];
  var p = mix(slice.lo, slice.hi, vec3f(0.0));
  if (slice.axis == 0u) {
    p = vec3f(slice.position, mix(slice.lo.y, slice.hi.y, uv.x), mix(slice.lo.z, slice.hi.z, uv.y));
  } else if (slice.axis == 1u) {
    p = vec3f(mix(slice.lo.x, slice.hi.x, uv.x), slice.position, mix(slice.lo.z, slice.hi.z, uv.y));
  } else {
    p = vec3f(mix(slice.lo.x, slice.hi.x, uv.x), mix(slice.lo.y, slice.hi.y, uv.y), slice.position);
  }
  var out: Out;
  out.clip = slice.viewProj * vec4f(p, 1.0);
  out.world = p;
  return out;
}

fn normalized(v: f32) -> f32 {
  let lo = slice.range.x;
  let hi = slice.range.y;
  if (slice.logMode == 1u) {
    if (v <= 0.0 || lo <= 0.0 || hi <= lo) {
      return 0.0;
    }
    return clamp((log2(v) - log2(lo)) / (log2(hi) - log2(lo)), 0.0, 1.0);
  }
  if (hi <= lo) {
    return 0.0;
  }
  return clamp((v - lo) / (hi - lo), 0.0, 1.0);
}

@fragment
fn fs(in: Out) -> @location(0) vec4f {
  // the position along the plane's normal is exactly the plane's (no interpolation error there)
  var p = in.world;
  if (slice.axis == 0u) { p.x = slice.position; }
  else if (slice.axis == 1u) { p.y = slice.position; }
  else { p.z = slice.position; }
  let s = sampleVoxel(p);
  if (slice.valueMode == 1u) {
    return vec4f(s.x, s.y, 0.0, 1.0);
  }
  if (isNan(s.x)) {
    return slice.nanColour;
  }
  let t = normalized(s.x);
  let index = i32(floor(t * 255.0 + 0.5));
  return vec4f(textureLoad(colormap, vec2i(index, 0), 0).rgb, 1.0);
}

// The iso-lines of an image on the slice (pressure lines): drawn in a pass of their own over the
// slice, from the image's page table bound in place of the slice's. A pixel is covered where the
// value lies within half the line's width (in pixels, by the value's screen-space change) of a
// level, antialiased over one pixel; NaN and pixels away from every level are left clear.
struct Lines {
  colour: vec4f,
  count: u32,
  widthPx: f32,
  pad0: u32,
  pad1: u32,
  levels: array<vec4f, 8>,
}

@group(0) @binding(2) var<uniform> lines: Lines;

@fragment
fn fsLines(in: Out) -> @location(0) vec4f {
  var p = in.world;
  if (slice.axis == 0u) { p.x = slice.position; }
  else if (slice.axis == 1u) { p.y = slice.position; }
  else { p.z = slice.position; }
  let v = sampleVoxel(p).x;
  // the value's change per pixel, in uniform control flow before any branch
  let w = fwidth(v);
  var d = 3.4e38;
  for (var k = 0u; k < min(lines.count, 32u); k++) {
    d = min(d, abs(v - lines.levels[k / 4u][k % 4u]));
  }
  // a value that does not change across the pixel: on a line only where it is the level itself
  let px = select(d / w, select(1e9, 0.0, d == 0.0), !(w > 0.0));
  let coverage = clamp(0.5 * lines.widthPx + 0.5 - px, 0.0, 1.0);
  if (!(coverage > 0.0) || isNan(v)) {
    discard;
  }
  return vec4f(lines.colour.rgb, lines.colour.a * coverage);
}
