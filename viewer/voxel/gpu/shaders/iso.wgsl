// Draws the iso-surfaces (marching-cubes.wgsl's vertices) with depth: each vertex from the buffer
// by its index, each fragment coloured by its level through the colormap over the range, shaded by
// the angle of its face to the eye (both sides alike), and left out past the clip box.

struct Draw {
  viewProj: mat4x4f,
  eye: vec3f,
  logMode: u32,
  range: vec2f,
  count: u32,
  pad: u32,
  values: vec4f,
  clipLo: vec4f,
  clipHi: vec4f,
}

@group(0) @binding(0) var<uniform> iso: Draw;
@group(0) @binding(1) var<storage, read> surface: array<vec4f>;
@group(0) @binding(2) var colormap: texture_2d<f32>;

struct Out {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) @interpolate(flat) level: u32,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
  let v = surface[i];
  var out: Out;
  out.clip = iso.viewProj * vec4f(v.xyz, 1.0);
  out.world = v.xyz;
  out.level = u32(v.w);
  return out;
}

fn normalized(v: f32) -> f32 {
  let lo = iso.range.x;
  let hi = iso.range.y;
  if (iso.logMode == 1u) {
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
  let n = normalize(cross(dpdx(in.world), dpdy(in.world)));
  let toEye = normalize(iso.eye - in.world);
  let shade = 0.3 + 0.7 * abs(dot(n, toEye));
  if (any(in.world < iso.clipLo.xyz) || any(in.world > iso.clipHi.xyz)) {
    discard;
  }
  let t = normalized(iso.values[min(in.level, 3u)]);
  let index = i32(floor(t * 255.0 + 0.5));
  let colour = textureLoad(colormap, vec2i(index, 0), 0).rgb;
  return vec4f(colour * shade, 1.0);
}
