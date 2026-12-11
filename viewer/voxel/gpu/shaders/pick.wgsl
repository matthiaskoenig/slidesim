// The iso-surfaces (marching-cubes.wgsl's vertices, as iso.wgsl draws them) drawn for a pick
// (pick-pass.ts): the picked pixel of the canvas fills the one texel of the pick's target, as the
// 3D viewer's picks do (src/gpu3d/shaders/iso-draw.wgsl `vs_pick`), which gets the depth of the
// nearest surface there and the id 3 (`PICKED.iso`). Left out past the clip box, as iso.wgsl
// leaves them.

struct Pick {
  viewProj: mat4x4f,
  // the picked pixel's centre in NDC, and the canvas in device px
  centre: vec2f,
  scale: vec2f,
  clipLo: vec4f,
  clipHi: vec4f,
}

@group(0) @binding(0) var<uniform> pick: Pick;
@group(0) @binding(1) var<storage, read> surface: array<vec4f>;

const PICKED_ISO: f32 = 3.0;

struct Out {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
  let v = surface[i];
  let c = pick.viewProj * vec4f(v.xyz, 1.0);
  var out: Out;
  out.clip = vec4f((c.xy - pick.centre * c.w) * pick.scale, c.zw);
  out.world = v.xyz;
  return out;
}

@fragment
fn fs(in: Out) -> @location(0) vec2f {
  if (any(in.world < pick.clipLo.xyz) || any(in.world > pick.clipHi.xyz)) {
    discard;
  }
  return vec2f(in.clip.z, PICKED_ISO);
}
