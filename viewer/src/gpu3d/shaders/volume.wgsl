// The volume mode of the 3D view (volume-draw.ts): the field resampled into a 3D texture
// (volume-pass.ts) drawn as a see-through cloud, ray marched per pixel, front to back. A triangle
// over the whole canvas; each pixel's ray, from the near plane, enters the box of the texture and
// leaves it (or the clip plane: only the side the clip keeps is marched), sampled every `step`
// (half a voxel's smallest edge; longer while the view moves, and for a ray of more than
// `max_steps` of them) at a phase of its step of the pixel's own (interleaved gradient noise),
// so that neighbouring pixels do not sample the same layers of the grid, which would show as
// bands.
//
// A sample is the trilinear interpolation of the 8 voxel centres around it, read with
// `textureLoad` (r32float is not filterable in core WebGPU), the missing ones (below
// `MISSING_BELOW`: outside the mesh, or of a missing value) left out and the weights of the others
// renormalised; their sum, the occupancy, scales the sample's density, so that the cloud fades
// out over the voxel at the mesh's border (half way between the last voxel of a value and the
// first without) rather than ending in voxel steps; a sample without a voxel of a value is empty.
// Its place in the colour range, `t` (as the surface normalises a value, in a log scale too: a
// range of no width puts its value in the middle), gives its colour (the colormap at `t` clamped
// to 0..1) and its density, `extinction opacity t^2` per um (none at or below the range's low
// end), `extinction` being `k / D`, D the mean chord of the mesh's whole box (4 V / S): so the low
// values are clear, the high ones dense, and a cloud reads through its depth whatever its shape,
// grid, panels or step. Over a step of `dt` a
// sample's opacity is `1 - exp(-density dt)`. The samples are composited front to back
// (premultiplied), until the cloud is opaque (0.99). The cloud is not lit: its colours are the
// legend's.
//
// A ray ends at the nearest opaque thing inside the cloud (the vessels): `solids`, the depth of
// each pixel's (the far plane: none), read at the pixel of the ray's canvas point, whatever the
// size of the target drawn (the coarse one is half the canvas's). With `beyond` the ray starts
// there instead: the cloud behind see-through solids, drawn before them.
//
// `fs_pick` marches the ray of a picked pixel the same way (renderer3d.ts): the texel of the pick
// gets the depth where the cloud's opacity reaches one half (what the pixel's colour mostly comes
// from) and the id 4 (`PICKED.volume`); a ray whose cloud stays thinner writes nothing.

struct Uniforms {
  // clip to world and world to clip, the world relative to the mesh's centre
  inv_view_proj: mat4x4f,
  view_proj: mat4x4f,
  // the box of the texture: its lowest corner, and the length of a step along a ray
  lo: vec3f,
  step: f32,
  // the box's size, and the density per um of the highest value at full opacity
  size: vec3f,
  extinction: f32,
  // the voxels on each axis, and the scale of the opacity (the slider)
  grid: vec3f,
  opacity: f32,
  // the canvas in px, and the colour range: its low end and its width
  viewport: vec2f,
  range_lo: f32,
  range_width: f32,
  // the clip: x[axis] - position on the side `side` is removed (1: above, -1: below, 0: no clip)
  clip_axis: u32,
  clip_position: f32,
  clip_side: f32,
  // the most steps of a ray: a longer one takes longer steps
  max_steps: u32,
  // a log colour scale: hi / lo of the range; 0: linear (log-place.wgsl)
  log_ratio: f32,
}

struct Pick {
  // the picked pixel's centre in NDC
  centre: vec2f,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var volume: texture_3d<f32>;
@group(0) @binding(2) var colormap: texture_2d<f32>;
@group(0) @binding(3) var colormap_sampler: sampler;
@group(0) @binding(4) var solids: texture_depth_2d;
// 0: the part of each ray before the solids; 1: the part beyond them (none without them)
@group(0) @binding(5) var<uniform> beyond: u32;
@group(1) @binding(0) var<uniform> pick: Pick;

const MISSING_BELOW: f32 = -1e37;
const ENTRIES: f32 = 256.0;
// the cloud is opaque past this: the march ends
const OPAQUE: f32 = 0.99;
// a pick lands where the cloud's opacity reaches this
const PICKED_AT: f32 = 0.5;
const PICKED_VOLUME: f32 = 4.0;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  // (-1, -1), (3, -1), (-1, 3): the canvas within it
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

struct Ray {
  origin: vec3f,
  dir: vec3f,
  // the part of the ray marched, from `t0` to `t1` along `dir` from `origin`; none: t1 <= t0
  t0: f32,
  t1: f32,
}

// The ray of the canvas point `ndc`, from the near plane: its part within the box and on the side
// the clip keeps.
fn ray_of(ndc: vec2f) -> Ray {
  let a = u.inv_view_proj * vec4f(ndc, 0.0, 1.0);
  let b = u.inv_view_proj * vec4f(ndc, 1.0, 1.0);
  let origin = a.xyz / a.w;
  let dir = normalize(b.xyz / b.w - origin);
  var t0 = 0.0;
  var t1 = length(b.xyz / b.w - origin);
  for (var k = 0u; k < 3u; k++) {
    let lo = u.lo[k];
    let hi = u.lo[k] + u.size[k];
    if (abs(dir[k]) < 1e-12) {
      if (origin[k] < lo || origin[k] > hi) {
        t1 = -1.0;
      }
    } else {
      let ta = (lo - origin[k]) / dir[k];
      let tb = (hi - origin[k]) / dir[k];
      t0 = max(t0, min(ta, tb));
      t1 = min(t1, max(ta, tb));
    }
  }
  // the nearest opaque thing inside the cloud ends it
  let size = vec2f(textureDimensions(solids));
  let texel = clamp(floor((ndc * vec2f(0.5, -0.5) + 0.5) * size), vec2f(0.0), size - 1.0);
  let solid = textureLoad(solids, vec2i(texel), 0);
  if (solid < 1.0) {
    let q = u.inv_view_proj * vec4f(ndc, solid, 1.0);
    let at = dot(q.xyz / q.w - origin, dir);
    if (beyond == 1u) {
      t0 = max(t0, at);
    } else {
      t1 = min(t1, at);
    }
  } else if (beyond == 1u) {
    t1 = -1.0;
  }
  if (u.clip_side != 0.0) {
    // kept where (x[axis] - position) side <= 0
    let k = u.clip_axis;
    let rate = dir[k] * u.clip_side;
    let at = (origin[k] - u.clip_position) * u.clip_side;
    if (abs(rate) < 1e-12) {
      if (at > 0.0) {
        t1 = -1.0;
      }
    } else {
      let cross = -at / rate;
      if (rate > 0.0) {
        t1 = min(t1, cross);
      } else {
        t0 = max(t0, cross);
      }
    }
  }
  return Ray(origin, dir, t0, t1);
}

// The 8 voxel centres around a sample, `cell` the lowest of them, as two faces of 4 (x fastest,
// then y): `lo` at z = cell.z, `hi` at cell.z + 1. As a ray moves on by steps of half a voxel,
// most of its samples lie within the cell of the one before, whose centres it keeps.
struct Corners {
  cell: vec3i,
  lo: vec4f,
  hi: vec4f,
}

fn texel(at: vec3i) -> f32 {
  return textureLoad(volume, clamp(at, vec3i(0), vec3i(u.grid) - 1), 0).r;
}

fn corners_of(cell: vec3i) -> Corners {
  let x = vec3i(1, 0, 0);
  let y = vec3i(0, 1, 0);
  let z = vec3i(0, 0, 1);
  return Corners(
    cell,
    vec4f(texel(cell), texel(cell + x), texel(cell + y), texel(cell + x + y)),
    vec4f(texel(cell + z), texel(cell + x + z), texel(cell + y + z), texel(cell + x + y + z)),
  );
}

// The field at the place `f` (0 to 1 on each axis) within the cell of `c`: x the value, y the
// occupancy (the sum of the weights of the centres of a value; 0: empty).
fn interpolate(c: Corners, f: vec3f) -> vec2f {
  let face = vec4f((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  let missing = vec4f(MISSING_BELOW);
  let w_lo = face * (1.0 - f.z) * select(vec4f(0.0), vec4f(1.0), c.lo >= missing);
  let w_hi = face * f.z * select(vec4f(0.0), vec4f(1.0), c.hi >= missing);
  let weight = dot(w_lo, vec4f(1.0)) + dot(w_hi, vec4f(1.0));
  if (weight <= 0.0) {
    return vec2f(0.0, 0.0);
  }
  // a missing centre has no weight, and its marker (-3e38) is left out of the sum
  let sum = dot(w_lo, select(vec4f(0.0), c.lo, c.lo >= missing)) +
    dot(w_hi, select(vec4f(0.0), c.hi, c.hi >= missing));
  return vec2f(sum / weight, weight);
}

// The place of `v` in the colour range, as surface.wgsl `normalised` (in a log scale its place
// there, log-place.wgsl).
fn place(v: f32) -> f32 {
  if (u.range_width == 0.0) {
    return select(select(0.5, 0.0, v < u.range_lo), 1.0, v > u.range_lo);
  }
  return log_place((v - u.range_lo) / u.range_width, u.log_ratio);
}

struct Marched {
  // premultiplied
  colour: vec4f,
  // where along the ray the opacity reached PICKED_AT; -1: never
  picked: f32,
}

// The march of `ray`, its samples at `phase` (0 to 1) of each step: a pixel's own phase, so that
// the samples of neighbouring pixels do not fall into the same layers of the grid (bands), or the
// middle (a pick).
fn march(ray: Ray, phase: f32) -> Marched {
  var out = Marched(vec4f(0.0), -1.0);
  let span = ray.t1 - ray.t0;
  if (span <= 0.0) {
    return out;
  }
  let steps = clamp(u32(ceil(span / u.step)), 1u, u.max_steps);
  let dt = span / f32(steps);
  // the density of the highest value at full opacity over a step
  let depth = u.extinction * u.opacity * dt;
  // no cell yet: the first sample reads its centres
  var corners = Corners(vec3i(-1000000), vec4f(0.0), vec4f(0.0));
  // the samples in texels (texel k's centre at k + 0.5 of the box's grid): the first, and a step
  let texels = u.grid / u.size;
  let g0 = (ray.origin + (ray.t0 + phase * dt) * ray.dir - u.lo) * texels - 0.5;
  let dg = dt * ray.dir * texels;
  for (var k = 0u; k < steps; k++) {
    let g = g0 + f32(k) * dg;
    let base = floor(g);
    let cell = vec3i(base);
    if (any(cell != corners.cell)) {
      corners = corners_of(cell);
    }
    let s = interpolate(corners, g - base);
    if (s.y == 0.0) {
      continue;
    }
    let x = place(s.x);
    if (x <= 0.0) {
      continue;
    }
    let c = min(x, 1.0);
    // the occupancy (s.y) of the sample scales its density
    let alpha = 1.0 - exp(-depth * c * c * s.y);
    // entry k sits at the centre of texel k: t = 0 on the first, t = 1 on the last
    let uv = vec2f((c * (ENTRIES - 1.0) + 0.5) / ENTRIES, 0.5);
    let colour = textureSampleLevel(colormap, colormap_sampler, uv, 0.0).rgb;
    out.colour += (1.0 - out.colour.a) * alpha * vec4f(colour, 1.0);
    if (out.picked < 0.0 && out.colour.a >= PICKED_AT) {
      out.picked = ray.t0 + (f32(k) + phase) * dt;
    }
    if (out.colour.a >= OPAQUE) {
      break;
    }
  }
  return out;
}

@fragment
fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let ndc = vec2f(
    position.x / u.viewport.x * 2.0 - 1.0,
    1.0 - position.y / u.viewport.y * 2.0,
  );
  // interleaved gradient noise: a phase per pixel, spread evenly over its neighbours
  let phase = fract(52.9829189 * fract(dot(floor(position.xy), vec2f(0.06711056, 0.00583715))));
  return march(ray_of(ndc), phase).colour;
}

struct PickOut {
  @builtin(frag_depth) depth: f32,
  @location(0) texel: vec2f,
}

@fragment
fn fs_pick() -> PickOut {
  let ray = ray_of(pick.centre);
  let marched = march(ray, 0.5);
  if (marched.picked < 0.0) {
    discard;
  }
  let p = u.view_proj * vec4f(ray.origin + marched.picked * ray.dir, 1.0);
  let z = clamp(p.z / p.w, 0.0, 1.0);
  return PickOut(z, vec2f(z, PICKED_VOLUME));
}
