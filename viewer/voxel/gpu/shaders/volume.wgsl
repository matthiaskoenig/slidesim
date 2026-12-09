// The volume of the voxel grid, ray marched through the atlas (atlas.wgsl, prepended): per pixel a
// ray from the near to the far plane (the inverse view-projection), clipped to the grid and the clip
// box, sampled at the step of the finest level drawn. Composite: front to back, each sample's
// opacity `opacity * t` per level-0 voxel of path; maximum intensity: the largest value. NaN
// (no data) adds nothing. The last step of a ray, cut short by where it ends, is sampled in its
// middle and adds its opacity for its length: a ray's opacity grows smoothly with its length, with
// no bands where its count of steps changes. With a depth (`depthMode`: the multisampled depth of
// the vessels' tubes, drawn before it) a ray ends where they cover half of its pixel's samples or
// more, at the nearest of them: no sample of what they hide.

struct Volume {
  invViewProj: mat4x4f,
  lo: vec3f,
  step: f32,
  hi: vec3f,
  voxelUm: f32,
  clipLo: vec3f,
  opacity: f32,
  clipHi: vec3f,
  logMode: u32,
  range: vec2f,
  viewport: vec2f,
  mode: u32,
  valueMode: u32,
  // 1: the rays end at `depth`, of the target's size
  depthMode: u32,
  pad: u32,
}

@group(0) @binding(0) var<uniform> volume: Volume;
@group(0) @binding(1) var colormap: texture_2d<f32>;
@group(0) @binding(2) var depth: texture_depth_multisampled_2d;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0))[i];
  return vec4f(p, 0.0, 1.0);
}

fn normalized(v: f32) -> f32 {
  let lo = volume.range.x;
  let hi = volume.range.y;
  if (volume.logMode == 1u) {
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

fn colourOf(t: f32) -> vec3f {
  let index = i32(floor(t * 255.0 + 0.5));
  return textureLoad(colormap, vec2i(index, 0), 0).rgb;
}

fn unproject(ndc: vec3f) -> vec3f {
  let h = volume.invViewProj * vec4f(ndc, 1.0);
  return h.xyz / h.w;
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let ndc = vec2f(frag.x / volume.viewport.x * 2.0 - 1.0, 1.0 - frag.y / volume.viewport.y * 2.0);
  let near = unproject(vec3f(ndc, 0.0));
  let far = unproject(vec3f(ndc, 1.0));
  let span = far - near;
  let len = length(span);
  let dir = span / len;
  // the ray's interval in the grid's box and the clip box (slabs)
  let lo = max(volume.lo, volume.clipLo);
  let hi = min(volume.hi, volume.clipHi);
  let inv = 1.0 / dir;
  let t0 = (lo - near) * inv;
  let t1 = (hi - near) * inv;
  let tmin = max(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)), 0.0);
  var tmax = min(min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z)), len);
  // the solids drawn before: the ray ends at them
  if (volume.depthMode == 1u) {
    let samples = textureNumSamples(depth);
    var covered = 0u;
    var nearest = 1.0;
    for (var k = 0u; k < samples; k++) {
      let d = textureLoad(depth, vec2i(frag.xy), k);
      if (d < 1.0) {
        covered++;
        nearest = min(nearest, d);
      }
    }
    if (2u * covered >= samples) {
      tmax = min(tmax, dot(unproject(vec3f(ndc, nearest)) - near, dir));
    }
  }
  if (tmax <= tmin) {
    discard;
  }
  let step = volume.step;
  let n = min(u32(ceil((tmax - tmin) / step - 1e-4)), 4096u);
  let perVoxel = step / volume.voxelUm;
  var colour = vec3f(0.0);
  var alpha = 0.0;
  var best = -3.4e38;
  var bestLevel = -1.0;
  var found = false;
  for (var i = 0u; i < n; i++) {
    // the step's part of the ray, the last cut short where the ray ends
    let first = tmin + f32(i) * step;
    let last = min(first + step, tmax);
    let p = near + dir * (0.5 * (first + last));
    let s = sampleVoxel(p);
    if (isNan(s.x)) {
      continue;
    }
    if (volume.mode == 1u) {
      if (!found || s.x > best) {
        best = s.x;
        bestLevel = s.y;
        found = true;
      }
      continue;
    }
    let t = normalized(s.x);
    let a = 1.0 - pow(max(1.0 - volume.opacity * t, 0.0), perVoxel * (last - first) / step);
    colour += (1.0 - alpha) * a * colourOf(t);
    alpha += (1.0 - alpha) * a;
    if (alpha > 0.995) {
      break;
    }
  }
  if (volume.mode == 1u) {
    if (!found) {
      discard;
    }
    if (volume.valueMode == 1u) {
      return vec4f(best, bestLevel, 0.0, 1.0);
    }
    return vec4f(colourOf(normalized(best)), 1.0);
  }
  return vec4f(colour, alpha);
}
