// The volume of the voxel grid, ray marched through the atlas (atlas.wgsl, prepended): per pixel a
// ray from the near to the far plane (the inverse view-projection), clipped to the grid and the clip
// box, sampled at the step of the finest level drawn. Composite: front to back, each sample of
// normalized value t over a path of l um `1 - exp(-extinction t l)` opaque (per um, not per voxel:
// a finer grid of the same box looks the same); maximum intensity: the largest value. NaN
// (no data) adds nothing. The last step of a ray, cut short by where it ends, is sampled in its
// middle and adds its opacity for its length: a ray's opacity grows smoothly with its length, with
// no bands where its count of steps changes. With a depth (`depthMode`: the multisampled depth of
// the vessels' tubes, drawn before it into the multisampled target this is drawn into) a sample's
// ray ends at what the sample shows of them (the whole ray where none): no sample of what they
// hide. Drawn twice, over the samples of the nearest solid of its pixel (`fs`) and over the others
// (`fs_others`: an outline's, a tube's beside one nearer or beside none; their ray ends at the
// farthest of them), so that an outline has no halo: each sample has the volume before its own.
// While the view moves (`depthMode` 2) it is drawn once into the canvas, over the tubes resolved
// into it, each pixel's ray ending at the nearest of its samples' solids.

struct Volume {
  invViewProj: mat4x4f,
  lo: vec3f,
  step: f32,
  hi: vec3f,
  voxelUm: f32,
  clipLo: vec3f,
  extinction: f32,
  clipHi: vec3f,
  logMode: u32,
  range: vec2f,
  viewport: vec2f,
  mode: u32,
  valueMode: u32,
  // 1: the rays end at `depth`, of the target's size, a ray over each sample's solid; 2: the
  // target of one sample, each pixel's ray ending at the nearest of its samples' solids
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

// What a ray has gathered: composited front to back (premultiplied colour and alpha), or the
// largest value and its level (maximum intensity).
struct Gathered {
  colour: vec3f,
  alpha: f32,
  best: f32,
  level: f32,
  found: bool,
}

// Gathers into `g` the ray from `near` along `dir` from `a` to `b`, in steps of the volume's step
// from `a` (the last cut short at `b`).
fn gather(near: vec3f, dir: vec3f, a: f32, b: f32, g: ptr<function, Gathered>) {
  let step = volume.step;
  let n = min(u32(max(ceil((b - a) / step - 1e-4), 0.0)), 4096u);
  for (var i = 0u; i < n; i++) {
    if ((*g).alpha > 0.995) {
      return;
    }
    let first = a + f32(i) * step;
    let last = min(first + step, b);
    let s = sampleVoxel(near + dir * (0.5 * (first + last)));
    if (isNan(s.x)) {
      continue;
    }
    if (volume.mode == 1u) {
      if (!(*g).found || s.x > (*g).best) {
        (*g).best = s.x;
        (*g).level = s.y;
        (*g).found = true;
      }
      continue;
    }
    let t = normalized(s.x);
    let alpha = 1.0 - exp(-volume.extinction * t * (last - first));
    (*g).colour += (1.0 - (*g).alpha) * alpha * colourOf(t);
    (*g).alpha += (1.0 - (*g).alpha) * alpha;
  }
}

// The colour (premultiplied) a ray's gathering shows.
fn shown(g: Gathered) -> vec4f {
  if (volume.mode == 1u) {
    if (!g.found) {
      return vec4f(0.0);
    }
    return vec4f(colourOf(normalized(g.best)), 1.0);
  }
  return vec4f(g.colour, g.alpha);
}

struct Drawn {
  @location(0) colour: vec4f,
  @builtin(sample_mask) mask: u32,
}

// The ray of pixel `frag` over its samples of the nearest solid (`others` false) or over the rest.
fn ray(frag: vec4f, others: bool) -> Drawn {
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
  let tmax = min(min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z)), len);
  if (tmax <= tmin) {
    discard;
  }
  var mask = 0xffffffffu;
  var end = tmax;
  if (volume.depthMode == 2u) {
    // one ray for the pixel, to the nearest of its samples' solids
    let samples = min(textureNumSamples(depth), 32u);
    for (var k = 0u; k < samples; k++) {
      end = min(end, endOf(frag, ndc, near, dir, k, tmin, tmax));
    }
  } else if (volume.depthMode == 1u) {
    // where each sample's ray ends: the solid it shows, else the ray's end
    let samples = min(textureNumSamples(depth), 32u);
    var nearest = tmax;
    for (var k = 0u; k < samples; k++) {
      nearest = min(nearest, endOf(frag, ndc, near, dir, k, tmin, tmax));
    }
    // the samples of the nearest (to a part in 1e5 of the ray), and the others' farthest
    let tolerance = 1e-5 * (tmax - tmin) + 1e-6;
    var nearestMask = 0u;
    var farthest = nearest;
    for (var k = 0u; k < samples; k++) {
      let e = endOf(frag, ndc, near, dir, k, tmin, tmax);
      if (e <= nearest + tolerance) {
        nearestMask |= 1u << k;
      } else {
        farthest = max(farthest, e);
      }
    }
    let all = select((1u << samples) - 1u, 0xffffffffu, samples >= 32u);
    if (others) {
      mask = all & ~nearestMask;
      end = farthest;
    } else {
      mask = nearestMask;
      end = nearest;
    }
    if (mask == 0u) {
      discard;
    }
  }
  var g = Gathered(vec3f(0.0), 0.0, -3.4e38, -1.0, false);
  gather(near, dir, tmin, end, &g);
  if (volume.mode == 1u) {
    if (!g.found) {
      discard;
    }
    if (volume.valueMode == 1u) {
      return Drawn(vec4f(g.best, g.level, 0.0, 1.0), mask);
    }
  }
  return Drawn(shown(g), mask);
}

// Where the ray of sample `k` of pixel `frag` ends: at the solid it shows, else at `tmax`.
fn endOf(frag: vec4f, ndc: vec2f, near: vec3f, dir: vec3f, k: u32, tmin: f32, tmax: f32) -> f32 {
  let d = textureLoad(depth, vec2i(frag.xy), k);
  if (d >= 1.0) {
    return tmax;
  }
  return clamp(dot(unproject(vec3f(ndc, d)) - near, dir), tmin, tmax);
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> Drawn {
  return ray(frag, false);
}

@fragment
fn fs_others(@builtin(position) frag: vec4f) -> Drawn {
  return ray(frag, true);
}
