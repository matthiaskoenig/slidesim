// Flow lines and arrows of a stored velocity (the properties velocity_x, velocity_y, velocity_z of
// one store; atlas.wgsl prepended, whose `pages` and `vtab` are velocity_x's, the three images
// sharing the grid and the levels). The velocity at a point is trilinear in each component at the
// level `flow.level`, or the next coarser one where its brick has not arrived; none outside the
// grid, in an absent brick or next to a voxel without tissue (NaN), where a line stops.
//
// `trace`: a thread per seed, the streamline through it traced both ways by RK4 on the direction
// of the velocity, `flow.steps / 2` steps of `flow.stepUm` each way, each step a segment (two
// vertices: x, y, z in um and the speed there, um/s) of `lines`; the segments past a stop are
// marked (speed -1). `arrows`: a thread per point of a grid on a plane, a glyph of the velocity's
// part in the plane (three segments: the shaft and the head), its length by the speed over the
// range (log), and the velocity itself in `samples`.

@group(1) @binding(3) var<storage, read> pagesY: array<u32>;
@group(1) @binding(4) var<storage, read> pagesZ: array<u32>;

struct Flow {
  level: u32,
  steps: u32,
  seeds: u32,
  logMode: u32,
  stepUm: f32,
  spacingUm: f32,
  range: vec2f,
  // the arrows' plane: its normal, its position, its first point's u and v, um
  axis: u32,
  position: f32,
  u0: f32,
  v0: f32,
  // the arrows along u and v
  nu: u32,
  nv: u32,
  pad: vec2u,
}

@group(0) @binding(0) var<uniform> flow: Flow;
@group(0) @binding(1) var<storage, read> seeds: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> lines: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> samples: array<vec4f>;

fn entryOf(which: u32, i: u32) -> u32 {
  switch which {
    case 0u: { return pages[i]; }
    case 1u: { return pagesY[i]; }
    default: { return pagesZ[i]; }
  }
}

// Voxel `iv` of level `L` of component `which`, from its brick wherever it lies; NaN where the
// brick has not arrived or is absent.
fn componentAt(which: u32, L: u32, iv: vec3i) -> f32 {
  let d = vtab.dims[L];
  let c = clamp(iv, vec3i(0), vec3i(d.xyz) - vec3i(1));
  let b = vec3u(c) / BRICK;
  let nb = (d.xyz + vec3u(BRICK - 1u)) / BRICK;
  let entry = entryOf(which, d.w + b.x + nb.x * (b.y + nb.y * b.z));
  if (entry == ABSENT || entry == NOT_RESIDENT) {
    return nanValue();
  }
  return texel(slotOrigin(entry), c - vec3i(b * BRICK));
}

// The velocity at `p` (um) and 1, or 0 and 0 where there is none.
fn velocityAt(p: vec3f) -> vec4f {
  for (var L = flow.level; L < vtab.levels; L++) {
    let d = vtab.dims[L];
    let h = vtab.voxelUm * f32(1u << L);
    let q = (p - vtab.minUm) / h - vec3f(0.5);
    if (any(q < vec3f(-0.5)) || any(q >= vec3f(d.xyz) - vec3f(0.5))) {
      return vec4f(0.0);
    }
    let iv = clamp(vec3i(floor(q + vec3f(0.5))), vec3i(0), vec3i(d.xyz) - vec3i(1));
    let b = vec3u(iv) / BRICK;
    let nb = (d.xyz + vec3u(BRICK - 1u)) / BRICK;
    let index = d.w + b.x + nb.x * (b.y + nb.y * b.z);
    let entry = pages[index];
    if (entry == ABSENT) {
      return vec4f(0.0);
    }
    if (entry == NOT_RESIDENT || pagesY[index] == NOT_RESIDENT || pagesZ[index] == NOT_RESIDENT) {
      continue;
    }
    let fl = floor(q);
    let f = q - fl;
    let l0 = vec3i(fl);
    var v = vec3f(0.0);
    for (var which = 0u; which < 3u; which++) {
      var c: array<f32, 8>;
      for (var k = 0u; k < 8u; k++) {
        let o = vec3i(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
        c[k] = componentAt(which, L, l0 + o);
        if (isNan(c[k])) {
          return vec4f(0.0);
        }
      }
      let x00 = mix(c[0], c[1], f.x);
      let x10 = mix(c[2], c[3], f.x);
      let x01 = mix(c[4], c[5], f.x);
      let x11 = mix(c[6], c[7], f.x);
      v[which] = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
    }
    return vec4f(v, 1.0);
  }
  return vec4f(0.0);
}

// The unit direction of the flow at `p` (times `sign`) and 1, or 0 and 0 where it has none.
fn directionAt(p: vec3f, sign: f32) -> vec4f {
  let v = velocityAt(p);
  let speed = length(v.xyz);
  if (v.w == 0.0 || !(speed > 0.0)) {
    return vec4f(0.0);
  }
  return vec4f(sign * v.xyz / speed, 1.0);
}

const STOPPED = vec4f(0.0, 0.0, 0.0, -1.0);

@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) gid: vec3u) {
  let s = gid.x;
  if (s >= flow.seeds) {
    return;
  }
  let half = flow.steps / 2u;
  let h = flow.stepUm;
  for (var way = 0u; way < 2u; way++) {
    let sign = select(1.0, -1.0, way == 1u);
    var p = seeds[s].xyz;
    var alive = true;
    for (var k = 0u; k < half; k++) {
      let o = 2u * (s * 2u * half + way * half + k);
      if (alive) {
        let k1 = directionAt(p, sign);
        let k2 = directionAt(p + 0.5 * h * k1.xyz, sign);
        let k3 = directionAt(p + 0.5 * h * k2.xyz, sign);
        let k4 = directionAt(p + h * k3.xyz, sign);
        let next = p + h / 6.0 * (k1.xyz + 2.0 * k2.xyz + 2.0 * k3.xyz + k4.xyz);
        let there = velocityAt(next);
        if (k1.w * k2.w * k3.w * k4.w * there.w == 0.0) {
          alive = false;
        } else {
          lines[o] = vec4f(p, length(velocityAt(p).xyz));
          lines[o + 1u] = vec4f(next, length(there.xyz));
          p = next;
        }
      }
      if (!alive) {
        lines[o] = STOPPED;
        lines[o + 1u] = STOPPED;
      }
    }
  }
}

fn normalizedSpeed(v: f32) -> f32 {
  let lo = flow.range.x;
  let hi = flow.range.y;
  if (flow.logMode == 1u) {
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

@compute @workgroup_size(64)
fn arrows(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= flow.nu * flow.nv) {
    return;
  }
  var ua = 0u;
  var va = 1u;
  if (flow.axis == 0u) {
    ua = 1u;
    va = 2u;
  } else if (flow.axis == 1u) {
    ua = 0u;
    va = 2u;
  }
  var p = vec3f(0.0);
  p[flow.axis] = flow.position;
  p[ua] = flow.u0 + f32(i % flow.nu) * flow.spacingUm;
  p[va] = flow.v0 + f32(i / flow.nu) * flow.spacingUm;
  let v = velocityAt(p);
  samples[i] = v;
  let o = 6u * i;
  var inPlane = vec3f(0.0);
  inPlane[ua] = v[ua];
  inPlane[va] = v[va];
  let speed = length(inPlane);
  if (v.w == 0.0 || !(speed > 0.0)) {
    for (var k = 0u; k < 6u; k++) {
      lines[o + k] = STOPPED;
    }
    return;
  }
  let d = inPlane / speed;
  // the side of the head: the direction turned by a right angle in the plane
  var side = vec3f(0.0);
  side[ua] = -d[va];
  side[va] = d[ua];
  // the length by the speed in the plane, which the arrow shows (its colour the whole speed)
  let len = flow.spacingUm * 0.9 * (0.25 + 0.75 * normalizedSpeed(speed));
  let tail = p - 0.5 * len * d;
  let tip = p + 0.5 * len * d;
  let back = tip - 0.35 * len * d;
  let w = length(v.xyz);
  lines[o] = vec4f(tail, w);
  lines[o + 1u] = vec4f(tip, w);
  lines[o + 2u] = vec4f(tip, w);
  lines[o + 3u] = vec4f(back + 0.2 * len * side, w);
  lines[o + 4u] = vec4f(tip, w);
  lines[o + 5u] = vec4f(back - 0.2 * len * side, w);
}
