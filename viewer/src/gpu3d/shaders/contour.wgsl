// The pressure lines on the GPU (contour-pass.ts): marching triangles as contours.ts
// `marchTriangles` does them, step by step, in f32 on the values less the lowest pressure.
//
// `cut_lines`: one invocation per slot of the slicer's cut (slice/slice.wgsl), its two triangles
// (0, 1, 2) and (0, 2, 3) on the points of the plane's picture, the value of each point
// interpolated on its edge as `gather_nodal` does; the segments, points of the picture, are what
// the line pass lifts onto the plane (lines3d.ts `lifted`). `surface_lines`: one per triangle of
// the boundary surface; a segment's two ends, then the three corners of its triangle (the face the
// line pass draws it on, lines3d.ts `edges`), five points each, and its two ends and its face
// (itself, twice) by index. Each segment is appended by an atomic add to the instance count of the
// line pass's indirect draw, into buffers sized for the most segments there can be
// (contour-pass.ts); `finish` keeps the count asked for and clamps the drawn one to the buffers.

struct Params {
  // slots, or triangles
  count: u32,
  // the segments the buffers hold
  capacity: u32,
  levels: u32,
  // above a level: more than it by more than this
  tol: f32,
}

// below this a value is missing (slice.wgsl `MISSING_BELOW`)
const MISSING_BELOW: f32 = -1e37;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> params: Params;
// [V] the values, less the lowest
@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<storage, read> levels: array<f32>;
// [vertex count, instance count, first vertex, first instance, segments asked for]
@group(0) @binding(3) var<storage, read_write> args: array<atomic<u32>, 5>;
// the slicer's: 4 points per slot, and the edge and weight (a, b, bitcast t, 0) of each
@group(0) @binding(4) var<storage, read> points: array<vec2f>;
@group(0) @binding(5) var<storage, read> samples: array<vec4u>;
// 2 per segment
@group(0) @binding(6) var<storage, read_write> cut_points: array<vec2f>;
// [V, 3] relative to the mesh's centre, and the triangles of the boundary
@group(0) @binding(7) var<storage, read> coords: array<f32>;
@group(0) @binding(8) var<storage, read> triangles: array<u32>;
// 5 points per segment (15 f32): its ends, and the corners of its face (whose indices the line
// pass reads are fixed: contour-pass.ts)
@group(0) @binding(9) var<storage, read_write> surface_points: array<f32>;

/** A segment of a level in a triangle: `ok` false when none crosses it. */
struct Crossed {
  ok: bool,
  a: vec3f,
  b: vec3f,
}

// the point of the edge from `pb` (below, of value `fb`) to `pa` (above, `fa`) on `level`: the
// same from either triangle of the edge
fn crossing(pb: vec3f, fb: f32, pa: vec3f, fa: f32, level: f32) -> vec3f {
  let t = clamp((level - fb) / (fa - fb), 0.0, 1.0);
  return pb + t * (pa - pb);
}

// the segment of `level` in the triangle of points `p` and values `f` (contours.ts)
fn march(p: array<vec3f, 3>, f: array<f32, 3>, level: f32) -> Crossed {
  var none: Crossed;
  none.ok = false;
  var q = p;
  var g = f;
  var above: array<bool, 3>;
  var count = 0u;
  for (var k = 0u; k < 3u; k++) {
    above[k] = g[k] > level + params.tol;
    count += select(0u, 1u, above[k]);
  }
  if (count == 0u || count == 3u) {
    return none;
  }
  // the vertex alone on its side
  var lone = 2u;
  if (above[1] == above[2]) {
    lone = 0u;
  } else if (above[0] == above[2]) {
    lone = 1u;
  }
  var ends: array<vec3f, 2>;
  for (var d = 1u; d < 3u; d++) {
    let o = (lone + d) % 3u;
    if (above[lone]) {
      ends[d - 1u] = crossing(q[o], g[o], q[lone], g[lone], level);
    } else {
      ends[d - 1u] = crossing(q[lone], g[lone], q[o], g[o], level);
    }
  }
  if (all(ends[0] == ends[1])) {
    return none;
  }
  return Crossed(true, ends[0], ends[1]);
}

// whether two of the points of a triangle are the same (no area)
fn degenerate(p: array<vec3f, 3>) -> bool {
  return all(p[0] == p[1]) || all(p[1] == p[2]) || all(p[0] == p[2]);
}

// whether a value of a triangle is missing
fn missing(f: array<f32, 3>) -> bool {
  return f[0] < MISSING_BELOW || f[1] < MISSING_BELOW || f[2] < MISSING_BELOW;
}

// the value of the slicer's point `k`, or a missing one
fn sample_value(k: u32) -> f32 {
  let s = samples[k];
  let a = field[s.x];
  let b = field[s.y];
  if (a < MISSING_BELOW || b < MISSING_BELOW) {
    return -3e38;
  }
  return a + bitcast<f32>(s.z) * (b - a);
}

fn index_of(gid: vec3u, groups: vec3u) -> u32 {
  return gid.x + gid.y * groups.x * WORKGROUP;
}

@compute @workgroup_size(256)
fn cut_lines(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let s = index_of(gid, groups);
  if (s >= params.count) {
    return;
  }
  var xy: array<vec3f, 4>;
  var v: array<f32, 4>;
  for (var k = 0u; k < 4u; k++) {
    xy[k] = vec3f(points[4u * s + k], 0.0);
    v[k] = sample_value(4u * s + k);
  }
  // the slot's triangles (0, 1, 2) and (0, 2, 3)
  for (var half = 0u; half < 2u; half++) {
    let p = array<vec3f, 3>(xy[0], xy[1u + half], xy[2u + half]);
    let f = array<f32, 3>(v[0], v[1u + half], v[2u + half]);
    if (missing(f) || degenerate(p)) {
      continue;
    }
    for (var l = 0u; l < params.levels; l++) {
      let crossed = march(p, f, levels[l]);
      if (!crossed.ok) {
        continue;
      }
      let i = atomicAdd(&args[1], 1u);
      if (i < params.capacity) {
        cut_points[2u * i] = crossed.a.xy;
        cut_points[2u * i + 1u] = crossed.b.xy;
      }
    }
  }
}

fn coord(v: u32) -> vec3f {
  return vec3f(coords[3u * v], coords[3u * v + 1u], coords[3u * v + 2u]);
}

fn put(index: u32, p: vec3f) {
  surface_points[3u * index] = p.x;
  surface_points[3u * index + 1u] = p.y;
  surface_points[3u * index + 2u] = p.z;
}

@compute @workgroup_size(256)
fn surface_lines(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(num_workgroups) groups: vec3u,
) {
  let t = index_of(gid, groups);
  if (t >= params.count) {
    return;
  }
  let corners = vec3u(triangles[3u * t], triangles[3u * t + 1u], triangles[3u * t + 2u]);
  let p = array<vec3f, 3>(coord(corners.x), coord(corners.y), coord(corners.z));
  let f = array<f32, 3>(field[corners.x], field[corners.y], field[corners.z]);
  if (missing(f) || degenerate(p)) {
    return;
  }
  for (var l = 0u; l < params.levels; l++) {
    let crossed = march(p, f, levels[l]);
    if (!crossed.ok) {
      continue;
    }
    let i = atomicAdd(&args[1], 1u);
    if (i < params.capacity) {
      let first = 5u * i;
      put(first, crossed.a);
      put(first + 1u, crossed.b);
      for (var k = 0u; k < 3u; k++) {
        put(first + 2u + k, p[k]);
      }
    }
  }
}

@compute @workgroup_size(1)
fn finish() {
  let asked = atomicLoad(&args[1]);
  atomicStore(&args[4], asked);
  atomicStore(&args[1], min(asked, params.capacity));
}
