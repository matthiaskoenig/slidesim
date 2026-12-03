// The pressure lines on the GPU (contour-pass.ts): marching triangles as flow/pressure-levels.ts
// `marchTriangles` does them, step by step, in f32 on the values less the lowest pressure.
//
// `cut_lines`: one invocation per triangle of the slicer's cut (slice/slice.wgsl), two a slot,
// (0, 1, 2) and (0, 2, 3), on the points of the plane's picture, the value of each point
// interpolated on its edge as `gather_nodal` does; the segments, points of the picture, are what
// the line pass lifts onto the plane (lines3d.ts `lifted`). `surface_lines`: one per triangle of
// the boundary surface; a segment's two ends, then the three corners of its triangle (the face the
// line pass draws it on, lines3d.ts `edges`), five points each. Each segment is appended by an
// atomic add to the instance count of the line pass's indirect draw, into buffers sized for the
// most segments there can be (contour-pass.ts); `finish` keeps the count asked for and clamps the
// drawn one to the buffers. Before each, `cut_claims` and `surface_claims` claim the edges whose
// two vertices lie on a level in a hash table (keyed by the points' edges of the mesh, or the
// vertices), with the first triangle on each whose third vertex lies above and below: only the
// one named draws it (the first above, else the first below), so that it is drawn once.

struct Params {
  // slots (the cut's triangles: two each), triangles or tetrahedra
  count: u32,
  // the segments the buffers hold
  capacity: u32,
  levels: u32,
  // above a level: more than it by more than this; below: less by more
  tol: f32,
  // the entries of the table of the edges on a level, a power of two
  table: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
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
// the tetrahedra (the slicer's), and the widest span of the values of one of them (f32 >= 0 as
// its bits, which order as the u32 do)
@group(0) @binding(13) var<storage, read> cells: array<vec4u>;
@group(0) @binding(14) var<storage, read_write> widest: array<atomic<u32>, 1>;
// the edges on a level, 3 words per entry of a hash table: the triangle and edge which claimed it
// (3 t + k, + 1; 0: free), and of the triangles on it whose third vertex lies above, and below,
// the first (its index complemented, as an atomic max keeps the least; 0: none)
@group(0) @binding(15) var<storage, read_write> claims: array<atomic<u32>>;

/** A segment of a level in a triangle: `ok` false when none crosses it. */
struct Crossed {
  ok: bool,
  a: vec3f,
  b: vec3f,
}

// the point of the edge from `pb` (below, of value `fb`) to `pa` (above, `fa`) on `level`: the
// same from either triangle of the edge
fn crossing(pb: vec3f, fb: f32, pa: vec3f, fa: f32, level: f32) -> vec3f {
  // a vertex on the level is the crossing itself: no sliver beside it
  if (abs(fb - level) <= params.tol) {
    return pb;
  }
  if (abs(fa - level) <= params.tol) {
    return pa;
  }
  let t = clamp((level - fb) / (fa - fb), 0.0, 1.0);
  return pb + t * (pa - pb);
}

// the segment of `level` in the triangle of points `p` and values `f` (flow/pressure-levels.ts)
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

// the side of `x` about `level`: 1 above, 2 below, 0 on it (within the tolerance)
fn side_of(x: f32, level: f32) -> u32 {
  if (x > level + params.tol) {
    return 1u;
  }
  if (x < level - params.tol) {
    return 2u;
  }
  return 0u;
}

/** An edge of a triangle on a level: its local edge `k` (corners k, k + 1), its third's side. */
struct OnEdge {
  // 3: none (not exactly two vertices on the level)
  k: u32,
  third: u32,
}

fn on_edge(f: array<f32, 3>, level: f32) -> OnEdge {
  var g = f;
  var on = 0u;
  var third = 0u;
  for (var k = 0u; k < 3u; k++) {
    if (side_of(g[k], level) == 0u) {
      on++;
    } else {
      third = k;
    }
  }
  if (on != 2u) {
    return OnEdge(3u, 0u);
  }
  return OnEdge((third + 1u) % 3u, side_of(g[third], level));
}

/** The key of the segment between the points of keys `p` and `q`, whichever way round. */
fn segment_key(p: vec2u, q: vec2u) -> vec4u {
  if (p.x < q.x || (p.x == q.x && p.y < q.y)) {
    return vec4u(p, q);
  }
  return vec4u(q, p);
}

fn hash4(k: vec4u) -> u32 {
  var h = k.x * 0x9e3779b1u;
  h = (h ^ (h >> 15u)) + k.y * 0x85ebca6bu;
  h = (h ^ (h >> 13u)) + k.z * 0xc2b2ae35u;
  h = (h ^ (h >> 16u)) + k.w * 0x27d4eb2fu;
  h ^= h >> 15u;
  h *= 0x2c1b3c6du;
  h ^= h >> 12u;
  return h;
}

// the edge on the level of triangle `t` (on edge `k`, its third vertex on side `third`) claimed:
// the triangle drawing it is the first whose third lies above, else the first whose third lies
// below (flow/pressure-levels.ts `marchTriangles`)
fn claim(h: u32, t: u32, third: u32) {
  if (third == 1u) {
    atomicMax(&claims[3u * h + 1u], ~t);
  } else {
    atomicMax(&claims[3u * h + 2u], ~t);
  }
}

// whether triangle `t` draws the edge of entry `h`
fn draws(h: u32, t: u32) -> bool {
  let above = atomicLoad(&claims[3u * h + 1u]);
  let below = atomicLoad(&claims[3u * h + 2u]);
  return select(~below, ~above, above != 0u) == t;
}

// the segment of the edge on the level of a triangle of points `p` and values `f`: from each of
// its two vertices on the level towards the third, as `march` takes them
// (flow/pressure-levels.ts)
fn edge_segment(p: array<vec3f, 3>, f: array<f32, 3>, e: OnEdge, level: f32) -> Crossed {
  var q = p;
  var g = f;
  let m = (e.k + 2u) % 3u;
  var ends: array<vec3f, 2>;
  for (var d = 0u; d < 2u; d++) {
    let i = (e.k + d) % 3u;
    if (e.third == 1u) {
      ends[d] = crossing(q[i], g[i], q[m], g[m], level);
    } else {
      ends[d] = crossing(q[m], g[m], q[i], g[i], level);
    }
  }
  if (all(ends[0] == ends[1])) {
    var none: Crossed;
    none.ok = false;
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

// the slicer's point of corner `c` of the cut's triangle `t` (2 s + half: (0, 1, 2) or (0, 2, 3)
// of slot s)
fn cut_corner(t: u32, c: u32) -> u32 {
  return 4u * (t / 2u) + select(c + t % 2u, 0u, c == 0u);
}

// the key of edge `id % 3` of the cut's triangle `id / 3`: its points' edges of the mesh (as the
// slicer keys them), the same in the slots of both tetrahedra beside it
fn cut_edge_key(id: u32) -> vec4u {
  let t = id / 3u;
  let k = id % 3u;
  return segment_key(samples[cut_corner(t, k)].xy, samples[cut_corner(t, (k + 1u) % 3u)].xy);
}

// the entry of the edge `id` (3 t + k) of the cut, claimed by `id` when new
fn cut_entry(id: u32) -> u32 {
  let key = cut_edge_key(id);
  let mask = params.table - 1u;
  var h = hash4(key) & mask;
  loop {
    let r = atomicCompareExchangeWeak(&claims[3u * h], 0u, id + 1u);
    if (r.exchanged) {
      return h;
    }
    // a weak exchange may fail spuriously: the same entry again
    if (r.old_value == 0u) {
      continue;
    }
    if (all(cut_edge_key(r.old_value - 1u) == key)) {
      return h;
    }
    h = (h + 1u) & mask;
  }
  return h;
}

/** The cut's triangle `t`: its points and values; `ok` false when none is drawn there. */
struct CutTriangle {
  ok: bool,
  p: array<vec3f, 3>,
  f: array<f32, 3>,
}

fn cut_triangle(t: u32) -> CutTriangle {
  var out: CutTriangle;
  for (var c = 0u; c < 3u; c++) {
    let k = cut_corner(t, c);
    out.p[c] = vec3f(points[k], 0.0);
    out.f[c] = sample_value(k);
  }
  out.ok = !missing(out.f) && !degenerate(out.p);
  return out;
}

// `cut_claims`: the edges of the cut's triangles on a level, claimed (before `cut_lines`)
@compute @workgroup_size(256)
fn cut_claims(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let t = index_of(gid, groups);
  if (t >= 2u * params.count) {
    return;
  }
  let tri = cut_triangle(t);
  if (!tri.ok) {
    return;
  }
  for (var l = 0u; l < params.levels; l++) {
    let e = on_edge(tri.f, levels[l]);
    if (e.k < 3u) {
      claim(cut_entry(3u * t + e.k), t, e.third);
    }
  }
}

@compute @workgroup_size(256)
fn cut_lines(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let t = index_of(gid, groups);
  if (t >= 2u * params.count) {
    return;
  }
  let tri = cut_triangle(t);
  if (!tri.ok) {
    return;
  }
  for (var l = 0u; l < params.levels; l++) {
    let level = levels[l];
    let e = on_edge(tri.f, level);
    var crossed: Crossed;
    if (e.k < 3u) {
      if (!draws(cut_entry(3u * t + e.k), t)) {
        continue;
      }
      crossed = edge_segment(tri.p, tri.f, e, level);
    } else {
      crossed = march(tri.p, tri.f, level);
    }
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

fn coord(v: u32) -> vec3f {
  return vec3f(coords[3u * v], coords[3u * v + 1u], coords[3u * v + 2u]);
}

fn put(index: u32, p: vec3f) {
  surface_points[3u * index] = p.x;
  surface_points[3u * index + 1u] = p.y;
  surface_points[3u * index + 2u] = p.z;
}

// the key of edge `id % 3` of the boundary's triangle `id / 3`: its two vertices
fn surface_edge_key(id: u32) -> vec4u {
  let t = id / 3u;
  let k = id % 3u;
  let a = triangles[3u * t + k];
  let b = triangles[3u * t + (k + 1u) % 3u];
  return segment_key(vec2u(a, a), vec2u(b, b));
}

// the entry of the edge `id` (3 t + k) of the boundary, claimed by `id` when new
fn surface_entry(id: u32) -> u32 {
  let key = surface_edge_key(id);
  let mask = params.table - 1u;
  var h = hash4(key) & mask;
  loop {
    let r = atomicCompareExchangeWeak(&claims[3u * h], 0u, id + 1u);
    if (r.exchanged) {
      return h;
    }
    if (r.old_value == 0u) {
      continue;
    }
    if (all(surface_edge_key(r.old_value - 1u) == key)) {
      return h;
    }
    h = (h + 1u) & mask;
  }
  return h;
}

/** The boundary's triangle `t`: its corners, points and values; `ok` false when none is drawn. */
struct SurfaceTriangle {
  ok: bool,
  p: array<vec3f, 3>,
  f: array<f32, 3>,
}

fn surface_triangle(t: u32) -> SurfaceTriangle {
  var out: SurfaceTriangle;
  for (var c = 0u; c < 3u; c++) {
    let v = triangles[3u * t + c];
    out.p[c] = coord(v);
    out.f[c] = field[v];
  }
  out.ok = !missing(out.f) && !degenerate(out.p);
  return out;
}

// `surface_claims`: the edges of the boundary's triangles on a level, claimed (before
// `surface_lines`)
@compute @workgroup_size(256)
fn surface_claims(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(num_workgroups) groups: vec3u,
) {
  let t = index_of(gid, groups);
  if (t >= params.count) {
    return;
  }
  let tri = surface_triangle(t);
  if (!tri.ok) {
    return;
  }
  for (var l = 0u; l < params.levels; l++) {
    let e = on_edge(tri.f, levels[l]);
    if (e.k < 3u) {
      claim(surface_entry(3u * t + e.k), t, e.third);
    }
  }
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
  let tri = surface_triangle(t);
  if (!tri.ok) {
    return;
  }
  for (var l = 0u; l < params.levels; l++) {
    let level = levels[l];
    let e = on_edge(tri.f, level);
    var crossed: Crossed;
    if (e.k < 3u) {
      if (!draws(surface_entry(3u * t + e.k), t)) {
        continue;
      }
      crossed = edge_segment(tri.p, tri.f, e, level);
    } else {
      crossed = march(tri.p, tri.f, level);
    }
    if (!crossed.ok) {
      continue;
    }
    let i = atomicAdd(&args[1], 1u);
    if (i < params.capacity) {
      let first = 5u * i;
      put(first, crossed.a);
      put(first + 1u, crossed.b);
      for (var k = 0u; k < 3u; k++) {
        put(first + 2u + k, tri.p[k]);
      }
    }
  }
}

// `tet_spans`: one invocation per tetrahedron, the widest span of its values (none with a missing
// one) kept: what sizes the buffers of the cut's lines (contour-pass.ts)
@compute @workgroup_size(256)
fn tet_spans(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let c = index_of(gid, groups);
  if (c >= params.count) {
    return;
  }
  let t = cells[c];
  let f = vec4f(field[t.x], field[t.y], field[t.z], field[t.w]);
  if (any(f < vec4f(MISSING_BELOW))) {
    return;
  }
  let span = max(max(f.x, f.y), max(f.z, f.w)) - min(min(f.x, f.y), min(f.z, f.w));
  atomicMax(&widest[0], bitcast<u32>(max(span, 0.0)));
}

@compute @workgroup_size(1)
fn finish() {
  let asked = atomicLoad(&args[1]);
  atomicStore(&args[4], asked);
  atomicStore(&args[1], min(asked, params.capacity));
}
