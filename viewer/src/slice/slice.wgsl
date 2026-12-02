// The slice of a tetrahedral mesh by an axis-aligned plane on the GPU (gpu-slice.ts), drawn by
// the mesh and line passes from these buffers without a read-back.
//
// `slice_tets`: one invocation per tetrahedron, as the CPU slice (slice.ts): a vertex within
// `tol` of the plane lies on it, else below or above; on it counts as above (at the mesh's lowest
// coordinate, `mirror`: as below); each edge from below to above gives a point, at its vertex on
// the plane when one is; a cut of fewer than three distinct points, or of no area, gives
// nothing. A cut tetrahedron appends one slot (an atomic add to the vertex count of the draw's
// indirect arguments): 4 points, their edges and weights, and the tetrahedron. The triangles of
// slot s are fixed, (4s, 4s+1, 4s+2) and (4s, 4s+2, 4s+3); a quad starts at the point whose
// diagonal leaves the larger smallest triangle. A cut of three points repeats its third as the
// fourth: the second triangle is empty, or, for a clockwise cut (whose points are reversed to 0,
// 3, 2, 1), the first. The empty triangles stay: drawn as nothing.
// `finish_slice` clamps the count to the capacity and keeps the slots asked for (args[4]): the
// caller grows the buffers when they did not fit.
// `slice_edges`: one invocation per slot, the edges of its cut (where the plane crosses the
// faces of its tetrahedron; never the diagonal which splits a quad into its two triangles), each
// once: an edge between two cut tetrahedra is in both slots, and the slot which claims its key
// in a hash table first draws it. `slice_edge_sizes` then gives each edge the smallest and the
// largest size of the cuts it bounds (`slot_size`; one cut: its size twice), independent of which
// slot drew it: the line pass fades each side by its size on the screen and draws the edge at
// the mean, so that the tiny cuts where the plane passes near a vertex of the mesh draw nothing,
// and a thin strip between two large cuts (the plane just off a face) draws its two sides as one
// line, not two.
// `gather_nodal`, `gather_cells`: the values of the points (P1, interpolated on their edges) or
// of the triangles (their tetrahedron's cell value), normalised to the range as geometry.ts
// `normalise` does. Each panel has its own inputs and values.
// `facet_keys`, `facet_emit`: the cut of the facets of a tag (as facets.ts): a facet crossing
// the plane gives a segment; a facet in the plane gives its edges, of which those no other facet
// in the plane has are drawn (a wall in the plane is outlined). The first pass counts the
// segments by key in a hash table, the second draws each once, appended to the instances of the
// line pass's indirect draw.

struct SliceParams {
  axis: u32,
  // relative to the centre, as the coordinates
  position: f32,
  // tetrahedra, or facets
  count: u32,
  // slots
  capacity: u32,
  // 1: on the plane counts as below (the mesh's lowest coordinate)
  mirror: u32,
  // the entries of the hash table, a power of two
  table: u32,
  // within this of the plane a vertex lies on it
  tol: f32,
  _pad: u32,
}

struct GatherParams {
  lo: f32,
  // hi - lo; 0: every value in the middle (normalise)
  width: f32,
  capacity: u32,
  _pad: u32,
}

const INVALID: f32 = -1e30;
const MISSING_BELOW: f32 = -1e37;
const BOUND: f32 = 1e6;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> params: SliceParams;
// [V, 3] f32, relative to the mesh's centre
@group(0) @binding(1) var<storage, read> coords: array<f32>;
@group(0) @binding(2) var<storage, read> cells: array<vec4u>;
// [vertex count, instance count, first vertex, first instance, slots asked for]
@group(0) @binding(3) var<storage, read_write> args: array<atomic<u32>, 5>;
// 4 per slot: in-plane, relative to the plane's centre
@group(0) @binding(4) var<storage, read_write> points: array<vec2f>;
// 4 per slot: (a, b, bitcast t, 0)
@group(0) @binding(5) var<storage, read_write> samples: array<vec4u>;
// 1 per slot
@group(0) @binding(6) var<storage, read_write> tets: array<u32>;

@group(0) @binding(8) var<uniform> gather: GatherParams;
// [V] nodal values, or [N] cell values; missing ones below MISSING_BELOW
@group(0) @binding(9) var<storage, read> inputs: array<f32>;
// 4 per slot (per point) or 2 (per triangle)
@group(0) @binding(10) var<storage, read_write> values: array<f32>;

@group(0) @binding(12) var<uniform> facet_params: SliceParams;
// [k, 3] the vertices of the facets
@group(0) @binding(13) var<storage, read> facets: array<u32>;
// [6, segments, 0, 0]
@group(0) @binding(14) var<storage, read_write> line_args: array<atomic<u32>, 4>;
// 2 per segment
@group(0) @binding(15) var<storage, read_write> line_points: array<vec2f>;
// the hash table of the segments, per entry: the candidate which claimed it + 1 (0: free); of
// the facets also the facets in the plane with its edge, and whether a crossing has it
@group(0) @binding(16) var<storage, read_write> table: array<atomic<u32>>;
// 2 per segment of the edges: the smallest and the largest size of its cuts (`slot_size`, um),
// their f32 bits (the u32 order for sizes >= 0, as atomicMin and atomicMax want)
@group(0) @binding(17) var<storage, read_write> line_sizes: array<atomic<u32>>;
// 1 per entry of the edge table: the segment drawn by the slot which claimed it
@group(0) @binding(18) var<storage, read_write> entry_lines: array<u32>;

fn index_of(gid: vec3u, groups: vec3u) -> u32 {
  return gid.x + gid.y * groups.x * WORKGROUP;
}

/** The in-plane axes of `axis`, in increasing order. */
fn plane_axes(axis: u32) -> vec2u {
  if (axis == 0u) {
    return vec2u(1u, 2u);
  }
  if (axis == 1u) {
    return vec2u(0u, 2u);
  }
  return vec2u(0u, 1u);
}

fn coord(v: u32, axis: u32) -> f32 {
  return coords[3u * v + axis];
}

/** The distance of `v` above the plane of `p`: 0 within its `tol`. */
fn distance(v: u32, p: SliceParams) -> f32 {
  let d = coord(v, p.axis) - p.position;
  return select(d, 0.0, abs(d) <= p.tol);
}

fn is_below(d: f32, mirror: u32) -> bool {
  return d < 0.0 || (mirror != 0u && d == 0.0);
}

/**
 * The point of the edge from `a` (below, at `da`) to `b` (above, at `db`): (a, b, t), or
 * (v, v, 0) for its vertex v on the plane (above by the rule, below by the mirror rule).
 */
fn edge_point(a: u32, b: u32, da: f32, db: f32) -> vec3u {
  if (db == 0.0) {
    return vec3u(b, b, bitcast<u32>(0.0));
  }
  if (da == 0.0) {
    return vec3u(a, a, bitcast<u32>(0.0));
  }
  return vec3u(a, b, bitcast<u32>(da / (da - db)));
}

/**
 * The point `p` in the picture of the slices on `axis` (plane.ts): its in-plane axes, the second
 * negated on x and y (z upwards).
 */
fn in_plane(p: vec3u, axis: u32) -> vec2f {
  let uv = plane_axes(axis);
  let t = bitcast<f32>(p.z);
  let a = vec2f(coord(p.x, uv.x), coord(p.x, uv.y));
  let b = vec2f(coord(p.y, uv.x), coord(p.y, uv.y));
  let q = a + t * (b - a);
  return vec2f(q.x, select(-q.y, q.y, axis == 2u));
}

fn cross2(a: vec2f, b: vec2f) -> f32 {
  return a.x * b.y - a.y * b.x;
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

@compute @workgroup_size(256)
fn slice_tets(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let c = index_of(gid, groups);
  if (c >= params.count) {
    return;
  }
  let cell = cells[c];
  var index = array<u32, 4>(cell.x, cell.y, cell.z, cell.w);
  var d: array<f32, 4>;
  var mask = 0u;
  for (var k = 0u; k < 4u; k++) {
    d[k] = distance(index[k], params);
    if (is_below(d[k], params.mirror)) {
      mask |= 1u << k;
    }
  }
  if (mask == 0u || mask == 15u) {
    return;
  }
  // the edges (below, above) around the cut
  var la: array<u32, 4>;
  var lb: array<u32, 4>;
  var n = 0u;
  let below = countOneBits(mask);
  if (below == 1u || below == 3u) {
    // one side has a single vertex: its three edges to the other side
    for (var k = 0u; k < 4u; k++) {
      for (var j = 0u; j < 4u; j++) {
        if ((mask & (1u << k)) != 0u && (mask & (1u << j)) == 0u) {
          la[n] = k;
          lb[n] = j;
          n++;
        }
      }
    }
  } else {
    var lo = array<u32, 2>(0u, 0u);
    var hi = array<u32, 2>(0u, 0u);
    var nl = 0u;
    var nh = 0u;
    for (var k = 0u; k < 4u; k++) {
      if ((mask & (1u << k)) != 0u) {
        lo[nl] = k;
        nl++;
      } else {
        hi[nh] = k;
        nh++;
      }
    }
    la = array<u32, 4>(lo[0], lo[0], lo[1], lo[1]);
    lb = array<u32, 4>(hi[0], hi[1], hi[1], hi[0]);
    n = 4u;
  }
  // the distinct points, in order around the cut
  var pts: array<vec3u, 4>;
  var m = 0u;
  for (var e = 0u; e < n; e++) {
    let p = edge_point(index[la[e]], index[lb[e]], d[la[e]], d[lb[e]]);
    var seen = false;
    for (var k = 0u; k < m; k++) {
      if (all(pts[k].xy == p.xy)) {
        seen = true;
      }
    }
    if (!seen) {
      pts[m] = p;
      m++;
    }
  }
  if (m < 3u) {
    return;
  }
  // in the picture. Points of different edges which f32 puts at the same place count once: on
  // the GPU only (the CPU slice, in f64, keeps them apart). It can turn a near-degenerate quad
  // into a triangle or drop a cut of no area in f32: never a triangle of no area drawn.
  var xy: array<vec2f, 4>;
  var kept: array<vec3u, 4>;
  var q = 0u;
  for (var k = 0u; k < m; k++) {
    let p = in_plane(pts[k], params.axis);
    var same = false;
    for (var j = 0u; j < q; j++) {
      if (all(xy[j] == p)) {
        same = true;
      }
    }
    if (!same) {
      xy[q] = p;
      kept[q] = pts[k];
      q++;
    }
  }
  if (q < 3u) {
    return;
  }
  // the polygon's area (twice, signed) decides: none, or which way round
  var area = 0.0;
  for (var k = 1u; k + 1u < q; k++) {
    area += cross2(xy[k] - xy[0], xy[k + 1u] - xy[0]);
  }
  if (area == 0.0) {
    return;
  }
  var start = 0u;
  if (q == 4u) {
    let along02 = min(
      abs(cross2(xy[1] - xy[0], xy[2] - xy[0])),
      abs(cross2(xy[2] - xy[0], xy[3] - xy[0])),
    );
    let along13 = min(
      abs(cross2(xy[2] - xy[1], xy[3] - xy[1])),
      abs(cross2(xy[3] - xy[1], xy[0] - xy[1])),
    );
    if (along13 > along02) {
      start = 1u;
    }
  } else {
    kept[3] = kept[2];
    xy[3] = xy[2];
  }
  let slot = atomicAdd(&args[0], 6u) / 6u;
  if (slot >= params.capacity) {
    return;
  }
  // counterclockwise from `start`: reversed (0, 3, 2, 1) when clockwise
  for (var k = 0u; k < 4u; k++) {
    var source = k;
    if (area < 0.0 && k > 0u) {
      source = 4u - k;
    }
    let j = (start + source) % 4u;
    points[4u * slot + k] = xy[j];
    samples[4u * slot + k] = vec4u(kept[j], 0u);
  }
  tets[slot] = c;
}

@compute @workgroup_size(1)
fn finish_slice() {
  let vertices = atomicLoad(&args[0]);
  atomicStore(&args[4], vertices / 6u);
  atomicStore(&args[0], min(vertices, 6u * params.capacity));
}

/** The key of the edge `id % 4` of slot `id / 4`: between its points k and k + 1. */
fn slot_edge_key(id: u32) -> vec4u {
  let s = id / 4u;
  let k = id % 4u;
  return segment_key(samples[4u * s + k].xy, samples[4u * s + (k + 1u) % 4u].xy);
}

/**
 * The size of the cut of slot `s` in the plane, um: 4 area / perimeter of its polygon (the side
 * of a square, the diameter of a triangle's incircle; small for a cut which is small or thin).
 */
fn slot_size(s: u32) -> f32 {
  var twice_area = 0.0;
  var perimeter = 0.0;
  for (var k = 0u; k < 4u; k++) {
    let p = points[4u * s + k];
    let q = points[4u * s + (k + 1u) % 4u];
    twice_area += p.x * q.y - q.x * p.y;
    perimeter += length(q - p);
  }
  if (perimeter <= 0.0) {
    return 0.0;
  }
  return 2.0 * abs(twice_area) / perimeter;
}

@compute @workgroup_size(256)
fn slice_edges(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let s = index_of(gid, groups);
  if (s >= min(atomicLoad(&args[0]) / 6u, params.capacity)) {
    return;
  }
  let mask = params.table - 1u;
  for (var k = 0u; k < 4u; k++) {
    let p = samples[4u * s + k].xy;
    let q = samples[4u * s + (k + 1u) % 4u].xy;
    // the repeated point of a cut of three
    if (all(p == q)) {
      continue;
    }
    let id = 4u * s + k;
    let key = segment_key(p, q);
    var h = hash4(key) & mask;
    loop {
      let r = atomicCompareExchangeWeak(&table[h], 0u, id + 1u);
      if (r.exchanged) {
        let i = atomicAdd(&line_args[1], 1u);
        line_points[2u * i] = points[4u * s + k];
        line_points[2u * i + 1u] = points[4u * s + (k + 1u) % 4u];
        entry_lines[h] = i;
        let size = bitcast<u32>(slot_size(s));
        atomicStore(&line_sizes[2u * i], size);
        atomicStore(&line_sizes[2u * i + 1u], size);
        break;
      }
      // a weak exchange may fail spuriously: the same entry again
      if (r.old_value == 0u) {
        continue;
      }
      // drawn by the slot which claimed it
      if (all(slot_edge_key(r.old_value - 1u) == key)) {
        break;
      }
      h = (h + 1u) & mask;
    }
  }
}

@compute @workgroup_size(256)
fn slice_edge_sizes(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(num_workgroups) groups: vec3u,
) {
  let s = index_of(gid, groups);
  if (s >= min(atomicLoad(&args[0]) / 6u, params.capacity)) {
    return;
  }
  let size = bitcast<u32>(slot_size(s));
  let mask = params.table - 1u;
  for (var k = 0u; k < 4u; k++) {
    let key = slot_edge_key(4u * s + k);
    // the repeated point of a cut of three
    if (all(key.xy == key.zw)) {
      continue;
    }
    var h = hash4(key) & mask;
    loop {
      let claimed = atomicLoad(&table[h]);
      // not drawn (cannot happen: slice_edges claimed every edge)
      if (claimed == 0u) {
        break;
      }
      if (all(slot_edge_key(claimed - 1u) == key)) {
        let i = entry_lines[h];
        atomicMin(&line_sizes[2u * i], size);
        atomicMax(&line_sizes[2u * i + 1u], size);
        break;
      }
      h = (h + 1u) & mask;
    }
  }
}

fn normalised(v: f32) -> f32 {
  if (v < MISSING_BELOW) {
    return INVALID;
  }
  if (gather.width == 0.0) {
    return select(select(0.5, 1.0, v > gather.lo), 0.0, v < gather.lo);
  }
  return clamp((v - gather.lo) / gather.width, -BOUND, BOUND);
}

@compute @workgroup_size(256)
fn gather_nodal(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let s = index_of(gid, groups);
  if (s >= min(atomicLoad(&args[0]) / 6u, gather.capacity)) {
    return;
  }
  for (var k = 0u; k < 4u; k++) {
    let p = samples[4u * s + k];
    let a = inputs[p.x];
    let b = inputs[p.y];
    var v = a;
    if (a >= MISSING_BELOW && b >= MISSING_BELOW) {
      v = a + bitcast<f32>(p.z) * (b - a);
    } else if (b < MISSING_BELOW) {
      v = b;
    }
    values[4u * s + k] = normalised(v);
  }
}

@compute @workgroup_size(256)
fn gather_cells(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let s = index_of(gid, groups);
  if (s >= min(atomicLoad(&args[0]) / 6u, gather.capacity)) {
    return;
  }
  let v = normalised(inputs[tets[s]]);
  values[2u * s] = v;
  values[2u * s + 1u] = v;
}

/** A segment a facet may give: its points, or none (`ok` false). */
struct Candidate {
  p: vec3u,
  q: vec3u,
  ok: bool,
}

/**
 * Candidate `which` of facet `f`: 0 the segment where it crosses the plane; 1 to 3 its edge
 * `which - 1` when it lies in the plane.
 */
fn facet_candidate(f: u32, which: u32) -> Candidate {
  let axis = facet_params.axis;
  var index = array<u32, 3>(facets[3u * f], facets[3u * f + 1u], facets[3u * f + 2u]);
  var d: array<f32, 3>;
  var mask = 0u;
  var on = 0u;
  for (var k = 0u; k < 3u; k++) {
    d[k] = distance(index[k], facet_params);
    if (is_below(d[k], facet_params.mirror)) {
      mask |= 1u << k;
    }
    if (d[k] == 0.0) {
      on++;
    }
  }
  var out: Candidate;
  out.ok = false;
  if (on == 3u) {
    if (which > 0u) {
      let a = index[which - 1u];
      let b = index[which % 3u];
      out.p = vec3u(a, a, bitcast<u32>(0.0));
      out.q = vec3u(b, b, bitcast<u32>(0.0));
      out.ok = true;
    }
    return out;
  }
  if (which > 0u || mask == 0u || mask == 7u) {
    return out;
  }
  // the lone vertex (alone on its side) and the other two
  let below = countOneBits(mask) == 1u;
  var lone = 0u;
  for (var k = 0u; k < 3u; k++) {
    if (((mask & (1u << k)) != 0u) == below) {
      lone = k;
    }
  }
  let o1 = (lone + 1u) % 3u;
  let o2 = (lone + 2u) % 3u;
  if (below) {
    out.p = edge_point(index[lone], index[o1], d[lone], d[o1]);
    out.q = edge_point(index[lone], index[o2], d[lone], d[o2]);
  } else {
    out.p = edge_point(index[o1], index[lone], d[o1], d[lone]);
    out.q = edge_point(index[o2], index[lone], d[o2], d[lone]);
  }
  out.ok = !all(out.p.xy == out.q.xy);
  return out;
}

fn facet_key(id: u32) -> vec4u {
  let c = facet_candidate(id / 4u, id % 4u);
  return segment_key(c.p.xy, c.q.xy);
}

/** The entry of `key` (of candidate `id`), claimed for it when the key has none yet. */
fn facet_entry(key: vec4u, id: u32) -> u32 {
  let mask = facet_params.table - 1u;
  var h = hash4(key) & mask;
  loop {
    let r = atomicCompareExchangeWeak(&table[3u * h], 0u, id + 1u);
    if (r.exchanged) {
      return h;
    }
    if (r.old_value == 0u) {
      continue;
    }
    if (all(facet_key(r.old_value - 1u) == key)) {
      return h;
    }
    h = (h + 1u) & mask;
  }
}

@compute @workgroup_size(256)
fn facet_keys(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let f = index_of(gid, groups);
  if (f >= facet_params.count) {
    return;
  }
  for (var which = 0u; which < 4u; which++) {
    let c = facet_candidate(f, which);
    if (!c.ok) {
      continue;
    }
    let h = facet_entry(segment_key(c.p.xy, c.q.xy), 4u * f + which);
    if (which == 0u) {
      atomicOr(&table[3u * h + 2u], 1u);
    } else {
      atomicAdd(&table[3u * h + 1u], 1u);
    }
  }
}

@compute @workgroup_size(256)
fn facet_emit(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let f = index_of(gid, groups);
  if (f >= facet_params.count) {
    return;
  }
  for (var which = 0u; which < 4u; which++) {
    let c = facet_candidate(f, which);
    if (!c.ok) {
      continue;
    }
    let id = 4u * f + which;
    // the entry is there (facet_keys): found, not claimed
    let h = facet_entry(segment_key(c.p.xy, c.q.xy), id);
    let crossing = atomicLoad(&table[3u * h + 2u]) != 0u;
    let edges = atomicLoad(&table[3u * h + 1u]);
    if (atomicLoad(&table[3u * h]) != id + 1u || !(crossing || edges == 1u)) {
      continue;
    }
    let i = atomicAdd(&line_args[1], 1u);
    line_points[2u * i] = in_plane(c.p, facet_params.axis);
    line_points[2u * i + 1u] = in_plane(c.q, facet_params.axis);
  }
}
