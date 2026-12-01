// The slice of a tetrahedral mesh by an axis-aligned plane on the GPU (gpu-slice.ts), drawn by
// the mesh and line passes from these buffers without a read-back.
//
// `slice_tets`: one invocation per tetrahedron, as the CPU slice (slice.ts): a vertex is below
// when its coordinate is less than the position, else above; each edge from below to above gives
// a point, at the vertex above when that one lies on the plane; a cut of fewer than three
// distinct points, or of no area, gives nothing. A cut tetrahedron appends one slot (an atomic
// add to the vertex count of the draw's indirect arguments): 4 points, their edges and weights,
// and the tetrahedron. The triangles of slot s are fixed, (4s, 4s+1, 4s+2) and (4s, 4s+2, 4s+3);
// a cut of three points repeats its last, which makes the second triangle empty.
// `finish_slice` clamps the count to the capacity and keeps the slots asked for (args[4]): the
// caller grows the buffers when they did not fit.
// `gather_nodal`, `gather_cells`: the values of the points (P1, interpolated on their edges) or
// of the triangles (their tetrahedron's cell value), normalised to the range as geometry.ts
// `normalise` does.
// `cut_facets`: one invocation per facet of a tag, a segment where it crosses the plane, appended
// to the instances of the line pass's indirect draw.

struct SliceParams {
  axis: u32,
  // relative to the centre, as the coordinates
  position: f32,
  // tetrahedra, or facets
  count: u32,
  // slots
  capacity: u32,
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

/** The point of the edge from `a` (below, at `da`) to `b` (above, at `db`): (a, b, t). */
fn edge_point(a: u32, b: u32, da: f32, db: f32) -> vec3u {
  if (db == 0.0) {
    return vec3u(b, b, bitcast<u32>(0.0));
  }
  return vec3u(a, b, bitcast<u32>(da / (da - db)));
}

fn in_plane(p: vec3u, uv: vec2u) -> vec2f {
  let t = bitcast<f32>(p.z);
  let a = vec2f(coord(p.x, uv.x), coord(p.x, uv.y));
  let b = vec2f(coord(p.y, uv.x), coord(p.y, uv.y));
  return a + t * (b - a);
}

fn cross2(a: vec2f, b: vec2f) -> f32 {
  return a.x * b.y - a.y * b.x;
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
    d[k] = coord(index[k], params.axis) - params.position;
    if (d[k] < 0.0) {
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
  let uv = plane_axes(params.axis);
  var xy: array<vec2f, 4>;
  for (var k = 0u; k < m; k++) {
    xy[k] = in_plane(pts[k], uv);
  }
  let area = cross2(xy[1] - xy[0], xy[2] - xy[0]);
  if (area == 0.0) {
    return;
  }
  if (m == 3u) {
    pts[3] = pts[2];
    xy[3] = xy[2];
  }
  let slot = atomicAdd(&args[0], 6u) / 6u;
  if (slot >= params.capacity) {
    return;
  }
  // counterclockwise: reversed (0, 3, 2, 1) when clockwise
  for (var k = 0u; k < 4u; k++) {
    var source = k;
    if (area < 0.0 && k > 0u) {
      source = 4u - k;
    }
    points[4u * slot + k] = xy[source];
    samples[4u * slot + k] = vec4u(pts[source], 0u);
  }
  tets[slot] = c;
}

@compute @workgroup_size(1)
fn finish_slice() {
  let vertices = atomicLoad(&args[0]);
  atomicStore(&args[4], vertices / 6u);
  atomicStore(&args[0], min(vertices, 6u * params.capacity));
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

@compute @workgroup_size(256)
fn cut_facets(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let f = index_of(gid, groups);
  if (f >= facet_params.count) {
    return;
  }
  let axis = facet_params.axis;
  var index = array<u32, 3>(facets[3u * f], facets[3u * f + 1u], facets[3u * f + 2u]);
  var d: array<f32, 3>;
  var mask = 0u;
  for (var k = 0u; k < 3u; k++) {
    d[k] = coord(index[k], axis) - facet_params.position;
    if (d[k] < 0.0) {
      mask |= 1u << k;
    }
  }
  if (mask == 0u || mask == 7u) {
    return;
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
  var p1: vec3u;
  var p2: vec3u;
  if (below) {
    p1 = edge_point(index[lone], index[o1], d[lone], d[o1]);
    p2 = edge_point(index[lone], index[o2], d[lone], d[o2]);
  } else {
    p1 = edge_point(index[o1], index[lone], d[o1], d[lone]);
    p2 = edge_point(index[o2], index[lone], d[o2], d[lone]);
  }
  if (all(p1.xy == p2.xy)) {
    return;
  }
  let uv = plane_axes(axis);
  let slot = atomicAdd(&line_args[1], 1u);
  line_points[2u * slot] = in_plane(p1, uv);
  line_points[2u * slot + 1u] = in_plane(p2, uv);
}
