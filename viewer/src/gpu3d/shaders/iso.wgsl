// The iso-surfaces of a nodal field by marching tetrahedra on the GPU (iso-pass.ts), step by step
// as the CPU's reference (iso.ts), for all levels in one pass.
//
// `iso_tets`: one invocation per tetrahedron. A tetrahedron with a missing value (below
// `MISSING_BELOW`, as the slicer uploads them) draws nothing. Per level, a vertex is below when
// its value is less than the level, else above; one vertex apart gives a triangle, two apart a
// quad of two triangles (round ac, ad, bd, bc for a and b below, split on ac-bd), the points on
// the edges from below to above, each triangle turned counterclockwise towards the larger
// values. The triangles of all levels of a tetrahedron are counted first and appended at once
// (one atomic add to the triangles asked for); those beyond the capacity are not written.
// `finish_iso` sets the vertex count of the draw's indirect arguments to those which fitted: the
// caller grows the buffers when not all did and extracts again.

struct IsoParams {
  // tetrahedra
  count: u32,
  // triangles the vertices hold
  capacity: u32,
  // the levels used of `level`, 1 to 4
  levels: u32,
  _pad: u32,
  level: vec4f,
}

const MISSING_BELOW: f32 = -1e37;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> params: IsoParams;
// [V, 3] f32, relative to the mesh's centre (the slicer's)
@group(0) @binding(1) var<storage, read> coords: array<f32>;
@group(0) @binding(2) var<storage, read> cells: array<vec4u>;
// [V] the nodal values; missing ones below MISSING_BELOW
@group(0) @binding(3) var<storage, read> values: array<f32>;
// [vertex count, instance count, first vertex, first instance, triangles asked for]
@group(0) @binding(4) var<storage, read_write> args: array<atomic<u32>, 5>;
// 2 per vertex: (x, y, z relative to the centre, level index), (unit normal, 0)
@group(0) @binding(5) var<storage, read_write> vertices: array<vec4f>;

fn index_of(gid: vec3u, groups: vec3u) -> u32 {
  return gid.x + gid.y * groups.x * WORKGROUP;
}

fn position(v: u32) -> vec3f {
  return vec3f(coords[3u * v], coords[3u * v + 1u], coords[3u * v + 2u]);
}

/** The point at `level` of the edge from `pu` (below, `fu`) to `pw` (above, `fw`). */
fn crossing(pu: vec3f, pw: vec3f, fu: f32, fw: f32, level: f32) -> vec3f {
  let t = (level - fu) / (fw - fu);
  return pu + t * (pw - pu);
}

/** The triangles of a tetrahedron at a level: 0, 1 or 2. */
fn triangles_of(below: u32) -> u32 {
  let n = countOneBits(below);
  if (n == 0u || n == 4u) {
    return 0u;
  }
  return select(1u, 2u, n == 2u);
}

/** Writes triangle `t` (when it fits) of level `l` with the normal `n`. */
fn emit(t: u32, a: vec3f, b: vec3f, c: vec3f, l: f32, n: vec3f) {
  if (t >= params.capacity) {
    return;
  }
  let o = 6u * t;
  vertices[o] = vec4f(a, l);
  vertices[o + 1u] = vec4f(n, 0.0);
  vertices[o + 2u] = vec4f(b, l);
  vertices[o + 3u] = vec4f(n, 0.0);
  vertices[o + 4u] = vec4f(c, l);
  vertices[o + 5u] = vec4f(n, 0.0);
}

@compute @workgroup_size(256)
fn iso_tets(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let c = index_of(gid, groups);
  if (c >= params.count) {
    return;
  }
  let cell = cells[c];
  var index = array<u32, 4>(cell.x, cell.y, cell.z, cell.w);
  var f: array<f32, 4>;
  for (var k = 0u; k < 4u; k++) {
    f[k] = values[index[k]];
    if (f[k] < MISSING_BELOW) {
      return;
    }
  }
  // the triangles of every level, counted before they are appended
  var below: array<u32, 4>;
  var total = 0u;
  for (var l = 0u; l < params.levels; l++) {
    let level = params.level[l];
    var mask = 0u;
    for (var k = 0u; k < 4u; k++) {
      if (f[k] < level) {
        mask |= 1u << k;
      }
    }
    below[l] = mask;
    total += triangles_of(mask);
  }
  if (total == 0u) {
    return;
  }
  var t = atomicAdd(&args[4], total);
  var p: array<vec3f, 4>;
  for (var k = 0u; k < 4u; k++) {
    p[k] = position(index[k]);
  }
  // the gradient of the field in the tetrahedron, towards the larger values: the normal of its
  // iso-surfaces (the inverse of the edges' matrix times the differences of the values)
  let e1 = p[1] - p[0];
  let e2 = p[2] - p[0];
  let e3 = p[3] - p[0];
  let det = dot(e1, cross(e2, e3));
  let g = sign(det) * ((f[1] - f[0]) * cross(e2, e3) + (f[2] - f[0]) * cross(e3, e1)
    + (f[3] - f[0]) * cross(e1, e2));
  for (var l = 0u; l < params.levels; l++) {
    let mask = below[l];
    let count = countOneBits(mask);
    if (count == 0u || count == 4u) {
      continue;
    }
    let level = params.level[l];
    let li = f32(l);
    // the vertices below, then above, each in their order
    var order: array<u32, 4>;
    var lo = 0u;
    var hi = count;
    var sum_lo = vec3f(0.0);
    var sum_hi = vec3f(0.0);
    for (var k = 0u; k < 4u; k++) {
      if ((mask & (1u << k)) != 0u) {
        order[lo] = k;
        lo++;
        sum_lo += p[k];
      } else {
        order[hi] = k;
        hi++;
        sum_hi += p[k];
      }
    }
    // from the mean of those below to the mean of those above: where the field grows
    let dir = sum_hi / f32(4u - count) - sum_lo / f32(count);
    var n = g;
    if (!(dot(n, n) > 0.0)) {
      n = dir;
    }
    n = select(vec3f(0.0), normalize(n), dot(n, n) > 0.0);
    if (count == 2u) {
      let a = order[0];
      let b = order[1];
      let cc = order[2];
      let d = order[3];
      let ac = crossing(p[a], p[cc], f[a], f[cc], level);
      let ad = crossing(p[a], p[d], f[a], f[d], level);
      let bd = crossing(p[b], p[d], f[b], f[d], level);
      let bc = crossing(p[b], p[cc], f[b], f[cc], level);
      if (dot(cross(bd - ac, bc - ad), dir) < 0.0) {
        emit(t, ac, bc, bd, li, n);
        emit(t + 1u, ac, bd, ad, li, n);
      } else {
        emit(t, ac, ad, bd, li, n);
        emit(t + 1u, ac, bd, bc, li, n);
      }
      t += 2u;
      continue;
    }
    // one apart: below (count 1, first in `order`) or above (count 3, last)
    var q: array<vec3f, 3>;
    if (count == 1u) {
      let s = order[0];
      for (var k = 0u; k < 3u; k++) {
        let o = order[k + 1u];
        q[k] = crossing(p[s], p[o], f[s], f[o], level);
      }
    } else {
      let s = order[3];
      for (var k = 0u; k < 3u; k++) {
        let o = order[k];
        q[k] = crossing(p[o], p[s], f[o], f[s], level);
      }
    }
    if (dot(cross(q[1] - q[0], q[2] - q[0]), dir) < 0.0) {
      emit(t, q[0], q[2], q[1], li, n);
    } else {
      emit(t, q[0], q[1], q[2], li, n);
    }
    t += 1u;
  }
}

@compute @workgroup_size(1)
fn finish_iso() {
  let asked = atomicLoad(&args[4]);
  atomicStore(&args[0], 3u * min(asked, params.capacity));
}
