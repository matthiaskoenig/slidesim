// The iso-surfaces of a nodal field by marching tetrahedra on the GPU (iso-pass.ts), step by step
// as the CPU's reference (iso.ts, whose header gives the rules), for all levels in one pass.
// iso-vertex.wgsl, prepended, packs the vertices.
//
// `iso_faces`: one invocation per tetrahedron, before `iso_tets`, when the levels have faces on
// them: each face on a level (its three vertices on it, the fourth not) is entered in a hash
// table with the smallest id (4 c + level + 1) of the tetrahedra which have it. An entry holds
// only that id: the key of an entry is made again from the tetrahedron and level of its id (cells
// and values do not change within the dispatch), so that the tetrahedra entering one face race on
// one word. Without it (the table empty) every tetrahedron of a face draws it.
// `iso_tets`: one invocation per tetrahedron. A tetrahedron with a missing value (below
// `MISSING_BELOW`, as the slicer uploads them) draws nothing. Per level, its cut (or its face on
// the level, when the table says it is the face's tetrahedron; the faces are counted in
// `args[5]`: the caller runs `iso_faces` first when there are some, the table at most half full,
// and extracts again), of the triangles with some area;
// those of all levels are counted first and appended at once (one atomic add to the triangles
// asked for, `args[4]`); those beyond the capacity are not written.
// `finish_iso` sets the vertex count of the draw's indirect arguments to those which fitted: the
// caller grows the buffer when not all did and extracts again.

struct IsoParams {
  // tetrahedra
  count: u32,
  // triangles the vertices hold
  capacity: u32,
  // the levels used of `level`, 0 to 4
  levels: u32,
  // the entries of the table of faces, a power of two
  table: u32,
  level: vec4f,
}

const MISSING_BELOW: f32 = -1e37;
const WORKGROUP: u32 = 256u;
const NO_FACE: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: IsoParams;
// [V, 3] f32, relative to the mesh's centre (the slicer's)
@group(0) @binding(1) var<storage, read> coords: array<f32>;
@group(0) @binding(2) var<storage, read> cells: array<vec4u>;
// [V] the nodal values; missing ones below MISSING_BELOW
@group(0) @binding(3) var<storage, read> values: array<f32>;
// [vertex count, instance count, first vertex, first instance, triangles asked for, faces tried]
@group(0) @binding(4) var<storage, read_write> args: array<atomic<u32>, 6>;
// 1 per vertex (iso-vertex.wgsl)
@group(0) @binding(5) var<storage, read_write> vertices: array<vec4u>;
// the faces on a level: per entry the smallest id of their tetrahedra, 0 free
@group(0) @binding(6) var<storage, read_write> table: array<atomic<u32>>;

struct Tet {
  v: vec4u,
  f: vec4f,
  ok: bool,
}

/**
 * The cut of a tetrahedron at a level: its points round it, each the edge (below, above) it is
 * on, or (k, k) for the vertex k of a face on the level; the triangles kept (bit 0: (0, 1, 2),
 * bit 1: (0, 2, 3)); for a face, its fourth vertex.
 */
struct Cut {
  e: array<vec2u, 4>,
  n: u32,
  keep: u32,
  face: bool,
  fourth: u32,
}

fn index_of(gid: vec3u, groups: vec3u) -> u32 {
  return gid.x + gid.y * groups.x * WORKGROUP;
}

fn position(v: u32) -> vec3f {
  return vec3f(coords[3u * v], coords[3u * v + 1u], coords[3u * v + 2u]);
}

fn load(c: u32) -> Tet {
  let v = cells[c];
  let f = vec4f(values[v.x], values[v.y], values[v.z], values[v.w]);
  return Tet(v, f, all(f >= vec4f(MISSING_BELOW)));
}

const BITS: vec4u = vec4u(1u, 2u, 4u, 8u);

fn below_of(f: vec4f, level: f32) -> u32 {
  let b = select(vec4u(0u), BITS, f < vec4f(level));
  return b.x | b.y | b.z | b.w;
}

fn on_of(f: vec4f, level: f32) -> u32 {
  let b = select(vec4u(0u), BITS, f == vec4f(level));
  return b.x | b.y | b.z | b.w;
}

/** Whether `t` has a cut or a face on level `l`: else it draws nothing there (most do). */
fn touches(t: Tet, l: u32) -> bool {
  let level = params.level[l];
  let below = below_of(t.f, level);
  return (below != 0u && below != 15u) || countOneBits(on_of(t.f, level)) == 3u;
}

/** The face of `t` on level `l`: its three vertices sorted and `l`; `w` NO_FACE if none. */
fn face_of(t: Tet, l: u32) -> vec4u {
  let on = on_of(t.f, params.level[l]);
  if (countOneBits(on) != 3u) {
    return vec4u(0u, 0u, 0u, NO_FACE);
  }
  var a: array<u32, 3>;
  var n = 0u;
  for (var k = 0u; k < 4u; k++) {
    if ((on & (1u << k)) != 0u) {
      a[n] = t.v[k];
      n++;
    }
  }
  var a0 = min(a[0], a[1]);
  var a1 = max(a[0], a[1]);
  let a2 = max(a1, a[2]);
  a1 = min(a1, a[2]);
  return vec4u(min(a0, a1), max(a0, a1), a2, l);
}

/** The face of the tetrahedron and level of a table entry's id. */
fn face_of_id(id: u32) -> vec4u {
  return face_of(load((id - 1u) >> 2u), (id - 1u) & 3u);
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
fn iso_faces(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let c = index_of(gid, groups);
  if (c >= params.count) {
    return;
  }
  let t = load(c);
  if (!t.ok) {
    return;
  }
  let mask = params.table - 1u;
  for (var l = 0u; l < params.levels; l++) {
    let key = face_of(t, l);
    if (key.w == NO_FACE) {
      continue;
    }
    let id = 4u * c + l + 1u;
    var slot = hash4(key) & mask;
    var probes = 0u;
    loop {
      if (probes >= params.table) {
        break;
      }
      let r = atomicCompareExchangeWeak(&table[slot], 0u, id);
      if (r.exchanged) {
        break;
      }
      // a weak exchange may fail on a free entry: again
      if (r.old_value == 0u) {
        continue;
      }
      if (all(face_of_id(r.old_value) == key)) {
        atomicMin(&table[slot], id);
        break;
      }
      slot = (slot + 1u) & mask;
      probes++;
    }
  }
}

/**
 * Whether the tetrahedron and level of `id` draw the face `key`: the smallest which has it (one
 * not found, when the table was full, draws it; the caller then extracts again).
 */
fn draws_face(key: vec4u, id: u32) -> bool {
  let mask = params.table - 1u;
  var slot = hash4(key) & mask;
  for (var probe = 0u; probe < params.table; probe++) {
    let entry = atomicLoad(&table[slot]);
    if (entry == 0u) {
      return true;
    }
    if (all(face_of_id(entry) == key)) {
      return entry == id;
    }
    slot = (slot + 1u) & mask;
  }
  return true;
}

fn distinct(a: u32, b: u32, c: u32) -> bool {
  return a != b && b != c && a != c;
}

fn cut_of(t: Tet, l: u32, c: u32) -> Cut {
  var cut: Cut;
  cut.n = 0u;
  cut.keep = 0u;
  cut.face = false;
  cut.fourth = 0u;
  let level = params.level[l];
  let below = below_of(t.f, level);
  let on = on_of(t.f, level);
  let key = face_of(t, l);
  if (key.w != NO_FACE) {
    atomicAdd(&args[5], 1u);
    if (!draws_face(key, 4u * c + l + 1u)) {
      return cut;
    }
    for (var k = 0u; k < 4u; k++) {
      if ((on & (1u << k)) != 0u) {
        cut.e[cut.n] = vec2u(k, k);
        cut.n++;
      } else {
        cut.fourth = k;
      }
    }
    cut.keep = 1u;
    cut.face = true;
    return cut;
  }
  let count = countOneBits(below);
  if (count == 0u || count == 4u) {
    return cut;
  }
  // the vertices below, then above, each in their order
  var order: array<u32, 4>;
  var lo = 0u;
  var hi = count;
  for (var k = 0u; k < 4u; k++) {
    if ((below & (1u << k)) != 0u) {
      order[lo] = k;
      lo++;
    } else {
      order[hi] = k;
      hi++;
    }
  }
  if (count == 2u) {
    cut.e[0] = vec2u(order[0], order[2]);
    cut.e[1] = vec2u(order[0], order[3]);
    cut.e[2] = vec2u(order[1], order[3]);
    cut.e[3] = vec2u(order[1], order[2]);
    cut.n = 4u;
  } else if (count == 1u) {
    for (var k = 0u; k < 3u; k++) {
      cut.e[k] = vec2u(order[0], order[k + 1u]);
    }
    cut.n = 3u;
  } else {
    for (var k = 0u; k < 3u; k++) {
      cut.e[k] = vec2u(order[k], order[3]);
    }
    cut.n = 3u;
  }
  // a point is its vertex above when that is on the level, else a point of its edge
  var ids: array<u32, 4>;
  for (var k = 0u; k < cut.n; k++) {
    let e = cut.e[k];
    ids[k] = select(4u + 4u * e.x + e.y, e.y, (on & (1u << e.y)) != 0u);
  }
  if (distinct(ids[0], ids[1], ids[2])) {
    cut.keep |= 1u;
  }
  if (cut.n == 4u && distinct(ids[0], ids[2], ids[3])) {
    cut.keep |= 2u;
  }
  return cut;
}

/** Writes triangle `t` (when it fits) of `packed` (its level and normal). */
fn emit(t: u32, a: vec3f, b: vec3f, c: vec3f, packed: u32) {
  if (t >= params.capacity) {
    return;
  }
  let o = 3u * t;
  vertices[o] = vec4u(bitcast<vec3u>(a), packed);
  vertices[o + 1u] = vec4u(bitcast<vec3u>(b), packed);
  vertices[o + 2u] = vec4u(bitcast<vec3u>(c), packed);
}

@compute @workgroup_size(256)
fn iso_tets(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let c = index_of(gid, groups);
  if (c >= params.count) {
    return;
  }
  let t = load(c);
  if (!t.ok) {
    return;
  }
  var touched = false;
  for (var l = 0u; l < params.levels; l++) {
    touched = touched || touches(t, l);
  }
  if (!touched) {
    return;
  }
  // the triangles of every level, counted before they are appended
  var cuts: array<Cut, 4>;
  var total = 0u;
  for (var l = 0u; l < params.levels; l++) {
    cuts[l] = cut_of(t, l, c);
    total += countOneBits(cuts[l].keep);
  }
  if (total == 0u) {
    return;
  }
  var out = atomicAdd(&args[4], total);
  var p: array<vec3f, 4>;
  for (var k = 0u; k < 4u; k++) {
    p[k] = position(t.v[k]);
  }
  let f = t.f;
  // the gradient of the field in the tetrahedron, towards the larger values: the normal of its
  // iso-surfaces at every level (the inverse of the edges' matrix times the differences of the
  // values)
  let e1 = p[1] - p[0];
  let e2 = p[2] - p[0];
  let e3 = p[3] - p[0];
  let det = dot(e1, cross(e2, e3));
  let g = sign(det) * ((f[1] - f[0]) * cross(e2, e3) + (f[2] - f[0]) * cross(e3, e1)
    + (f[3] - f[0]) * cross(e1, e2));
  for (var l = 0u; l < params.levels; l++) {
    let cut = cuts[l];
    if (cut.keep == 0u) {
      continue;
    }
    let level = params.level[l];
    let on = on_of(f, level);
    var q: array<vec3f, 4>;
    for (var k = 0u; k < cut.n; k++) {
      let e = cut.e[k];
      if (e.x == e.y || (on & (1u << e.y)) != 0u) {
        q[k] = p[e.y];
      } else {
        let s = (level - f[e.x]) / (f[e.y] - f[e.x]);
        q[k] = p[e.x] + s * (p[e.y] - p[e.x]);
      }
    }
    // where the field grows: from the face to its fourth vertex (away when that is below), or
    // from the mean of the vertices below to the mean of those above
    var dir: vec3f;
    if (cut.face) {
      let centre = (q[0] + q[1] + q[2]) / 3.0;
      dir = (p[cut.fourth] - centre) * sign(f[cut.fourth] - level);
    } else {
      let below = below_of(f, level);
      let count = countOneBits(below);
      var sum_lo = vec3f(0.0);
      var sum_hi = vec3f(0.0);
      for (var k = 0u; k < 4u; k++) {
        if ((below & (1u << k)) != 0u) {
          sum_lo += p[k];
        } else {
          sum_hi += p[k];
        }
      }
      dir = sum_hi / f32(4u - count) - sum_lo / f32(count);
    }
    var n = g;
    if (!(dot(n, n) > 0.0)) {
      n = dir;
    }
    let packed = iso_pack(select(vec3f(0.0), normalize(n), dot(n, n) > 0.0), l);
    var normal: vec3f;
    if (cut.n == 4u) {
      normal = cross(q[2] - q[0], q[3] - q[1]);
    } else {
      normal = cross(q[1] - q[0], q[2] - q[0]);
    }
    let flip = dot(normal, dir) < 0.0;
    if ((cut.keep & 1u) != 0u) {
      if (flip) {
        emit(out, q[0], q[2], q[1], packed);
      } else {
        emit(out, q[0], q[1], q[2], packed);
      }
      out++;
    }
    if ((cut.keep & 2u) != 0u) {
      if (flip) {
        emit(out, q[0], q[3], q[2], packed);
      } else {
        emit(out, q[0], q[2], q[3], packed);
      }
      out++;
    }
  }
}

@compute @workgroup_size(1)
fn finish_iso() {
  let asked = atomicLoad(&args[4]);
  atomicStore(&args[0], 3u * min(asked, params.capacity));
}
