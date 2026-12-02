// The volume of the 3D view: a field on the tetrahedra resampled at the voxel centres of a regular
// grid over the mesh's box into an r32float 3D texture (volume-pass.ts), by the rules of the
// CPU's reference (resample.ts): a tetrahedron contains a point when its 4 barycentric weights
// are at least -CONTAIN_EPS; a voxel's tetrahedron is the smallest index of those which contain
// its centre; a voxel no tetrahedron contains is MISSING. Nodal values: their linear
// interpolation in the voxel's tetrahedron, MISSING when a vertex's value is missing; cell
// values: the value of the voxel's tetrahedron.
//
// - `own` (one thread per tetrahedron, once per mesh and grid: `VolumeGrid`):
//   `atomicMax(owner[voxel], ~tet)` for each voxel in its box whose centre it contains; the
//   largest `~tet` is the smallest `tet`, and 0 (the buffer as created) stays for none.
// - `clear` (one thread per voxel, once per texture: `VolumePass`): MISSING everywhere.
// - `fill_nodal`, `fill_cells` (one thread per voxel, per field): the voxel's value from its
//   tetrahedron (a gather: each voxel written by its own thread, the same bits every time).
const WORKGROUP: u32 = 256u;
// A value below is missing (slice.wgsl `MISSING_BELOW`); what is stored for one.
const MISSING_BELOW: f32 = -1e37;
const MISSING: f32 = -3e38;
// resample.ts `CONTAIN_EPS`
const CONTAIN_EPS: f32 = 1e-4;

struct Params {
  // the voxel counts, and the tetrahedra
  grid: vec3u,
  count: u32,
  // the box's lowest corner, um relative to the slicer's centre (as `coords`), and the voxels
  lowest: vec3f,
  voxels: u32,
  // a voxel's edges, um
  step: vec3f,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// [V, 3] the vertices, um relative to the slicer's centre (gpu-slice.ts `coords`)
@group(0) @binding(1) var<storage, read> coords: array<f32>;
// [N] the tetrahedra's vertices
@group(0) @binding(2) var<storage, read> cells: array<vec4u>;
// [voxels] ~tet of the voxel's tetrahedron, 0 for none: written by `own`
@group(0) @binding(3) var<storage, read_write> owner: array<atomic<u32>>;
// [V] nodal or [N] cell values, missing ones below MISSING_BELOW (gpu-slice.ts `sliceInputs`)
@group(0) @binding(4) var<storage, read> values: array<f32>;
@group(0) @binding(5) var volume: texture_storage_3d<r32float, write>;
// the same buffer as `owner`, read by the fills
@group(0) @binding(6) var<storage, read> owners: array<u32>;

fn index_of(gid: vec3u, groups: vec3u) -> u32 {
  return gid.x + gid.y * groups.x * WORKGROUP;
}

fn vertex(v: u32) -> vec3f {
  return vec3f(coords[3u * v], coords[3u * v + 1u], coords[3u * v + 2u]);
}

// A tetrahedron's first vertex and the rows of the inverse of its edges from it (b_k = r_k .
// (x - p0) for k = 1, 2, 3); not ok when it is flat.
struct Tet {
  p0: vec3f,
  r1: vec3f,
  r2: vec3f,
  r3: vec3f,
  ok: bool,
}

// The first and last voxel whose centre a tetrahedron spanning [lo, hi] may contain (resample.ts
// `voxelRange`), clamped to the grid.
fn voxel_range(lo: vec3f, hi: vec3f) -> array<vec3i, 2> {
  let slack = 4.0 * CONTAIN_EPS * (hi - lo);
  let first = max(vec3i(ceil((lo - slack - params.lowest) / params.step - 0.5)), vec3i(0));
  let last = min(
    vec3i(floor((hi + slack - params.lowest) / params.step - 0.5)),
    vec3i(params.grid) - 1,
  );
  return array<vec3i, 2>(first, last);
}

fn tet_of(t: u32) -> Tet {
  let c = cells[t];
  let p0 = vertex(c.x);
  let p1 = vertex(c.y);
  let p2 = vertex(c.z);
  let p3 = vertex(c.w);
  let e1 = p1 - p0;
  let e2 = p2 - p0;
  let e3 = p3 - p0;
  let c23 = cross(e2, e3);
  let det = dot(e1, c23);
  var out: Tet;
  out.ok = det != 0.0;
  if (!out.ok) {
    return out;
  }
  out.p0 = p0;
  out.r1 = c23 / det;
  out.r2 = cross(e3, e1) / det;
  out.r3 = cross(e1, e2) / det;
  return out;
}

// The barycentric weights of `voxel`'s centre in `tet`.
fn weights(tet: Tet, voxel: vec3i) -> vec4f {
  let d = params.lowest + (vec3f(voxel) + 0.5) * params.step - tet.p0;
  let b = vec3f(dot(tet.r1, d), dot(tet.r2, d), dot(tet.r3, d));
  return vec4f(1.0 - b.x - b.y - b.z, b);
}

fn voxel_index(voxel: vec3i) -> u32 {
  let v = vec3u(voxel);
  return v.x + params.grid.x * (v.y + params.grid.y * v.z);
}

@compute @workgroup_size(WORKGROUP)
fn own(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let t = index_of(gid, groups);
  if (t >= params.count) {
    return;
  }
  let tet = tet_of(t);
  if (!tet.ok) {
    return;
  }
  let c = cells[t];
  let p = array<vec3f, 4>(vertex(c.x), vertex(c.y), vertex(c.z), vertex(c.w));
  let lo = min(min(p[0], p[1]), min(p[2], p[3]));
  let hi = max(max(p[0], p[1]), max(p[2], p[3]));
  let range = voxel_range(lo, hi);
  for (var k = range[0].z; k <= range[1].z; k++) {
    for (var j = range[0].y; j <= range[1].y; j++) {
      for (var i = range[0].x; i <= range[1].x; i++) {
        let voxel = vec3i(i, j, k);
        let b = weights(tet, voxel);
        if (all(b >= vec4f(-CONTAIN_EPS))) {
          atomicMax(&owner[voxel_index(voxel)], ~t);
        }
      }
    }
  }
}

// The voxel of index `v`.
fn voxel_of(v: u32) -> vec3u {
  let g = params.grid;
  return vec3u(v % g.x, (v / g.x) % g.y, v / (g.x * g.y));
}

@compute @workgroup_size(WORKGROUP)
fn clear(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let v = index_of(gid, groups);
  if (v >= params.voxels) {
    return;
  }
  textureStore(volume, voxel_of(v), vec4f(MISSING, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(WORKGROUP)
fn fill_nodal(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let v = index_of(gid, groups);
  if (v >= params.voxels) {
    return;
  }
  let voxel = voxel_of(v);
  let o = owners[v];
  var value = MISSING;
  if (o != 0u) {
    let t = ~o;
    let c = cells[t];
    let f = vec4f(values[c.x], values[c.y], values[c.z], values[c.w]);
    if (all(f >= vec4f(MISSING_BELOW))) {
      value = dot(weights(tet_of(t), vec3i(voxel)), f);
    }
  }
  textureStore(volume, voxel, vec4f(value, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(WORKGROUP)
fn fill_cells(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let v = index_of(gid, groups);
  if (v >= params.voxels) {
    return;
  }
  let o = owners[v];
  var value = MISSING;
  if (o != 0u) {
    value = values[~o];
  }
  textureStore(volume, voxel_of(v), vec4f(value, 0.0, 0.0, 1.0));
}
