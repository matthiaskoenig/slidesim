// The cell values of a tetrahedral mesh averaged to its vertices on the GPU (average-pass.ts), as
// the CPU's reference (average.ts): one invocation per vertex gathers the tetrahedra around it
// (`offsets` and `tets`, the vertex's tetrahedra made once per mesh), each weighted by its volume
// (`volumes`, once per mesh). Missing cells (below `MISSING_BELOW`, as the slicer uploads them)
// are skipped; a vertex of missing cells only is missing (`MISSING`, as the slicer's); one whose
// cells all have no volume takes their plain mean. The nodal values come out as the slicer
// takes them: the iso-surfaces and the volume read them. Their span (the lowest and highest of
// the vertices not missing) comes out in `span` as keys which order as the values do
// (`order_key`), the lowest of each workgroup's first, then one atomic per workgroup; `span` is
// `[0xffffffff, 0]` before the dispatch.

struct AverageParams {
  vertices: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

const MISSING_BELOW: f32 = -1e37;
// gpu-slice.ts `MISSING`
const MISSING: f32 = -3e38;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> params: AverageParams;
// [V + 1] the first entry of each vertex's tetrahedra in `tets`
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
// [4 N] the tetrahedra of each vertex
@group(0) @binding(2) var<storage, read> tets: array<u32>;
// [N] the volume of each tetrahedron, um^3
@group(0) @binding(3) var<storage, read> volumes: array<f32>;
// [N] the cell values
@group(0) @binding(4) var<storage, read> cells: array<f32>;
// [V] the nodal values
@group(0) @binding(5) var<storage, read_write> nodal: array<f32>;
// the keys of the lowest and the highest nodal value not missing
@group(0) @binding(6) var<storage, read_write> span: array<atomic<u32>, 2>;

var<workgroup> group_lo: atomic<u32>;
var<workgroup> group_hi: atomic<u32>;

// A u32 which orders as the f32 `x` does: the sign bit flipped for a positive x, all bits for a
// negative one (average-pass.ts `fromKey` undoes it).
fn order_key(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

@compute @workgroup_size(256)
fn average_cells(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) local: u32,
  @builtin(num_workgroups) groups: vec3u,
) {
  if (local == 0u) {
    atomicStore(&group_lo, 0xffffffffu);
    atomicStore(&group_hi, 0u);
  }
  workgroupBarrier();
  let v = gid.x + gid.y * groups.x * WORKGROUP;
  if (v < params.vertices) {
    let value = average_at(v);
    nodal[v] = value;
    if (value > MISSING_BELOW) {
      let key = order_key(value);
      atomicMin(&group_lo, key);
      atomicMax(&group_hi, key);
    }
  }
  workgroupBarrier();
  if (local == 0u) {
    let lo = atomicLoad(&group_lo);
    if (lo != 0xffffffffu) {
      atomicMin(&span[0], lo);
      atomicMax(&span[1], atomicLoad(&group_hi));
    }
  }
}

// The average at vertex `v` of the cells around it (`MISSING` without any).
fn average_at(v: u32) -> f32 {
  var sum = 0.0;
  var weight = 0.0;
  var plain = 0.0;
  var count = 0u;
  for (var e = offsets[v]; e < offsets[v + 1u]; e++) {
    let c = tets[e];
    let value = cells[c];
    if (value < MISSING_BELOW) {
      continue;
    }
    let w = volumes[c];
    sum += w * value;
    weight += w;
    plain += value;
    count++;
  }
  if (weight > 0.0) {
    return sum / weight;
  }
  if (count > 0u) {
    return plain / f32(count);
  }
  return MISSING;
}
