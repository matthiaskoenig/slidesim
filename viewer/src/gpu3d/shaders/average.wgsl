// The cell values of a tetrahedral mesh averaged to its vertices on the GPU (average-pass.ts), as
// the CPU's reference (average.ts): one invocation per vertex gathers the tetrahedra around it
// (`offsets` and `tets`, the vertex's tetrahedra made once per mesh), each weighted by its volume
// (`volumes`, once per mesh). Missing cells (below `MISSING_BELOW`, as the slicer uploads them)
// are skipped; a vertex of missing cells only is missing (`MISSING`, as the slicer's); one whose
// cells all have no volume takes their plain mean. The nodal values come out as the slicer
// takes them: the iso-surfaces and the volume read them.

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

@compute @workgroup_size(256)
fn average_cells(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(num_workgroups) groups: vec3u,
) {
  let v = gid.x + gid.y * groups.x * WORKGROUP;
  if (v >= params.vertices) {
    return;
  }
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
    nodal[v] = sum / weight;
  } else if (count > 0u) {
    nodal[v] = plain / f32(count);
  } else {
    nodal[v] = MISSING;
  }
}
