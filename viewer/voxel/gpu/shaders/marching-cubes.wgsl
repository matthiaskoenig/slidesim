// Marching cubes over the bricks of one level of a page table (atlas.wgsl, prepended): a thread per
// cell of eight voxel centres, the cells whose low corner lies in a brick of `bricks`, its corners
// read across brick borders (voxelAt). A cell with a NaN corner (no tissue) makes nothing. Each
// level's triangles are appended to `vertices` (x, y, z in um, the level's index) through the
// vertex count of an indirect draw, whole triangles while the buffer has room (its capacity a
// multiple of 3, so every vertex below it is this build's); `finish` keeps the count made in
// `draw[4]` and caps the drawn count at the capacity.

struct Build {
  level: u32,
  count: u32,
  capacity: u32,
  bricks: u32,
  values: vec4f,
}

@group(0) @binding(0) var<uniform> build: Build;
@group(0) @binding(1) var<storage, read> brickList: array<vec4u>;
@group(0) @binding(2) var<storage, read> cases: array<i32>;
@group(0) @binding(3) var<storage, read_write> vertices: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> draw: array<atomic<u32>, 8>;

const CASE_ENTRIES: u32 = 16u;

// the corners of the cube's edges (marching.ts CUBE_EDGES): x edges, then y, then z
const EDGE_A = array<u32, 12>(0u, 2u, 4u, 6u, 0u, 1u, 4u, 5u, 0u, 1u, 2u, 3u);
const EDGE_B = array<u32, 12>(1u, 3u, 5u, 7u, 2u, 3u, 6u, 7u, 4u, 5u, 6u, 7u);

fn cornerOffset(c: u32) -> vec3i {
  return vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
}

@compute @workgroup_size(4, 4, 4)
fn march(@builtin(global_invocation_id) gid: vec3u) {
  let brick = gid.z / BRICK;
  if (brick >= build.bricks) {
    return;
  }
  let local = vec3u(gid.x, gid.y, gid.z % BRICK);
  let iv = vec3i(brickList[brick].xyz * BRICK + local);
  let d = vec3i(vtab.dims[build.level].xyz);
  if (any(iv + vec3i(1) >= d)) {
    return;
  }
  var c: array<f32, 8>;
  for (var k = 0u; k < 8u; k++) {
    c[k] = voxelAt(build.level, iv + cornerOffset(k));
    if (isNan(c[k])) {
      return;
    }
  }
  let h = vtab.voxelUm * f32(1u << build.level);
  let origin = vtab.minUm + (vec3f(iv) + vec3f(0.5)) * h;
  for (var li = 0u; li < min(build.count, 4u); li++) {
    let level = build.values[li];
    var index = 0u;
    for (var k = 0u; k < 8u; k++) {
      if (c[k] > level) {
        index |= 1u << k;
      }
    }
    if (index == 0u || index == 255u) {
      continue;
    }
    var n = 0u;
    while (n < CASE_ENTRIES && cases[index * CASE_ENTRIES + n] >= 0) {
      n++;
    }
    let base = atomicAdd(&draw[0], n);
    for (var t = 0u; t < n && base + (t / 3u) * 3u + 3u <= build.capacity; t++) {
      let e = u32(cases[index * CASE_ENTRIES + t]);
      let a = EDGE_A[e];
      let b = EDGE_B[e];
      let s = clamp((level - c[a]) / (c[b] - c[a]), 0.0, 1.0);
      let p = mix(vec3f(cornerOffset(a)), vec3f(cornerOffset(b)), s);
      vertices[base + t] = vec4f(origin + p * h, f32(li));
    }
  }
}

// The vertices made kept in `draw[4]`, the count drawn capped at the buffer's capacity.
@compute @workgroup_size(1)
fn finish() {
  let n = atomicLoad(&draw[0]);
  atomicStore(&draw[4], n);
  atomicStore(&draw[0], min(n, build.capacity));
}
