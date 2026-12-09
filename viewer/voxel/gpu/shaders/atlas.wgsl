// Sampling the atlas of bricks (voxel/gpu/atlas.ts), included by every pass of the voxel viewer.
// A page table holds per level a grid of entries, one per brick: its slot in the atlas, NOT_RESIDENT
// (not loaded: a coarser level stands in) or ABSENT (the store holds no data there: NaN). A sample
// walks from the finest level the view wants to the coarsest until a level has the brick.

struct VoxelTable {
  minUm: vec3f,
  voxelUm: f32,
  levels: u32,
  finest: u32,
  slotsX: u32,
  slotsY: u32,
  // per level: its voxels along x, y, z and the offset of its entries in `pages`
  dims: array<vec4u, 12>,
}

@group(1) @binding(0) var atlasTex: texture_3d<f32>;
@group(1) @binding(1) var<storage, read> pages: array<u32>;
@group(1) @binding(2) var<uniform> vtab: VoxelTable;

const BRICK: u32 = 64u;
const NOT_RESIDENT: u32 = 0xFFFFFFFFu;
const ABSENT: u32 = 0xFFFFFFFEu;

// NaN from a runtime value: WGSL refuses a NaN constant
fn nanValue() -> f32 {
  return bitcast<f32>(0x7fc00000u | (vtab.levels & 0u));
}

fn isNan(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

fn slotOrigin(slot: u32) -> vec3i {
  let sx = slot % vtab.slotsX;
  let sy = (slot / vtab.slotsX) % vtab.slotsY;
  let sz = slot / (vtab.slotsX * vtab.slotsY);
  return vec3i(vec3u(sx, sy, sz) * BRICK);
}

fn texel(origin: vec3i, l: vec3i) -> f32 {
  return textureLoad(atlasTex, origin + l, 0).r;
}

// The value at `p` (um) and the level it came from; level -1 where no level holds it (outside the
// grid, or nothing loaded yet), the value NaN where the store holds no data.
fn sampleVoxel(p: vec3f) -> vec2f {
  for (var L = vtab.finest; L < vtab.levels; L++) {
    let d = vtab.dims[L];
    let h = vtab.voxelUm * f32(1u << L);
    let q = (p - vtab.minUm) / h - vec3f(0.5);
    let extent = vec3f(d.xyz);
    if (any(q < vec3f(-0.5)) || any(q >= extent - vec3f(0.5))) {
      return vec2f(nanValue(), -1.0);
    }
    let iv = clamp(vec3i(floor(q + vec3f(0.5))), vec3i(0), vec3i(d.xyz) - vec3i(1));
    let b = vec3u(iv) / BRICK;
    let nb = (d.xyz + vec3u(BRICK - 1u)) / BRICK;
    let entry = pages[d.w + b.x + nb.x * (b.y + nb.y * b.z)];
    if (entry == ABSENT) {
      return vec2f(nanValue(), f32(L));
    }
    if (entry == NOT_RESIDENT) {
      continue;
    }
    let origin = slotOrigin(entry);
    let first = vec3i(b * BRICK);
    // the last voxel of this brick within the level
    let lastLocal = min(vec3i(i32(BRICK) - 1), vec3i(d.xyz) - first - vec3i(1));
    let nearest = texel(origin, iv - first);
    let local = q - vec3f(first);
    let fl = floor(local);
    let l0 = clamp(vec3i(fl), vec3i(0), lastLocal);
    let l1 = clamp(vec3i(fl) + vec3i(1), vec3i(0), lastLocal);
    // at a brick's border the neighbour lies in another brick: the nearest voxel instead
    if (any(vec3i(fl) < vec3i(0)) || any(vec3i(fl) + vec3i(1) > lastLocal)) {
      return vec2f(nearest, f32(L));
    }
    let f = local - fl;
    let c000 = texel(origin, vec3i(l0.x, l0.y, l0.z));
    let c100 = texel(origin, vec3i(l1.x, l0.y, l0.z));
    let c010 = texel(origin, vec3i(l0.x, l1.y, l0.z));
    let c110 = texel(origin, vec3i(l1.x, l1.y, l0.z));
    let c001 = texel(origin, vec3i(l0.x, l0.y, l1.z));
    let c101 = texel(origin, vec3i(l1.x, l0.y, l1.z));
    let c011 = texel(origin, vec3i(l0.x, l1.y, l1.z));
    let c111 = texel(origin, vec3i(l1.x, l1.y, l1.z));
    if (isNan(c000) || isNan(c100) || isNan(c010) || isNan(c110) || isNan(c001) || isNan(c101) ||
        isNan(c011) || isNan(c111)) {
      return vec2f(nearest, f32(L));
    }
    let x00 = mix(c000, c100, f.x);
    let x10 = mix(c010, c110, f.x);
    let x01 = mix(c001, c101, f.x);
    let x11 = mix(c011, c111, f.x);
    let v = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
    return vec2f(v, f32(L));
  }
  return vec2f(nanValue(), -1.0);
}
