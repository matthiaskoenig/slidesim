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

// The value of voxel `iv` of level `L` from its brick wherever it lies; NaN where its brick is not
// resident or absent (a neighbour across a brick border).
fn voxelAt(L: u32, iv: vec3i) -> f32 {
  let d = vtab.dims[L];
  let c = clamp(iv, vec3i(0), vec3i(d.xyz) - vec3i(1));
  let b = vec3u(c) / BRICK;
  let nb = (d.xyz + vec3u(BRICK - 1u)) / BRICK;
  let entry = pages[d.w + b.x + nb.x * (b.y + nb.y * b.z)];
  if (entry == ABSENT || entry == NOT_RESIDENT) {
    return nanValue();
  }
  return texel(slotOrigin(entry), c - vec3i(b * BRICK));
}

// The value at `p` (um) and the level it came from; level -1 where no level holds it (outside the
// grid, or nothing loaded yet), the value NaN where the store holds no data. Trilinear between the
// eight voxel centres around `p`, across brick borders; the nearest voxel where a neighbour has no
// value.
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
    let nearest = texel(origin, iv - first);
    let fl = floor(q);
    let f = q - fl;
    let l0 = vec3i(fl);
    let l1 = l0 + vec3i(1);
    // the eight voxels in this brick when they all lie in it, else each from its own brick
    let lastLocal = min(vec3i(i32(BRICK) - 1), vec3i(d.xyz) - first - vec3i(1));
    let inside = all(l0 - first >= vec3i(0)) && all(l1 - first <= lastLocal);
    var c: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) {
      let o = vec3i(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
      let v = l0 + o;
      if (inside) {
        c[k] = texel(origin, v - first);
      } else {
        c[k] = voxelAt(L, v);
      }
    }
    for (var k = 0u; k < 8u; k++) {
      if (isNan(c[k])) {
        return vec2f(nearest, f32(L));
      }
    }
    let x00 = mix(c[0], c[1], f.x);
    let x10 = mix(c[2], c[3], f.x);
    let x01 = mix(c[4], c[5], f.x);
    let x11 = mix(c[6], c[7], f.x);
    let v = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
    return vec2f(v, f32(L));
  }
  return vec2f(nanValue(), -1.0);
}
