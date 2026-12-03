// A vertex of the iso-surfaces (iso-pass.ts, iso.wgsl), 16 bytes: its position, f32 x, y, z um
// relative to the slicer's centre, then a u32 of its level and normal: the index of its level in
// bits 28 to 31, the unit normal octahedron-encoded in bits 0 to 27 (two 14-bit unsigned
// normalised coordinates, x low). As a vertex buffer: `float32x3` at 0 and `uint32` at 12; as a
// storage buffer: `array<vec4u>`, the position `bitcast<vec3f>(v.xyz)`. The renderer prepends
// these functions to its shader to read the normal and the level.

const ISO_NORMAL_SCALE: f32 = 8191.0;

fn iso_sign_not_zero(v: vec2f) -> vec2f {
  return select(vec2f(-1.0), vec2f(1.0), v >= vec2f(0.0));
}

/** The level index and normal (unit, or zero: as (0, 0, 1)) packed. */
fn iso_pack(normal: vec3f, level: u32) -> u32 {
  let sum = abs(normal.x) + abs(normal.y) + abs(normal.z);
  var e = vec2f(0.0);
  if (sum > 0.0) {
    e = normal.xy / sum;
    if (normal.z < 0.0) {
      e = (1.0 - abs(e.yx)) * iso_sign_not_zero(e);
    }
  }
  let q = vec2u(round(clamp(e, vec2f(-1.0), vec2f(1.0)) * ISO_NORMAL_SCALE + ISO_NORMAL_SCALE));
  return q.x | (q.y << 14u) | (level << 28u);
}

/** The unit normal of a packed vertex. */
fn iso_normal(packed: u32) -> vec3f {
  let q = vec2u(packed & 0x3fffu, (packed >> 14u) & 0x3fffu);
  let e = vec2f(q) / ISO_NORMAL_SCALE - 1.0;
  var v = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    v = vec3f((1.0 - abs(v.yx)) * iso_sign_not_zero(v.xy), v.z);
  }
  return normalize(v);
}

/** The level index of a packed vertex. */
fn iso_level(packed: u32) -> u32 {
  return packed >> 28u;
}
