// The vessel trees of the 3D view (gpu3d/tubes.ts): a tube per segment, the round cone of its two
// ends (a ball of the radius of each end and the cone tangent to both: a capsule where the radii
// are the same, tapered where they differ; the balls join a segment to the next). Each is drawn
// as an impostor: a quad which covers it as seen (in the plane of its axis which faces the eye,
// widened for the perspective), or, seen end-on or from near it, the box around it (12 triangles,
// its far faces, so that an eye inside it still sees it) is rasterised, and a pixel casts a ray
// from the eye through its centre and intersects the round cone exactly (I. Quilez's
// intersector), so that the outline is round at any zoom, and the depth written is that of the
// tube itself. It is shaded once per pixel, not once per sample: where the outline may cross the
// pixel (`fs`: the distance of its ray from the tube, cut as it is, within `EDGE_PX` pixels by
// its screen derivatives, or the pixels of its quad seeing different things) each of the 4
// samples casts its own ray, and the samples whose ray sees the tube are the fragment's sample
// mask, so that the outline is as smooth as multisampled; the pixel's colour and depth are those
// of its centre's ray (of its first sample's that sees the tube, where the centre's does not).
//
// The tube is cut by the mesh's box and by the clip plane: the part of the ray kept is the
// interval within the box and on the side the clip keeps; a round cone is convex, so what the ray
// sees of it is the larger of where it enters it and where the kept interval starts, while that is
// before it leaves either. Where the kept interval starts within the tube, the ray meets the cut:
// the tube's cross-section on the plane (a cap), facing the eye, lit by the plane's normal. A cap
// is brought towards the eye by `lift` um along its ray, so that it wins over the face of the
// tissue in the same plane (the cut face, the box's faces); `caps_only` draws the caps on the clip
// plane alone (again, over the cut face drawn after the tubes). The depth of a cap is that of its
// plane (the clip's, or the box's face), the nearest under the pixel's centre and its 4 samples
// (`pixel_depth`), whichever tube it is of, so that two caps which overlap (where their segments
// join) have the same depth and a see-through one is blended once.
//
// Lit as the surface (surface.wgsl): Lambert on the normal towards the camera's light, plus the
// ambient; coloured along it by its bands where it has some (`bands`: the voxel viewer's lumen
// concentrations, mixed linearly between two), else by its tree (`colours`); premultiplied at
// `opacity`. The trees shown are the bits of `trees`: another tree's box is a point, no fragments.
//
// `vs_pick` and `fs_pick` draw a pick, as surface.wgsl does (renderer3d.ts): the depth of the
// tube's point at the picked pixel (where it is, not where it is lifted to) and the id
// `PICKED_VESSEL` plus the segment's index in the result's trees, negated on a cap (tubes.ts
// `seenVessel`).
//
// The positions are relative to the mesh's centre in f32 (um); a ray is traced from a point just
// before the tube's bounding sphere, so that its numbers are of the tube's size, not the eye's
// distance.

struct Uniforms {
  view_proj: mat4x4f,
  // the eye, and the opacity of the tubes
  eye: vec3f,
  opacity: f32,
  // the unit vector towards the camera (the direction the light comes from), the ambient light
  to_eye: vec3f,
  ambient: f32,
  // the mesh's box, and the diffuse light of a face facing the camera
  box_lo: vec3f,
  diffuse: f32,
  box_hi: vec3f,
  // the clip: x[axis] - position on the side `side` is removed (1: above, -1: below, 0: no clip)
  clip_axis: u32,
  clip_position: f32,
  clip_side: f32,
  // the trees shown, bit k for tree k
  trees: u32,
  // 0: all; 1: the caps on the clip plane only; 2: all but those (drawn again over the cut face)
  caps_only: u32,
  // how far a cap is brought towards the eye, um
  lift: f32,
  // 1: every tube as its box, no quads (for the tests: the quads must cover what the boxes do)
  boxes: u32,
  // the frame's size in device px, and clip to world (`view_proj` inverted)
  viewport: vec2f,
  inv_view_proj: mat4x4f,
}

struct Tube {
  a: vec3f,
  ra: f32,
  b: vec3f,
  rb: f32,
  tree: u32,
  // the segment's index in the result's trees
  segment: u32,
  // its bands of colour (`bands`): the first, and how many (none: the colour of its tree)
  band_first: u32,
  band_count: u32,
}

// a colour along a tube: RGBA8 sRGB (red the low byte), at `at` along it (0 its start, 1 its end)
struct Band {
  at: f32,
  colour: u32,
}

struct Pick {
  // the picked pixel's centre in NDC, and the canvas in px
  centre: vec2f,
  scale: vec2f,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> tubes: array<Tube>;
// the colour of each tree, sRGB 0 to 1
@group(0) @binding(2) var<uniform> colours: array<vec4f, 32>;
@group(0) @binding(3) var<storage, read> bands: array<Band>;
@group(1) @binding(0) var<uniform> pick: Pick;

// renderer3d.ts `PICKED.vessel`: the id of a tube, plus its segment
const PICKED_VESSEL: f32 = 5.0;

// The corners of the box's 12 triangles, counterclockwise seen from outside: corner bits x (1),
// y (2) and z (4) of the tube's frame (`frame`).
const CORNERS = array<u32, 36>(
  0u, 4u, 6u, 0u, 6u, 2u,
  1u, 3u, 7u, 1u, 7u, 5u,
  0u, 1u, 5u, 0u, 5u, 4u,
  2u, 6u, 7u, 2u, 7u, 3u,
  0u, 2u, 3u, 0u, 3u, 1u,
  4u, 5u, 7u, 4u, 7u, 6u,
);

// The quad's two triangles, clockwise seen from the eye (as the box's far faces are): x the end
// (-1 the start, 1 the end), y the side.
const QUAD = array<vec2f, 6>(
  vec2f(-1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0),
  vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(1.0, -1.0),
);
// The quad for a tube whose axis is at most this cosine to the line of sight to its middle, and
// whose axis is farther from the eye than this many of its radii; else the box. Its margin.
const QUAD_SLOPE: f32 = 0.8;
// the sine of the axis's angle to the line of sight at either end below which the box is drawn
const QUAD_END_SLOPE: f32 = 0.3;
const QUAD_DISTANCE: f32 = 4.0;
const QUAD_MARGIN: f32 = 1.1;

struct Varyings {
  @builtin(position) position: vec4f,
  // the point of the box at the pixel's centre (a sample's: by its screen derivatives)
  @location(0) world: vec3f,
  @location(1) @interpolate(flat) tube: u32,
  // what may cut the tube: bit 0 the box, bit 1 the clip plane (else its ray need not look)
  @location(2) @interpolate(flat) cuts: u32,
}

fn vary(i: u32, k: u32) -> Varyings {
  let t = tubes[k];
  var out: Varyings;
  out.tube = k;
  let r = max(t.ra, t.rb);
  var off = ((u.trees >> t.tree) & 1u) == 0u;
  if (u.caps_only == 1u) {
    // the caps on the clip plane: of the tubes which reach across it only
    let a = u.clip_axis;
    off = off || u.clip_side == 0.0 || min(t.a[a], t.b[a]) - r > u.clip_position ||
      max(t.a[a], t.b[a]) + r < u.clip_position;
  }
  // the tube's box against the mesh's and the clip's: what may cut it; all of it removed: none
  let lo = min(t.a, t.b) - vec3f(r);
  let hi = max(t.a, t.b) + vec3f(r);
  if (any(lo < u.box_lo) || any(hi > u.box_hi)) {
    out.cuts |= 1u;
  }
  if (u.clip_side != 0.0) {
    let a = u.clip_axis;
    let near_side = select(hi[a], lo[a], u.clip_side < 0.0);
    let far_side = select(lo[a], hi[a], u.clip_side < 0.0);
    // (x - position) side > 0 is removed: all of it, or some
    off = off || (far_side - u.clip_position) * u.clip_side > 0.0;
    if ((near_side - u.clip_position) * u.clip_side > 0.0) {
      out.cuts |= 2u;
    }
  }
  if (off) {
    // a tree not shown, no cap, or all of it removed: a point, no fragments
    out.position = vec4f(2.0, 2.0, 2.0, 1.0);
    return out;
  }
  let axis = t.b - t.a;
  let length_ = length(axis);
  // a right-handed frame (x, y, e) along the tube
  var e = vec3f(0.0, 0.0, 1.0);
  if (length_ > 0.0) {
    e = axis / length_;
  }
  let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(e.x) > 0.9);
  let x = normalize(cross(e, helper));
  let y = cross(e, x);
  // the quad: where the eye sees the tube from aside and not from near it
  let toward = 0.5 * (t.a + t.b) - u.eye;
  let along_eye = abs(dot(e, normalize(toward)));
  // the nearest point of the axis to the eye, and the eye's distance from it
  let s = clamp(dot(u.eye - t.a, e), 0.0, length_);
  let near = length(t.a + e * s - u.eye);
  // the sine of the axis's angle to the line of sight at either end: an end seen end-on, the box
  let slope_a = length(cross(e, normalize(t.a - u.eye)));
  let slope_b = length(cross(e, normalize(t.b - u.eye)));
  let aside = along_eye < QUAD_SLOPE && min(slope_a, slope_b) >= QUAD_END_SLOPE;
  if (u.boxes == 0u && length_ > 0.0 && aside && near > QUAD_DISTANCE * r) {
    if (i >= 6u) {
      out.position = vec4f(2.0, 2.0, 2.0, 1.0);
      return out;
    }
    // widened for the perspective (a ball of r at the distance d spans asin(r / d)), and along
    // the axis for its slope to the line of sight at either end
    let k = QUAD_MARGIN / sqrt(1.0 - (r / near) * (r / near));
    let n = normalize(cross(e, toward));
    let q = QUAD[i];
    let end = select(t.a - e * (r * k / slope_a), t.b + e * (r * k / slope_b), q.x > 0.0);
    let p = end + n * (q.y * r * k);
    out.world = p;
    out.position = u.view_proj * vec4f(p, 1.0);
    return out;
  }
  let c = CORNERS[i];
  let side = vec2f(f32(c & 1u), f32((c >> 1u) & 1u)) * 2.0 - 1.0;
  let along = select(-t.ra, length_ + t.rb, (c & 4u) != 0u);
  let p = t.a + (x * side.x + y * side.y) * r + e * along;
  out.world = p;
  out.position = u.view_proj * vec4f(p, 1.0);
  return out;
}

// The depth of a corner within the depth range: the box may reach past the near and far planes,
// which enclose the mesh's box (the tube is cut by it); the depth written is the tube's own.
fn kept_in_depth(position: vec4f) -> vec4f {
  if (position.w <= 0.0) {
    return position;
  }
  return vec4f(position.xy, clamp(position.z, 0.0, position.w), position.w);
}

@vertex
fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> Varyings {
  var out = vary(i, k);
  out.position = kept_in_depth(out.position);
  return out;
}

// the clip position of the picks' target for `position` of the canvas (surface.wgsl `picked`)
@vertex
fn vs_pick(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> Varyings {
  var out = vary(i, k);
  let xy = (out.position.xy - pick.centre * out.position.w) * pick.scale;
  out.position = kept_in_depth(vec4f(xy, out.position.zw));
  return out;
}

// Where the ray from `ro` along the unit `rd` enters the ball of `c` and `r`: x the distance,
// yzw the outward normal there; x < -1e29: missed.
fn ball(ro: vec3f, rd: vec3f, c: vec3f, r: f32) -> vec4f {
  let oc = ro - c;
  let b = dot(oc, rd);
  let h = b * b - dot(oc, oc) + r * r;
  if (h < 0.0) {
    return vec4f(-1e30);
  }
  let t = -b - sqrt(h);
  return vec4f(t, (oc + t * rd) / r);
}

// Where the ray from `ro` along the unit `rd` enters the round cone of the balls (`pa`, `ra`) and
// (`pb`, `rb`): x the distance, yzw the outward normal there; x < -1e29: missed.
// https://iquilezles.org/articles/intersectors (the rounded cone)
fn round_cone(ro: vec3f, rd: vec3f, pa: vec3f, pb: vec3f, ra: f32, rb: f32) -> vec4f {
  let ba = pb - pa;
  let oa = ro - pa;
  let ob = ro - pb;
  let rr = ra - rb;
  let m0 = dot(ba, ba);
  let d2 = m0 - rr * rr;
  if (d2 <= 0.0) {
    // one ball holds the other: it is the shape
    return select(ball(ro, rd, pb, rb), ball(ro, rd, pa, ra), ra >= rb);
  }
  let m1 = dot(ba, oa);
  let m2 = dot(ba, rd);
  let m3 = dot(rd, oa);
  let m5 = dot(oa, oa);
  let m6 = dot(ob, rd);
  let m7 = dot(ob, ob);
  // the body
  let k2 = d2 - m2 * m2;
  let k1 = d2 * m3 - m1 * m2 + m2 * rr * ra;
  let k0 = d2 * m5 - m1 * m1 + m1 * rr * ra * 2.0 - m0 * ra * ra;
  let h = k1 * k1 - k0 * k2;
  if (h < 0.0) {
    return vec4f(-1e30);
  }
  let t = (-sqrt(h) - k1) / k2;
  let y = m1 - ra * rr + t * m2;
  if (y > 0.0 && y < d2) {
    return vec4f(t, normalize(d2 * (oa + t * rd) - ba * y));
  }
  // the balls
  let h1 = m3 * m3 - m5 + ra * ra;
  let h2 = m6 * m6 - m7 + rb * rb;
  if (max(h1, h2) < 0.0) {
    return vec4f(-1e30);
  }
  var hit = vec4f(1e30);
  if (h1 > 0.0) {
    let ta = -m3 - sqrt(h1);
    hit = vec4f(ta, (oa + ta * rd) / ra);
  }
  if (h2 > 0.0) {
    let tb = -m6 - sqrt(h2);
    if (tb < hit.x) {
      hit = vec4f(tb, (ob + tb * rd) / rb);
    }
  }
  return hit;
}

struct Hit {
  // the point seen, relative to the mesh's centre, and where its cap is drawn (lifted)
  point: vec3f,
  drawn: vec3f,
  normal: vec3f,
  // 0: the tube's side; 1: its cap on the clip plane; 2: its cap on a face of the box
  cap: u32,
  // false: the ray misses what is kept of the tube
  seen: bool,
}

const MISSED: f32 = -1e29;

// What the ray of the eye through `world` sees of tube `k`, which `cuts` may cut (`Varyings`).
fn trace(world: vec3f, k: u32, cuts: u32) -> Hit {
  var out = Hit(vec3f(0.0), vec3f(0.0), vec3f(0.0), 0u, false);
  let t = tubes[k];
  let rd = normalize(world - u.eye);
  // the ray from just before the tube's bounding sphere (or the eye, within it)
  let bound = 0.5 * length(t.b - t.a) + 2.0 * max(t.ra, t.rb);
  let tm = dot(0.5 * (t.a + t.b) - u.eye, rd);
  let t0 = max(tm - bound, 0.0);
  let ro = u.eye + rd * t0;
  let far = tm + bound - t0;
  let pa = t.a - ro;
  let pb = t.b - ro;
  let entry = round_cone(vec3f(0.0), rd, pa, pb, t.ra, t.rb);
  if (entry.x < MISSED) {
    return out;
  }
  // the part of the ray kept: from the eye, within the box, on the side the clip keeps
  var lo = -t0;
  var lo_cap = 0u;
  var lo_normal = vec3f(0.0);
  var hi = far;
  for (var a = 0u; a < select(0u, 3u, (cuts & 1u) != 0u); a++) {
    let below = u.box_lo[a] - ro[a];
    let above = u.box_hi[a] - ro[a];
    if (abs(rd[a]) < 1e-12) {
      if (below > 0.0 || above < 0.0) {
        return out;
      }
    } else {
      let ta = below / rd[a];
      let tb = above / rd[a];
      let near = min(ta, tb);
      hi = min(hi, max(ta, tb));
      if (near > lo) {
        lo = near;
        lo_cap = 2u;
        var n = vec3f(0.0);
        n[a] = -sign(rd[a]);
        lo_normal = n;
      }
    }
  }
  if ((cuts & 2u) != 0u) {
    let a = u.clip_axis;
    let rate = rd[a] * u.clip_side;
    let at = (ro[a] - u.clip_position) * u.clip_side;
    if (abs(rate) < 1e-12) {
      if (at > 0.0) {
        return out;
      }
    } else {
      let cross = -at / rate;
      if (rate > 0.0) {
        hi = min(hi, cross);
      } else if (cross > lo) {
        lo = cross;
        lo_cap = 1u;
        var n = vec3f(0.0);
        n[a] = u.clip_side;
        lo_normal = n;
      }
    }
  }
  var at = entry.x;
  out.normal = entry.yzw;
  if (at < lo) {
    // the eye within the tube: not drawn from inside
    if (lo_cap == 0u) {
      return out;
    }
    // the cut within the tube: before the ray leaves it (the entry of the ray coming back from
    // beyond it)
    let back = round_cone(rd * far, -rd, pa, pb, t.ra, t.rb);
    if (lo > far - back.x) {
      return out;
    }
    at = lo;
    out.cap = lo_cap;
    out.normal = lo_normal;
  }
  if (at > hi) {
    return out;
  }
  out.seen = true;
  out.point = ro + rd * at;
  out.drawn = out.point;
  if (out.cap != 0u) {
    out.drawn = ro + rd * (at - u.lift);
  }
  return out;
}

fn depth_of(p: vec3f) -> f32 {
  let clip = u.view_proj * vec4f(p, 1.0);
  return clamp(clip.z / clip.w, 0.0, 1.0);
}

// The depth drawn of `hit` at the canvas position `position`: a cap on the clip plane at the
// plane's (lifted) under the position, the same for every tube; else where the hit is drawn.
fn drawn_depth(hit: Hit, position: vec4f) -> f32 {
  if (hit.cap != 1u) {
    return depth_of(hit.drawn);
  }
  return plane_depth(position.xy, u.clip_axis, u.clip_position);
}

// The depth of the plane x[axis] = `at` under the canvas position `xy` (device px), brought
// towards the eye by `lift`: of the screen and the uniforms alone, the same for every tube
fn plane_depth(xy: vec2f, axis: u32, at: f32) -> f32 {
  let ndc = vec2f(xy.x / u.viewport.x * 2.0 - 1.0, 1.0 - xy.y / u.viewport.y * 2.0);
  let near = u.inv_view_proj * vec4f(ndc, 0.0, 1.0);
  let far = u.inv_view_proj * vec4f(ndc, 1.0, 1.0);
  let a = near.xyz / near.w;
  let b = far.xyz / far.w;
  let q = a + (b - a) * ((at - a[axis]) / (b[axis] - a[axis]));
  return depth_of(q - normalize(b - a) * u.lift);
}

// what the ray through `world` shows of the fragment's tube, or none (`caps_only`: the caps on the
// clip plane only)
fn shown_at(world: vec3f, in: Varyings) -> Hit {
  var hit = trace(world, in.tube, in.cuts);
  if ((u.caps_only == 1u && hit.cap != 1u) || (u.caps_only == 2u && hit.cap == 1u)) {
    hit.seen = false;
  }
  return hit;
}

// what the ray through the pixel's centre shows
fn shown(in: Varyings) -> Hit {
  return shown_at(in.world, in);
}

// Quilez's distance of `p` from the round cone of `a`, `b` and the radii `ra`, `rb` (negative
// inside)
fn round_cone_distance(p: vec3f, a: vec3f, b: vec3f, ra: f32, rb: f32) -> f32 {
  let ba = b - a;
  let l2 = dot(ba, ba);
  let rr = ra - rb;
  let a2 = l2 - rr * rr;
  let il2 = 1.0 / l2;
  let pa = p - a;
  let y = dot(pa, ba);
  let z = y - l2;
  let w = pa * l2 - ba * y;
  let x2 = dot(w, w);
  let y2 = y * y * l2;
  let z2 = z * z * l2;
  let k = sign(rr) * rr * rr * x2;
  if (sign(z) * a2 * z2 > k) {
    return sqrt(x2 + z2) * il2 - rb;
  }
  if (sign(y) * a2 * y2 < k) {
    return sqrt(x2 + y2) * il2 - ra;
  }
  return (sqrt(x2 * a2 * il2) + y * rr) * il2 - ra;
}

// About how far (um, negative inside) the ray of the eye through `world` passes from what is kept
// of tube `k`, which `cuts` may cut: the distance from the tube at the ray's point nearest to its
// axis, moved along the ray onto the clip plane where that point is on the side the clip removes,
// and from the box and the clip there. Only where the outline may cross a pixel is told by it, by
// its screen derivatives (`fs`); where it is off, the pixels of a quad which see different things
// tell it too.
fn outline_distance(world: vec3f, k: u32, cuts: u32) -> f32 {
  let t = tubes[k];
  let rd = normalize(world - u.eye);
  // relative to the ray's point nearest to the tube's middle, so that the numbers are of the
  // tube's size
  let tm = dot(0.5 * (t.a + t.b) - u.eye, rd);
  let base = u.eye + rd * tm;
  let pa = t.a - base;
  let pb = t.b - base;
  let ba = pb - pa;
  let b = dot(rd, ba);
  let c = dot(ba, ba);
  let d = dot(rd, pa);
  let e = dot(ba, pa);
  let denominator = c - b * b;
  let along = select(0.5, clamp((b * d - e) / denominator, 0.0, 1.0), denominator > 1e-6 * c);
  var at = max(d + b * along, -tm);
  var outside = -1e30;
  if ((cuts & 2u) != 0u) {
    let a = u.clip_axis;
    let rate = rd[a] * u.clip_side;
    let removed = (base[a] + rd[a] * at - u.clip_position) * u.clip_side;
    if (removed > 0.0 && rate < 0.0) {
      at = max(at - removed / rate, -tm);
    }
    outside = (base[a] + rd[a] * at - u.clip_position) * u.clip_side;
  }
  let p = rd * at;
  if ((cuts & 1u) != 0u) {
    let q = base + p;
    let box = max(u.box_lo - q, q - u.box_hi);
    outside = max(outside, max(box.x, max(box.y, box.z)));
  }
  return max(round_cone_distance(p, pa, pb, t.ra, t.rb), outside);
}

// The depth of the pixel at `position` of `hit`, which every sample of its mask takes: where the
// hit is drawn; a cap's the nearest of its plane's (lifted) under the pixel's centre and its 4
// samples, so that it is in front of a face in the same plane (the tissue's on the box or the cut,
// whose depth is that of each sample) at every sample however steeply the plane is seen. It is of
// the screen position and the plane alone (the clip's, or the box's face), not of the tube: two
// caps which overlap (where segments join) have the same depth, which the caps' redraw tells
// (`not-equal`), so that a see-through one is blended once.
fn pixel_depth(hit: Hit, position: vec4f) -> f32 {
  if (hit.cap == 0u) {
    return depth_of(hit.drawn);
  }
  var axis = u.clip_axis;
  var at = u.clip_position;
  if (hit.cap == 2u) {
    // the face of the box the ray enters by: its normal is against the ray
    let n = hit.normal;
    let m = abs(n);
    axis = select(select(2u, 1u, m.y >= m.z), 0u, m.x >= m.y && m.x >= m.z);
    at = select(u.box_hi[axis], u.box_lo[axis], n[axis] < 0.0);
  }
  var depth = plane_depth(position.xy, axis, at);
  for (var s = 0u; s < 4u; s++) {
    depth = min(depth, plane_depth(position.xy + SAMPLE_OFFSETS[s], axis, at));
  }
  return depth;
}

// The 4 samples of a pixel (WebGPU's standard pattern of 4 samples, gpu/device.ts `SAMPLES`), from
// its centre, px.
const SAMPLE_OFFSETS = array<vec2f, 4>(
  vec2f(-0.125, -0.375), vec2f(0.375, -0.125), vec2f(-0.375, 0.125), vec2f(0.125, 0.375),
);
// How near to the outline (px, by `outline_distance` and its derivatives) a pixel's samples cast
// rays of their own: its samples are at most 0.56 px from its centre, the rest is the margin of
// the distance's estimate.
const EDGE_PX: f32 = 2.0;

struct Drawn {
  @builtin(frag_depth) depth: f32,
  @location(0) colour: vec4f,
  @builtin(sample_mask) mask: u32,
}

// What a pixel of a tube draws: what its centre's ray sees (where it sees nothing: its first
// sample's which sees the tube), the samples which see the tube, and its depth
struct Covered {
  hit: Hit,
  mask: u32,
  depth: f32,
}

// The pixel of `in`, by its centre's ray, and by a ray per sample where the outline may cross it.
// Call it in uniform control flow (it takes screen derivatives).
fn covered(in: Varyings) -> Covered {
  let centre = shown(in);
  // how near the outline is, and whether the pixels of the quad see the same
  let distance = outline_distance(in.world, in.tube, in.cuts);
  let per_px = length(vec2f(dpdx(distance), dpdy(distance)));
  let differ = fwidth(select(0.0, 1.0, centre.seen)) + fwidth(f32(centre.cap));
  let dx = dpdx(in.world);
  let dy = dpdy(in.world);
  var hit = centre;
  var mask = select(0u, 0xfu, centre.seen);
  if (abs(distance) < EDGE_PX * per_px || differ > 0.0) {
    mask = 0u;
    for (var s = 0u; s < 4u; s++) {
      let o = SAMPLE_OFFSETS[s];
      let ray = shown_at(in.world + dx * o.x + dy * o.y, in);
      if (ray.seen) {
        mask |= 1u << s;
        if (!hit.seen) {
          hit = ray;
        }
      }
    }
  }
  var depth = 1.0;
  if (mask != 0u) {
    depth = pixel_depth(hit, in.position);
  }
  return Covered(hit, mask, depth);
}

// The colour of tube `t` at `point` (relative to the mesh's centre): its tree's, or that of its
// bands there (the two about it mixed by where it lies between them; past either end, the end's).
fn colour_at(t: Tube, point: vec3f) -> vec3f {
  if (t.band_count == 0u) {
    return colours[t.tree].rgb;
  }
  let axis = t.b - t.a;
  let s = clamp(dot(point - t.a, axis) / max(dot(axis, axis), 1e-30), 0.0, 1.0);
  // the last band at or before s (the first, where none is)
  var lo = 0u;
  var hi = t.band_count - 1u;
  while (lo < hi) {
    let mid = (lo + hi + 1u) / 2u;
    if (bands[t.band_first + mid].at <= s) {
      lo = mid;
    } else {
      hi = mid - 1u;
    }
  }
  let here = bands[t.band_first + lo];
  let next = bands[t.band_first + min(lo + 1u, t.band_count - 1u)];
  let f = clamp((s - here.at) / max(next.at - here.at, 1e-30), 0.0, 1.0);
  return mix(unpack4x8unorm(here.colour).rgb, unpack4x8unorm(next.colour).rgb, f);
}

@fragment
fn fs(in: Varyings) -> Drawn {
  let c = covered(in);
  if (c.mask == 0u) {
    discard;
  }
  let light = u.ambient + u.diffuse * max(dot(c.hit.normal, u.to_eye), 0.0);
  let colour = colour_at(tubes[in.tube], c.hit.point) * light;
  return Drawn(c.depth, vec4f(colour * u.opacity, u.opacity), c.mask);
}

struct Depth {
  @builtin(frag_depth) depth: f32,
  @builtin(sample_mask) mask: u32,
}

// the depth alone, of the samples `fs` draws: the opaque tubes' in the pass of the arrows over the
// picture, which they hide (multisampled as the frame)
@fragment
fn fs_depth_covered(in: Varyings) -> Depth {
  let c = covered(in);
  if (c.mask == 0u) {
    discard;
  }
  return Depth(c.depth, c.mask);
}

// the depth alone, of the pixel's centre (one sample): the tubes in the volume, where its rays end
@fragment
fn fs_depth(in: Varyings) -> @builtin(frag_depth) f32 {
  let hit = shown(in);
  if (!hit.seen) {
    discard;
  }
  return drawn_depth(hit, in.position);
}

struct Picked {
  @builtin(frag_depth) depth: f32,
  @location(0) texel: vec2f,
}

@fragment
fn fs_pick(in: Varyings) -> Picked {
  let hit = shown(in);
  if (!hit.seen) {
    discard;
  }
  // a cap's id negated: it is drawn nearer than where it is, by `lift`
  let id = PICKED_VESSEL + f32(tubes[in.tube].segment);
  return Picked(depth_of(hit.drawn), vec2f(depth_of(hit.point), select(id, -id, hit.cap != 0u)));
}
