// The lines of the 3D view (lines3d.ts), as gpu/shaders/line.wgsl draws them in 2D: one instance
// per segment, a quad of 6 vertices around its projection in device pixels, `width` wide with a
// one-pixel margin and extended by `extend` past each end; `fs` blends a translucent style with
// its coverage of each pixel (the edges), `fs_opaque` writes an opaque one per sample with round
// caps (the halo and the colour of an outline). The fades are those of the slice: segments short
// on the screen fade out (`fade`), and so do those whose faces or cuts are small on the screen
// (`size_fade`, by the sizes of the two sides at the segment's depth).
//
// The segments are either edges of the boundary surface (3D points relative to the mesh's centre,
// with the two triangles on their sides), or segments of the slice of the clip plane (the slicer's
// points of the plane's picture, lifted onto the plane as cut.wgsl lifts them). They are depth
// tested against the surface and the cut face, each half of a quad at the depth of the face it
// lies on: the plane of the triangle on that side of an edge which faces the eye (the cut's plane
// for a lifted segment), as the rasteriser interpolates it over that face, brought towards the
// eye by a hair (`LIFT`, `LIFT_NDC`), so that a line sits on its own face and nothing shows
// through a face in front of it, however near. An edge's quad is two quads, one per side, so
// that a crease is drawn on both of its faces; a lifted segment's is one. Where a face is seen
// edge-on, or a point of it lies behind the eye, the quad is drawn a little towards the eye
// instead: by as much as its face recedes across the quad on the screen (its slope from the view
// times the quad's half width), plus one pixel. An edge whose two triangles both face away is
// behind the surface and not drawn, as those triangles are culled; so are the lifted segments
// seen from the kept side, through the body behind the cut face (else their quads would show
// where they reach past its silhouette). Edges are clipped by the clip plane as the surface is
// (surface.wgsl); the lifted segments lie on it.
struct Uniforms {
  view_proj: mat4x4f,
  // the eye, relative to the mesh's centre
  eye: vec3f,
  // device px per um at a view depth of 1 um
  px_per_um: f32,
  // the canvas in device px
  viewport: vec2f,
  fade: vec2f,
  // premultiplied
  colour: vec4f,
  // device px
  width: f32,
  extend: f32,
  size_fade: vec2f,
  // the projection's depth: ndc z = a + depth_b / w (orbit.ts `projMatrix`)
  depth_b: f32,
  // 1: the segments of the clip plane's slice, lifted; 0: edges of the surface
  lifted: u32,
  // the plane of the lifted segments: its axis, position (relative to the centre), picture sign
  plane_axis: u32,
  plane_position: f32,
  plane_sign: f32,
  // the clip of the edges (surface.wgsl): side 0 none
  clip_axis: u32,
  clip_position: f32,
  clip_side: f32,
  clip_tol: f32,
  // the side of the plane of the lifted segments which the clip removes (1: above, -1: below)
  plane_side: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
// vec3 points (edges) or vec2 points of the plane's picture (lifted), as f32
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> segments: array<u32>;
// per segment, um: the smaller and the larger size of its two sides
@group(0) @binding(3) var<storage, read> sizes: array<vec2f>;
// per edge: the two triangles of the surface on its sides (the same one twice for a border)
@group(0) @binding(4) var<storage, read> faces: array<u32>;
@group(0) @binding(5) var<storage, read> triangles: array<u32>;

// the steepest slope a face is drawn over: beyond it the line's far half may sink into the face
const MAX_SLOPE: f32 = 10.0;
// how far a line on a face is drawn towards the eye: a fraction of its view depth, and of the
// depth's range, enough for the rounding of the face's depth and the line's
const LIFT: f32 = 1e-5;
const LIFT_NDC: f32 = 1e-6;
// the size of the triangle of a face's plane fitted on the screen, device px, and the share of
// its area below which the face counts as seen edge-on
const FIT_PX: f32 = 16.0;
const EDGE_ON: f32 = 0.01;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(linear) across: f32,
  @location(1) @interpolate(flat) alpha: f32,
  @location(2) @interpolate(linear, sample) across_sample: f32,
  @location(3) @interpolate(linear, sample) along: f32,
  @location(4) @interpolate(flat) length_px: f32,
  // the distance into the removed side of the clip
  @location(5) removed: f32,
}

/** What `fs` reads: interpolated at the pixel's centre, shaded once per pixel. */
struct PixelVaryings {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(linear) across: f32,
  @location(1) @interpolate(flat) alpha: f32,
  @location(5) removed: f32,
}

// the corners of the quad of a lifted segment: along it (0 to 1), across it (-1 to 1)
const CORNERS = array<vec2f, 6>(
  vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(0.0, 1.0),
  vec2f(0.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
);
// those of the two quads of an edge, one per side: along, across, and the side
const EDGE_CORNERS = array<vec3f, 12>(
  vec3f(0.0, -1.0, -1.0), vec3f(1.0, -1.0, -1.0), vec3f(0.0, 0.0, -1.0),
  vec3f(0.0, 0.0, -1.0), vec3f(1.0, -1.0, -1.0), vec3f(1.0, 0.0, -1.0),
  vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 1.0), vec3f(0.0, 1.0, 1.0),
  vec3f(0.0, 1.0, 1.0), vec3f(1.0, 0.0, 1.0), vec3f(1.0, 1.0, 1.0),
);

// A face's plane on the screen: device px x and y (y up) to ndc z, as the rasteriser interpolates
// the depth of a triangle in it, about the point `at`.
struct ScreenPlane {
  at: vec3f,
  slope: vec2f,
  ok: bool,
}

// the device px (y up) and ndc z of the point `p` (relative to the centre); w <= 0 behind the eye
fn to_screen(p: vec3f) -> vec4f {
  let q = u.view_proj * vec4f(p, 1.0);
  return vec4f(q.xy / q.w * 0.5 * u.viewport, q.z / q.w, q.w);
}

// the plane through `p` of normal `n` on the screen, fitted to a triangle of it `FIT_PX` wide
// there; not ok where the plane is seen edge-on or a point of the triangle lies behind the eye
fn screen_plane(p: vec3f, n: vec3f) -> ScreenPlane {
  var out: ScreenPlane;
  out.ok = false;
  let s0 = to_screen(p);
  if (s0.w <= 0.0) {
    return out;
  }
  let size = FIT_PX * s0.w / u.px_per_um;
  let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9);
  let t1 = normalize(cross(n, helper));
  let t2 = cross(n, t1);
  let s1 = to_screen(p + size * t1);
  let s2 = to_screen(p + size * t2);
  if (s1.w <= 0.0 || s2.w <= 0.0) {
    return out;
  }
  let e1 = s1.xyz - s0.xyz;
  let e2 = s2.xyz - s0.xyz;
  let det = e1.x * e2.y - e2.x * e1.y;
  if (abs(det) < EDGE_ON * FIT_PX * FIT_PX) {
    return out;
  }
  out.at = s0.xyz;
  out.slope = vec2f(e1.z * e2.y - e2.z * e1.y, e1.x * e2.z - e2.x * e1.z) / det;
  out.ok = true;
  return out;
}

// the unit normal of triangle `t` of the surface, outward
fn normal_of(t: u32) -> vec3f {
  let a = vertex_at(triangles[3u * t]);
  let b = vertex_at(triangles[3u * t + 1u]);
  let c = vertex_at(triangles[3u * t + 2u]);
  return normalize(cross(b - a, c - a));
}

// the side of the screen's line through `a` along `dir` (device px) on which triangle `t` of the
// edge from vertex `ia` to `ib` lies: the sign of its third vertex across the line, 0 behind the
// eye
fn side_of(t: u32, ia: u32, ib: u32, a: vec2f, across: vec2f) -> f32 {
  var third = triangles[3u * t];
  for (var k = 1u; k < 3u; k++) {
    let v = triangles[3u * t + k];
    if (v != ia && v != ib) {
      third = v;
    }
  }
  let s = to_screen(vertex_at(third));
  if (s.w <= 0.0) {
    return 0.0;
  }
  return sign(dot(s.xy - a, across));
}

fn vertex_at(v: u32) -> vec3f {
  return vec3f(positions[3u * v], positions[3u * v + 1u], positions[3u * v + 2u]);
}

// the point of the plane of the picture's point `p` (cut.wgsl `lift`)
fn lift(p: vec2f) -> vec3f {
  var x = vec3f(0.0);
  x[u.plane_axis] = u.plane_position;
  let first = select(0u, 1u, u.plane_axis == 0u);
  let second = select(2u, 1u, u.plane_axis == 2u);
  x[first] = p.x;
  x[second] = u.plane_sign * p.y;
  return x;
}

fn point_at(v: u32) -> vec3f {
  if (u.lifted == 1u) {
    return lift(vec2f(positions[2u * v], positions[2u * v + 1u]));
  }
  return vertex_at(v);
}

// the cosine of the angle between the outward normal of triangle `t` and the way to the eye
fn facing(t: u32, towards: vec3f) -> f32 {
  let a = vertex_at(triangles[3u * t]);
  let b = vertex_at(triangles[3u * t + 1u]);
  let c = vertex_at(triangles[3u * t + 2u]);
  return dot(normalize(cross(b - a, c - a)), towards);
}

// the slope of a face seen at `cosine` to the view: how far it recedes per pixel across, in px
fn slope(cosine: f32) -> f32 {
  return min(sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, 1e-6), MAX_SLOPE);
}

// the distance of `p` into the removed side; exactly 0 on the plane (surface.wgsl)
fn removed_at(p: vec3f) -> f32 {
  var d = p[u.clip_axis] - u.clip_position;
  if (abs(d) <= u.clip_tol) {
    d = 0.0;
  }
  return d * u.clip_side;
}

@vertex
fn vs(@builtin(vertex_index) corner: u32, @builtin(instance_index) segment: u32) -> Varyings {
  var out: Varyings;
  let ia = segments[2u * segment];
  let ib = segments[2u * segment + 1u];
  let pa = point_at(ia);
  let pb = point_at(ib);
  let towards = normalize(u.eye - 0.5 * (pa + pb));
  // the slope of the face the line lies on, in px of depth per px across
  var steep = 0.0;
  var shown = true;
  // the corner: along, across, and for an edge its side
  var c = vec3f(CORNERS[corner % 6u], 0.0);
  // the faces of the two sides of an edge, whether each faces the eye
  let f0 = faces[2u * segment];
  let f1 = faces[2u * segment + 1u];
  var front = vec2<bool>(false, false);
  if (u.lifted == 1u) {
    var normal = vec3f(0.0);
    normal[u.plane_axis] = u.plane_side;
    // seen from the removed side only: from the kept side the body hides the cut face
    let cosine = dot(normal, towards);
    shown = cosine > 0.0;
    steep = slope(cosine);
  } else {
    c = EDGE_CORNERS[corner];
    let c0 = facing(f0, towards);
    let c1 = facing(f1, towards);
    front = vec2<bool>(c0 > 0.0, c1 > 0.0);
    // both triangles face away (culled): the edge is behind the surface
    shown = max(c0, c1) > 0.0;
    if (c0 > 0.0) {
      steep = slope(c0);
    }
    if (c1 > 0.0) {
      steep = max(steep, slope(c1));
    }
  }
  var ca = u.view_proj * vec4f(pa, 1.0);
  var cb = u.view_proj * vec4f(pb, 1.0);
  var ra = removed_at(pa);
  var rb = removed_at(pb);
  // in front of the near plane (depth 0) only
  if (ca.z < 0.0 && cb.z < 0.0) {
    shown = false;
  } else if (ca.z < 0.0) {
    let t = ca.z / (ca.z - cb.z);
    ca = mix(ca, cb, t);
    ra = mix(ra, rb, t);
  } else if (cb.z < 0.0) {
    let t = cb.z / (cb.z - ca.z);
    cb = mix(cb, ca, t);
    rb = mix(rb, ra, t);
  }
  let half_viewport = 0.5 * u.viewport;
  // device px, y up (as clip space)
  let a = ca.xy / ca.w * half_viewport;
  let b = cb.xy / cb.w * half_viewport;
  let d = b - a;
  let length_px = length(d);
  let dir = select(vec2f(1.0, 0.0), d / length_px, length_px > 1e-6);
  let normal = vec2f(-dir.y, dir.x);
  let half_width = 0.5 * u.width + 1.0;
  let p = mix(a, b, c.x) + dir * (2.0 * c.x - 1.0) * u.extend + normal * c.y * half_width;
  let end = select(ca, cb, c.x > 0.5);
  // the plane of the face under this corner: the cut's, or that of the triangle on the corner's
  // side of the edge which faces the eye (the other one where it does not)
  var face_normal = vec3f(0.0);
  face_normal[u.plane_axis] = 1.0;
  if (u.lifted == 0u) {
    var t = f0;
    if (front.x && front.y) {
      let away = side_of(f0, ia, ib, a, normal) * c.z < 0.0;
      if (away && side_of(f1, ia, ib, a, normal) * c.z > 0.0) {
        t = f1;
      }
    } else if (front.y) {
      t = f1;
    }
    face_normal = normal_of(t);
  }
  let on = select(pa, pb, (u.view_proj * vec4f(pa, 1.0)).w <= 0.0);
  let plane = screen_plane(on, face_normal);
  var z: f32;
  if (plane.ok) {
    // on the face, a hair towards the eye
    let depth = plane.at.z + dot(plane.slope, p - plane.at.xy);
    z = max(depth + u.depth_b / end.w * (LIFT / (1.0 - LIFT)) - LIFT_NDC, 0.0);
  } else {
    // towards the eye by the depth the face gains over the quad's reach, plus a pixel: a
    // fraction `k` of the view depth (a pixel is w / px_per_um um at the view depth w)
    let reach = max(half_width, u.extend);
    let k = min((reach * steep + 1.0) / u.px_per_um, 0.5);
    z = max(end.z / end.w + u.depth_b / end.w * (k / (1.0 - k)), 0.0);
  }
  out.position = vec4f(p / half_viewport * end.w, z * end.w, end.w);
  out.across = c.y * half_width;
  out.across_sample = out.across;
  out.along = dot(p - a, dir);
  out.length_px = length_px;
  out.removed = select(ra, rb, c.x > 0.5);
  var alpha = select(0.0, 1.0, shown);
  if (u.fade.y > 0.0) {
    alpha *= clamp((length_px - u.fade.x) / u.fade.y, 0.0, 1.0);
  }
  if (u.size_fade.y > 0.0) {
    // device px per um at the segment's depth
    let scale = u.px_per_um / (0.5 * (ca.w + cb.w));
    let size_px = sizes[segment] * scale;
    let sides = smoothstep(vec2f(u.size_fade.x), vec2f(u.size_fade.x + u.size_fade.y), size_px);
    alpha *= 0.5 * (sides.x + sides.y);
  }
  out.alpha = alpha;
  if (alpha <= 0.0) {
    // faded out or hidden: a quad of no area, outside the canvas
    out.position = vec4f(2.0, 2.0, 0.0, 1.0);
  }
  return out;
}

@fragment
fn fs(in: PixelVaryings) -> @location(0) vec4f {
  if (u.clip_side != 0.0 && in.removed >= 0.0) {
    discard;
  }
  let coverage = clamp(0.5 * u.width + 0.5 - abs(in.across), 0.0, 1.0) * in.alpha;
  if (coverage <= 0.0) {
    discard;
  }
  return u.colour * coverage;
}

@fragment
fn fs_opaque(in: Varyings) -> @location(0) vec4f {
  if (u.clip_side != 0.0 && in.removed >= 0.0) {
    discard;
  }
  let along = in.along - clamp(in.along, 0.0, in.length_px);
  if (length(vec2f(along, in.across_sample)) > 0.5 * u.width || in.alpha <= 0.0) {
    discard;
  }
  return u.colour;
}
