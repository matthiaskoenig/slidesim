// The lines of the 3D view (lines3d.ts), as gpu/shaders/line.wgsl draws them in 2D: one instance
// per segment, a quad of 6 vertices around its projection in device pixels, `width` wide with a
// one-pixel margin and extended by `extend` past each end; `fs` blends a translucent style with its
// coverage of each pixel (the edges), `fs_opaque` writes an opaque one per sample with round caps
// (the halo and the colour of an outline), whose overlaps are the same in any order. The fades are
// those of the slice: segments short on the screen fade out (`fade`), and so do those whose faces
// or cuts are small on the screen (`size_fade`, by the sizes of the two sides at the segment's
// depth).
//
// The segments are either edges of the boundary surface (3D points relative to the mesh's centre,
// with the two triangles on their sides), or segments of the slice of the clip plane (the slicer's
// points of the plane's picture, lifted onto the plane as cut.wgsl lifts them). The edges are depth
// tested against the surface; the cut face is drawn over them (renderer3d.ts), and the lifted
// segments over it. The edges of the walls inside the mesh (`inner`) are seen from either side, as
// their faces are, and drawn while a tag of one of their two triangles is (`walls`), as those faces
// are (surface.wgsl).
//
// An edge's quad is two quads, one per side, each at the depth of the face it lies on: the plane
// of the triangle on that side which faces the eye, carried to clip space by the inverse
// transpose of `view_proj`, where its depth at each corner is exact (as the rasteriser
// interpolates it over that face), brought towards the eye by a quarter of a pixel of its slope
// and a hair (`face_depth`), so that an edge sits on its own face, a crease on both of its faces,
// and nothing shows through a face in front of it, however near. A plane which holds the eye has
// no depth to give: such a quad is drawn at its segment's own depth.
//
// A lifted segment lies on the cut face, which nothing of the kept body is in front of seen from
// the removed side: its one quad is drawn whatever the depth there, so that a line on the cut's
// rim keeps its outer half over the side faces. The slicer appends the segments of a cut in an
// order no two slices keep (its atomics decide), so a translucent layer of them is drawn in an
// order of its own: per pixel only its largest coverage blends (`fs_reset` clears the depth under
// the layer, `fs_max` keeps the largest coverage there as the least depth, and draws, again, where
// it is that one), the same picture whatever the order.
//
// Depths are kept within the far plane. An edge whose two triangles both face away is behind the
// surface and not drawn, as those triangles are culled; so are the lifted segments seen from the
// kept side, through the body behind the cut face (else their quads would show where they reach
// past its silhouette). Edges are clipped by the clip plane as the surface is (surface.wgsl), at
// the point of their face under each fragment: a quad's corner is unprojected onto its face's
// plane, and the distance into the removed side there, over the corner's w, interpolates linearly
// on the screen with 1 / w (perspective-correct), so that a line on a steep face ends where its
// face does, not at its segment's end. An edge in the plane or on the removed side is not drawn
// at all: the cut's lines draw the rim. The lifted segments lie on the plane.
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
  // 1: edges of the walls inside the mesh, drawn while one of their faces' tags is in `walls`
  inner: u32,
  walls: u32,
  // the inverse of `view_proj`: a plane of the world to clip space
  inv_view_proj: mat4x4f,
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
// per triangle of the surface: its facet tags (bit k: tag k), for the edges of the walls inside
@group(0) @binding(6) var<storage, read> tags: array<u32>;

// the steepest slope a face is taken at for its lines, px of depth per px across (`face_depth`)
const MAX_SLOPE: f32 = 10.0;
// how far a line on a face is drawn towards the eye: by as much as the face's depth changes over
// a quarter of a pixel (the rasteriser snaps the corners of the face's triangles and of the
// line's quads to its subpixel grid, each its own way, and evaluates their depths there), and a
// little of the depth's range
const LIFT_PX: f32 = 0.25;
const LIFT_NDC: f32 = 1e-6;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(linear) across: f32,
  @location(1) @interpolate(flat) alpha: f32,
  @location(2) @interpolate(linear, sample) across_sample: f32,
  @location(3) @interpolate(linear, sample) along: f32,
  @location(4) @interpolate(flat) length_px: f32,
  // the distance into the removed side of the clip at the face's point under the fragment, over
  // its w, and 1 / w (`clip_at`)
  @location(5) @interpolate(linear) removed: vec2f,
}

/** What `fs` reads: interpolated at the pixel's centre, shaded once per pixel. */
struct PixelVaryings {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(linear) across: f32,
  @location(1) @interpolate(flat) alpha: f32,
  @location(5) @interpolate(linear) removed: vec2f,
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

// the device px (y up) and ndc z of the point `p` (relative to the centre); w <= 0 behind the eye
fn to_screen(p: vec3f) -> vec4f {
  let q = u.view_proj * vec4f(p, 1.0);
  return vec4f(q.xy / q.w * 0.5 * u.viewport, q.z / q.w, q.w);
}

// the plane through `p` of normal `n` in clip space: `P . (x, y, z, w) = 0` for its points, so
// that its ndc depth changes by `-(P.x dx + P.y dy) / P.z` over (dx, dy) of ndc
fn clip_plane(p: vec3f, n: vec3f) -> vec4f {
  return vec4f(n, -dot(n, p)) * u.inv_view_proj;
}

// The depths of a corner of a quad: drawn, and of the face's plane itself (`face_depth`).
struct FaceDepth {
  drawn: f32,
  exact: f32,
}

// The ndc depth at the corner `p` (device px, y up) of the face through `on` of normal `n`, whose
// point `end` (clip space) the segment ends at: that of `end`, projected as the rasteriser projects
// the face's vertices, carried over to the corner along the plane's gradient on the screen,
// exact, and brought towards the eye by `LIFT_PX` of that gradient and `LIFT_NDC`, within the
// depth range (a grazing line beyond the far plane is not clipped away). A face steeper than
// `MAX_SLOPE` px of depth per px across (seen nearly edge-on, a sliver on the screen narrower
// than the quad) is taken at that slope: its plane carried over the quad's px would leave the
// face and come in front of the faces which meet it. A plane which holds the eye has no
// gradient: the end's own depth. `exact` is the depth of the plane itself at the corner, without
// the bound of the slope and the lift (the end's where the plane holds the eye): where the clip is
// evaluated (`clip_at`).
fn face_depth(on: vec3f, n: vec3f, p: vec2f, end: vec4f, half_viewport: vec2f) -> FaceDepth {
  let plane = clip_plane(on, n);
  let at_end = end.z / end.w;
  var depth = FaceDepth(at_end, at_end);
  if (plane.z != 0.0) {
    // ndc depth per px across on the face (x and y), at most `MAX_SLOPE` px of depth per px (a px
    // is w / px_per_um um at the view depth w, and ndc z = a + depth_b / w)
    var gradient = -plane.xy / plane.z / half_viewport;
    let step = p - end.xy / end.w * half_viewport;
    depth.exact = at_end + dot(gradient, step);
    let steepest = MAX_SLOPE * abs(u.depth_b) / (end.w * u.px_per_um);
    let steep = length(gradient);
    if (steep > steepest) {
      gradient *= steepest / steep;
    }
    depth.drawn = at_end + dot(gradient, step) - LIFT_PX * min(steep, steepest);
  }
  depth.drawn = clamp(depth.drawn - LIFT_NDC, 0.0, 1.0);
  return depth;
}

// The clip at the point of depth `depth` (ndc, within the depth range) under the corner `p`
// (device px, y up): the distance of that point into the removed side over its w, and 1 / w,
// which interpolate linearly on the screen (their quotient is the distance, perspective-correct).
// The inverse of `view_proj` gives the point as (x, y, z, 1) / w.
fn clip_at(p: vec2f, depth: f32, half_viewport: vec2f) -> vec2f {
  let h = u.inv_view_proj * vec4f(p / half_viewport, clamp(depth, 0.0, 1.0), 1.0);
  return vec2f((h[u.clip_axis] - u.clip_position * h.w) * u.clip_side, h.w);
}

// The distance into the removed side of the fragment of `removed` (`clip_at`); exactly 0 within
// the tolerance of the plane, as surface.wgsl takes a vertex there
fn removed_of(removed: vec2f) -> f32 {
  let d = removed.x / removed.y;
  return select(d, 0.0, abs(d) <= u.clip_tol);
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
  var shown = true;
  // the corner: along, across, and for an edge its side
  var c = vec3f(CORNERS[corner % 6u], 0.0);
  // the faces of the two sides of an edge (none for a lifted segment), whether each faces the eye
  var f0 = 0u;
  var f1 = 0u;
  var front = vec2<bool>(false, false);
  if (u.lifted == 1u) {
    var normal = vec3f(0.0);
    normal[u.plane_axis] = u.plane_side;
    // seen from the removed side only: from the kept side the body hides the cut face
    shown = dot(normal, towards) > 0.0;
  } else {
    c = EDGE_CORNERS[corner];
    f0 = faces[2u * segment];
    f1 = faces[2u * segment + 1u];
    if (u.inner == 1u) {
      // a wall inside, seen from either side: its faces drawn while a tag of theirs is
      front = vec2<bool>((tags[f0] & u.walls) != 0u, (tags[f1] & u.walls) != 0u);
      shown = front.x || front.y;
    } else {
      let c0 = facing(f0, towards);
      let c1 = facing(f1, towards);
      front = vec2<bool>(c0 > 0.0, c1 > 0.0);
      // both triangles face away (culled): the edge is behind the surface
      shown = max(c0, c1) > 0.0;
    }
    // in the plane, or on the removed side: the surface is cut there, the cut's lines draw it
    if (u.clip_side != 0.0 && removed_at(pa) >= 0.0 && removed_at(pb) >= 0.0) {
      shown = false;
    }
  }
  var ca = u.view_proj * vec4f(pa, 1.0);
  var cb = u.view_proj * vec4f(pb, 1.0);
  // in front of the near plane (depth 0) only
  if (ca.z < 0.0 && cb.z < 0.0) {
    shown = false;
  } else if (ca.z < 0.0) {
    ca = mix(ca, cb, ca.z / (ca.z - cb.z));
  } else if (cb.z < 0.0) {
    cb = mix(cb, ca, cb.z / (cb.z - ca.z));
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
  var z: f32;
  // no clip of the lifted segments: on the kept side everywhere
  out.removed = vec2f(-1.0, 1.0);
  if (u.lifted == 1u) {
    // on the plane; drawn whatever the depth (the fragments set their own)
    z = clamp(end.z / end.w, 0.0, 1.0);
  } else {
    let depth = face_depth(pa, face_normal, p, end, half_viewport);
    z = depth.drawn;
    if (u.clip_side != 0.0) {
      out.removed = clip_at(p, depth.exact, half_viewport);
    }
  }
  out.position = vec4f(p / half_viewport * end.w, z * end.w, end.w);
  out.across = c.y * half_width;
  out.across_sample = out.across;
  out.along = dot(p - a, dir);
  out.length_px = length_px;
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

// the coverage of the pixel of `in` by a translucent line, 0 where it is clipped
fn coverage_of(in: PixelVaryings) -> f32 {
  if (u.clip_side != 0.0 && removed_of(in.removed) >= 0.0) {
    return 0.0;
  }
  return clamp(0.5 * u.width + 0.5 - abs(in.across), 0.0, 1.0) * in.alpha;
}

@fragment
fn fs(in: PixelVaryings) -> @location(0) vec4f {
  let coverage = coverage_of(in);
  if (coverage <= 0.0) {
    discard;
  }
  return u.colour * coverage;
}

/** A colour, and the depth which orders a layer's fragments by their coverage. */
struct Ordered {
  @location(0) colour: vec4f,
  @builtin(frag_depth) depth: f32,
}

// the depth under a lifted translucent layer cleared (no colour): its pixels take the largest
// coverage of the layer next (`fs_max`)
@fragment
fn fs_reset(in: PixelVaryings) -> Ordered {
  if (coverage_of(in) <= 0.0) {
    discard;
  }
  return Ordered(vec4f(0.0), 1.0);
}

// the coverage as a depth, the larger the nearer: drawn once without colour, keeping the least
// depth (the largest coverage), then with colour where the depth is that one
@fragment
fn fs_max(in: PixelVaryings) -> Ordered {
  let coverage = coverage_of(in);
  if (coverage <= 0.0) {
    discard;
  }
  return Ordered(u.colour * coverage, 1.0 - coverage);
}

@fragment
fn fs_opaque(in: Varyings) -> @location(0) vec4f {
  if (u.clip_side != 0.0 && removed_of(in.removed) >= 0.0) {
    discard;
  }
  let along = in.along - clamp(in.along, 0.0, in.length_px);
  if (length(vec2f(along, in.across_sample)) > 0.5 * u.width || in.alpha <= 0.0) {
    discard;
  }
  return u.colour;
}
