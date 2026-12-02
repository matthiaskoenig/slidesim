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
// tested against the surface and the cut face, drawn a little towards the eye so that they sit
// on the face they lie on: by as much as that face recedes across the quad on the screen (its
// slope from the view times the quad's half width), plus one pixel. An edge whose two triangles
// both face away is behind the surface and not drawn, as those triangles are culled; so are the
// lifted segments seen from the kept side, through the body behind the cut face (else their
// quads would show where they reach past its silhouette). Edges are clipped by the clip plane as
// the surface is (surface.wgsl); the lifted segments lie on it.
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

const CORNERS = array<vec2f, 6>(
  vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(0.0, 1.0),
  vec2f(0.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
);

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
  let pa = point_at(segments[2u * segment]);
  let pb = point_at(segments[2u * segment + 1u]);
  let towards = normalize(u.eye - 0.5 * (pa + pb));
  // the slope of the face the line lies on, in px of depth per px across
  var steep = 0.0;
  var shown = true;
  if (u.lifted == 1u) {
    var normal = vec3f(0.0);
    normal[u.plane_axis] = u.plane_side;
    // seen from the removed side only: from the kept side the body hides the cut face
    let cosine = dot(normal, towards);
    shown = cosine > 0.0;
    steep = slope(cosine);
  } else {
    let c0 = facing(faces[2u * segment], towards);
    let c1 = facing(faces[2u * segment + 1u], towards);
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
  let c = CORNERS[corner];
  let half_width = 0.5 * u.width + 1.0;
  let p = mix(a, b, c.x) + dir * (2.0 * c.x - 1.0) * u.extend + normal * c.y * half_width;
  // towards the eye by the depth the face gains over the quad's reach, plus a pixel: a fraction
  // `k` of the view depth (a pixel is w / px_per_um um at the view depth w)
  let reach = max(half_width, u.extend);
  let k = min((reach * steep + 1.0) / u.px_per_um, 0.5);
  let end = select(ca, cb, c.x > 0.5);
  let z = max(end.z / end.w + u.depth_b / end.w * (k / (1.0 - k)), 0.0);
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
