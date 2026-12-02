// The line passes (mesh edges, tag outlines): one instance per segment, a quad of 6 vertices
// around it in device pixels, `width` wide with a one-pixel margin, and extended by `extend` past
// each end. Two fragment stages:
// - `fs` (translucent styles, the mesh edges): the coverage of the pixel by the line as a box
//   filter of one pixel, blended; butt caps (`extend` 0). Segments shorter on screen than
//   `fade.x` device px are not drawn, and fade in over `fade.y` more (0: always drawn), so that
//   dense edges do not cover the field when zoomed out. The edges of a slice of tetrahedra fade
//   also by the sizes of the cuts on their two sides on the screen (`sizes`, um, the smaller and
//   the larger; each by `size_fade` as `fade`, smoothly, and the edge at their mean;
//   `size_fade.y` 0: not): the tiny cuts where the plane passes near a vertex of the mesh do not
//   stack their edges into dark stars, and the two sides of a thin cut between two large ones
//   draw as one line.
// - `fs_opaque` (opaque styles, the halo and the colour of an outline): per sample of the 4x
//   multisampling, inside or out of a capsule (round caps of radius width / 2), its colour written
//   as it is. Lines of the same colour which overlap (the halos of an outline's segments at their
//   joints) then cover the samples once, without the darker blobs a blend of their fringes would
//   leave, and the joints are round, without the corners square caps leave.
struct Uniforms {
  // clip = (position - offset) * scale, position relative to the scene's centre (view.ts)
  scale: vec2f,
  offset: vec2f,
  // the canvas in device px
  viewport: vec2f,
  fade: vec2f,
  // premultiplied
  colour: vec4f,
  // device px
  width: f32,
  extend: f32,
  // device px: the cut's size below which an edge of a slice is not drawn, the span it fades in
  size_fade: vec2f,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> segments: array<u32>;
// per segment, um: the smaller and the larger size of the cuts on its sides (a slice's edges;
// read only with `size_fade.y` > 0)
@group(0) @binding(3) var<storage, read> sizes: array<vec2f>;

struct Varyings {
  @builtin(position) position: vec4f,
  // device px from the centre line, across it
  @location(0) across: f32,
  @location(1) @interpolate(flat) alpha: f32,
  // the same per sample (fs_opaque), and device px along the segment from its first end
  @location(2) @interpolate(linear, sample) across_sample: f32,
  @location(3) @interpolate(linear, sample) along: f32,
  // the segment's length, device px
  @location(4) @interpolate(flat) length_px: f32,
}

/** What `fs` reads: interpolated at the pixel's centre, shaded once per pixel. */
struct PixelVaryings {
  @builtin(position) position: vec4f,
  @location(0) across: f32,
  @location(1) @interpolate(flat) alpha: f32,
}

// (along, side) of the 6 vertices of the quad: two triangles
const CORNERS = array<vec2f, 6>(
  vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(0.0, 1.0),
  vec2f(0.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
);

@vertex
fn vs(@builtin(vertex_index) corner: u32, @builtin(instance_index) segment: u32) -> Varyings {
  let half_viewport = 0.5 * u.viewport;
  // device px, y up (as clip space)
  let a = (positions[segments[2u * segment]] - u.offset) * u.scale * half_viewport;
  let b = (positions[segments[2u * segment + 1u]] - u.offset) * u.scale * half_viewport;
  let d = b - a;
  let length_px = length(d);
  let dir = select(vec2f(1.0, 0.0), d / length_px, length_px > 1e-6);
  let normal = vec2f(-dir.y, dir.x);
  let c = CORNERS[corner];
  let half_width = 0.5 * u.width + 1.0;
  let p = mix(a, b, c.x) + dir * (2.0 * c.x - 1.0) * u.extend + normal * c.y * half_width;
  var out: Varyings;
  out.position = vec4f(p / half_viewport, 0.0, 1.0);
  out.across = c.y * half_width;
  out.across_sample = out.across;
  out.along = dot(p - a, dir);
  out.length_px = length_px;
  var alpha = 1.0;
  if (u.fade.y > 0.0) {
    alpha = clamp((length_px - u.fade.x) / u.fade.y, 0.0, 1.0);
  }
  if (u.size_fade.y > 0.0) {
    // device px per um: the view keeps the aspect
    let size_px = sizes[segment] * abs(u.scale.x) * half_viewport.x;
    let sides = smoothstep(vec2f(u.size_fade.x), vec2f(u.size_fade.x + u.size_fade.y), size_px);
    alpha *= 0.5 * (sides.x + sides.y);
  }
  out.alpha = alpha;
  if (alpha <= 0.0) {
    // faded out: a quad of no area, outside the canvas
    out.position = vec4f(2.0, 2.0, 0.0, 1.0);
  }
  return out;
}

@fragment
fn fs(in: PixelVaryings) -> @location(0) vec4f {
  // the coverage of the pixel by a line of `width`, as a box filter of one pixel
  let coverage = clamp(0.5 * u.width + 0.5 - abs(in.across), 0.0, 1.0) * in.alpha;
  if (coverage <= 0.0) {
    discard;
  }
  return u.colour * coverage;
}

@fragment
fn fs_opaque(in: Varyings) -> @location(0) vec4f {
  // the distance of the sample from the segment: across it between the ends, from the nearer end
  // beyond them
  let along = in.along - clamp(in.along, 0.0, in.length_px);
  if (length(vec2f(along, in.across_sample)) > 0.5 * u.width || in.alpha <= 0.0) {
    discard;
  }
  return u.colour;
}
