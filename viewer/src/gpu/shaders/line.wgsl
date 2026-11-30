// The line passes (mesh edges, tag outlines): one instance per segment, a quad of 6 vertices
// around it in device pixels, `width` wide with a one-pixel antialiased border, and extended by
// `extend` past each end (square caps, which close the joints of an outline). Segments shorter
// on screen than `fade.x` device px are not drawn, and fade in over `fade.y` more (0: always
// drawn), so that dense edges do not cover the field when zoomed out.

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
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> segments: array<u32>;

struct Varyings {
  @builtin(position) position: vec4f,
  // device px from the centre line, across it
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
  var alpha = 1.0;
  if (u.fade.y > 0.0) {
    alpha = clamp((length_px - u.fade.x) / u.fade.y, 0.0, 1.0);
  }
  out.alpha = alpha;
  if (alpha <= 0.0) {
    // faded out: a quad of no area, outside the canvas
    out.position = vec4f(2.0, 2.0, 0.0, 1.0);
  }
  return out;
}

@fragment
fn fs(in: Varyings) -> @location(0) vec4f {
  // the coverage of the pixel by a line of `width`, as a box filter of one pixel
  let coverage = clamp(0.5 * u.width + 0.5 - abs(in.across), 0.0, 1.0) * in.alpha;
  if (coverage <= 0.0) {
    discard;
  }
  return u.colour * coverage;
}
