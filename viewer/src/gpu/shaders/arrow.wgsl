// The flow arrows of the 2D view (arrow-pass.ts): one instance per foot, a quad of 6 vertices
// around the arrow in device pixels, in which the fragment stage draws the arrow by its distance
// to it: a shaft (a box) and a head (a triangle), coloured by speed, inside a dark halo, each
// pixel's coverage from that distance (a box filter of one pixel). One arrow is one shape, so its
// shaft and head never blend twice where they meet. It is the velocity in the picture (on a slice
// its projection on the plane): along it, its length a * ln(1 + |v| / v0) um of its speed |v|
// (at most vmax; flow/reference-speed.ts `arrowLength`, the same in 3D), at most twice the foot's
// reach (the mesh's border: flow2d.ts), centred on the foot, turned into device px by the view;
// its colour is of the cell's whole speed, on the same log scale: ln(1 + |v| / v0) /
// ln(1 + vmax / v0). A foot without a direction, or an arrow shorter than half a device pixel,
// draws nothing.
struct Uniforms {
  // clip = (position - offset) * scale, position relative to the scene's centre (view.ts)
  scale: vec2f,
  offset: vec2f,
  // the canvas in device px
  viewport: vec2f,
  // um: the length a * ln(1 + |v| / v0), as a * ln(1 + speed_span * |v| / vmax), v0 = vmax /
  // speed_span (flow/reference-speed.ts `arrowLength`)
  a: f32,
  speed_span: f32,
  // um/s: the reference speed: the end of the colours and of the length
  vmax: f32,
  // device px per CSS px
  dpr: f32,
  opacity: f32,
  // CSS px: the halo's width
  halo_width: f32,
  // the share of the colormap the speeds 0 to vmax take
  span: vec2f,
  // CSS px: the shaft's width, the longest head; the head's share of the arrow, its half-width
  // per its length
  shaft: f32,
  head_max: f32,
  head_share: f32,
  head_width: f32,
  _pad: vec2f,
  // not premultiplied
  halo: vec4f,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
// per foot, two: x, y relative to the scene's centre (um), vx, vy (um/s, in the picture); its
// speed (um/s), its reach (um), two unused
@group(0) @binding(1) var<storage, read> feet: array<vec4f>;
@group(0) @binding(2) var colormap: texture_2d<f32>;
@group(0) @binding(3) var colormap_sampler: sampler;

const ENTRIES = 256.0;

struct Varyings {
  @builtin(position) position: vec4f,
  // device px: along the arrow from its foot, across it
  @location(0) local: vec2f,
  // device px: the arrow's length, its head's length and half-width, the shaft's half-width
  @location(1) @interpolate(flat) shape: vec4f,
  @location(2) @interpolate(flat) colour: vec4f,
}

// (along, side) of the 6 vertices of the quad: two triangles
const CORNERS = array<vec2f, 6>(
  vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(0.0, 1.0),
  vec2f(0.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
);

@vertex
fn vs(@builtin(vertex_index) corner: u32, @builtin(instance_index) foot_index: u32) -> Varyings {
  var out: Varyings;
  let foot = feet[2u * foot_index];
  let extra = feet[2u * foot_index + 1u];
  let speed = extra.x;
  let in_plane = length(foot.zw);
  let half_viewport = 0.5 * u.viewport;
  let length_um = min(u.a * log(1.0 + u.speed_span * min(in_plane / u.vmax, 1.0)), 2.0 * extra.y);
  let half_um = select(vec2f(0.0), foot.zw / in_plane, in_plane > 0.0) * 0.5 * length_um;
  // device px, y up (as clip space): from the tail to the tip, centred on the foot
  let p0 = (foot.xy - half_um - u.offset) * u.scale * half_viewport;
  let p1 = (foot.xy + half_um - u.offset) * u.scale * half_viewport;
  let d = p1 - p0;
  let len = length(d);
  if (speed <= 0.0 || in_plane <= 0.0 || len < 0.5) {
    // nothing to draw: a quad of no area, outside the canvas
    out.position = vec4f(2.0, 2.0, 0.0, 1.0);
    return out;
  }
  let dir = d / len;
  let normal = vec2f(-dir.y, dir.x);
  let head = min(u.head_share * len, u.head_max * u.dpr);
  let half_head = u.head_width * head;
  let half_shaft = 0.5 * u.shaft * u.dpr;
  // the halo and a pixel of the coverage's fringe around the shape
  let margin = u.halo_width * u.dpr + 1.0;
  let c = CORNERS[corner];
  let along = mix(-margin, len + margin, c.x);
  let across = c.y * (max(half_head, half_shaft) + margin);
  out.position = vec4f((p0 + dir * along + normal * across) / half_viewport, 0.0, 1.0);
  out.local = vec2f(along, across);
  out.shape = vec4f(len, head, half_head, half_shaft);
  // the place of the speed on the length's log scale (flow/reference-speed.ts `speedPlace`)
  let place = log(1.0 + u.speed_span * clamp(speed / u.vmax, 0.0, 1.0)) / log(1.0 + u.speed_span);
  let t = u.span.x + (u.span.y - u.span.x) * clamp(place, 0.0, 1.0);
  // entry k sits at the centre of texel k: t = 0 on the first, t = 1 on the last
  let x = (t * (ENTRIES - 1.0) + 0.5) / ENTRIES;
  out.colour = textureSampleLevel(colormap, colormap_sampler, vec2f(x, 0.5), 0.0);
  return out;
}

/** The signed distance of `p` to the box of half-size `b` about the origin. */
fn box_distance(p: vec2f, b: vec2f) -> f32 {
  let d = abs(p) - b;
  return length(max(d, vec2f(0.0))) + min(max(d.x, d.y), 0.0);
}

/** The signed distance of `p` to the triangle `a`, `b`, `c`. */
fn triangle_distance(p: vec2f, a: vec2f, b: vec2f, c: vec2f) -> f32 {
  let e0 = b - a;
  let e1 = c - b;
  let e2 = a - c;
  let v0 = p - a;
  let v1 = p - b;
  let v2 = p - c;
  let q0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
  let q1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
  let q2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
  let s = sign(e0.x * e2.y - e0.y * e2.x);
  let d = min(
    min(
      vec2f(dot(q0, q0), s * (v0.x * e0.y - v0.y * e0.x)),
      vec2f(dot(q1, q1), s * (v1.x * e1.y - v1.y * e1.x)),
    ),
    vec2f(dot(q2, q2), s * (v2.x * e2.y - v2.y * e2.x)),
  );
  return -sqrt(d.x) * sign(d.y);
}

@fragment
fn fs(in: Varyings) -> @location(0) vec4f {
  let len = in.shape.x;
  let head = in.shape.y;
  let half_head = in.shape.z;
  let half_shaft = in.shape.w;
  let shaft_end = len - head;
  var d = triangle_distance(
    in.local,
    vec2f(shaft_end, -half_head),
    vec2f(len, 0.0),
    vec2f(shaft_end, half_head),
  );
  if (shaft_end > 0.0) {
    // the shaft reaches half a pixel into the head, so that they join without a seam
    let half_length = 0.5 * shaft_end + 0.25;
    d = min(d, box_distance(in.local - vec2f(half_length, 0.0), vec2f(half_length, half_shaft)));
  }
  let core = clamp(0.5 - d, 0.0, 1.0);
  let all = clamp(0.5 - (d - u.halo_width * u.dpr), 0.0, 1.0);
  if (all <= 0.0) {
    discard;
  }
  // the colour over the halo, premultiplied, at the arrows' opacity
  let halo = u.halo.rgb * u.halo.a;
  let rgb = in.colour.rgb * core + halo * (all - core);
  let alpha = core + u.halo.a * (all - core);
  return vec4f(rgb, alpha) * u.opacity;
}
