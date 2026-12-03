// The flow arrows of the 3D view (arrow-pass.ts): one glyph per arrow, instanced, a shaft (a
// cylinder closed at its tail) and a head (a cone on a ring), lit by the light at the camera as
// the boundary surface is (Lambert plus ambient, on either side), coloured by the place of its
// speed in the speed's colormap, depth tested, see-through by the opacity (premultiplied).
//
// An arrow is its middle (`foot`, relative to the mesh's centre), its unit direction, the speeds
// of its length over the reference speed vmax (0 to 1, a faster one 1), its colour's place (on
// the length's log scale, 0 to 1) and its reach (um): its length a ln(1 + |v| / v0), as
// a ln(1 + span |v| / vmax), at most twice its reach (flow/reference-speed.ts `arrowLength`, the
// same in the 2D view). The glyph's vertices are stations along it (the tail, the neck where the
// head starts, the tip) and rings about it (the axis, the shaft's radius, the head's): the shaft
// and the head keep their radius and the head its length whatever the arrow's length, but an arrow
// shorter than the head is a head alone, its radius scaled down with it, so that a tiny speed draws
// a tiny arrow.
//
// The arrows on the cut face lie in its plane, lifted by their head's radius towards the side the
// clip removes (`lift`, a unit vector) so that they sit on the face; the arrows in the volume are
// clipped as the boundary surface is: the samples on the removed side are discarded.

struct Uniforms {
  view_proj: mat4x4f,
  // the unit vector towards the camera, the direction the light comes from; the opacity
  to_eye: vec3f,
  opacity: f32,
  // the side of the cut face the arrows on it are lifted to, a unit vector (none: zero)
  lift: vec3f,
  // the radius of the shaft, um
  shaft: f32,
  // the radius of the head and its length, um; the ambient light and the diffuse light
  head: vec2f,
  light: vec2f,
  // the clip: x[axis] - position on the side `side` is removed (1: above, -1: below, 0: none)
  clip_axis: u32,
  clip_position: f32,
  clip_side: f32,
  // the length's a (um), and the span of speeds of the length (vmax / v0)
  a: f32,
  span: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var colormap: texture_2d<f32>;
@group(0) @binding(2) var colormap_sampler: sampler;

const ENTRIES: f32 = 256.0;

struct Glyph {
  // the station (0 the tail, 1 the neck, 2 the tip), the ring (0 the axis, 1 the shaft's radius,
  // 2 the head's), the cosine and sine of its angle about the arrow
  @location(0) at: vec4f,
  // the normal: 0 the shaft's side, 1 the cone's, 2 backwards (the tail's disc, the neck's ring)
  @location(1) kind: f32,
}

struct Arrow {
  @location(2) foot: vec3f,
  @location(3) speed: f32,
  @location(4) dir: vec3f,
  @location(5) colour: f32,
  @location(6) reach: f32,
}

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) place: f32,
  @location(1) light: f32,
  // the distance into the removed side, per sample
  @location(2) @interpolate(perspective, sample) removed: f32,
}

@vertex
fn vs(g: Glyph, a: Arrow) -> Varyings {
  let d = a.dir;
  // two unit vectors across the arrow
  let helper = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(d.x) < 0.9);
  let b1 = normalize(cross(d, helper));
  let b2 = cross(d, b1);
  let length = min(u.a * log(1.0 + u.span * a.speed), 2.0 * a.reach);
  // an arrow shorter than the head: a head alone, its radius scaled with its length
  let head_length = min(u.head.y, length);
  let scale = head_length / max(u.head.y, 1e-30);
  let stations = vec3f(-0.5 * length, 0.5 * length - head_length, 0.5 * length);
  let along = stations[u32(g.at.x)];
  let radii = vec3f(0.0, u.shaft * scale, u.head.x * scale);
  let radius = radii[u32(g.at.y)];
  let around = g.at.z * b1 + g.at.w * b2;
  let world = a.foot + along * d + radius * around + u.lift * (u.head.x * scale);
  var normal = around;
  if (g.kind > 1.5) {
    normal = -d;
  } else if (g.kind > 0.5) {
    // the cone's side: (R, H) across and along
    normal = normalize(u.head.x * scale * d + head_length * around);
  }
  var out: Varyings;
  out.position = u.view_proj * vec4f(world, 1.0);
  out.place = a.colour;
  out.light = u.light.x + u.light.y * abs(dot(normal, u.to_eye));
  out.removed = (world[u.clip_axis] - u.clip_position) * u.clip_side;
  return out;
}

@fragment
fn fs(in: Varyings) -> @location(0) vec4f {
  if (u.clip_side != 0.0 && in.removed > 0.0) {
    discard;
  }
  // entry k sits at the centre of texel k: t = 0 on the first, t = 1 on the last, linear between
  let x = (clamp(in.place, 0.0, 1.0) * (ENTRIES - 1.0) + 0.5) / ENTRIES;
  let colour = textureSampleLevel(colormap, colormap_sampler, vec2f(x, 0.5), 0.0).rgb;
  return vec4f(colour * in.light * u.opacity, u.opacity);
}
