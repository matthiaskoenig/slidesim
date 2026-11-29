// The slide pass: one textured quad per tile of the slide pyramid (slide-pass.ts), drawn before
// the mesh. Each tile's texture has an apron of one texel on every side holding its neighbours'
// edge texels, so that filtering across a tile border is that of one image: no seams.
//
// Magnified (a texel larger than a device pixel), each texel is drawn flat with a transition of
// one device pixel at its edges, centred on the edge: the pixels of the slide stay sharp and
// exactly where they are. Minified (a texel smaller), it is plain bilinear filtering, between the
// texel centres. Then brightness and contrast (about the middle grey) and the opacity.

struct Uniforms {
  // clip = position * scale, position relative to the view's centre in um (slide-pass.ts)
  scale: vec2f,
  brightness: f32,
  contrast: f32,
  opacity: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var tile_sampler: sampler;
@group(0) @binding(2) var tile: texture_2d<f32>;

struct Varyings {
  @builtin(position) position: vec4f,
  // texel coordinates of the texture (apron included): texel k spans [k, k + 1)
  @location(0) texel: vec2f,
}

@vertex
fn vs(@location(0) position: vec2f, @location(1) texel: vec2f) -> Varyings {
  var out: Varyings;
  out.position = vec4f(position * u.scale, 0.0, 1.0);
  out.texel = texel;
  return out;
}

@fragment
fn fs(in: Varyings) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(tile));
  // between the centres of texels i and i + 1 at the fraction f; their edge at f = 1/2
  let s = in.texel - 0.5;
  let i = floor(s);
  let f = s - i;
  // texels per device pixel; at most 1, so that a minified texture is filtered bilinearly
  let w = clamp(fwidth(s), vec2f(1e-6), vec2f(1.0));
  let g = clamp((f - 0.5) / w + 0.5, vec2f(0.0), vec2f(1.0));
  let colour = textureSampleLevel(tile, tile_sampler, (i + g + 0.5) / size, 0.0).rgb;
  let adjusted = clamp((colour - 0.5) * u.contrast + 0.5 + u.brightness, vec3f(0.0), vec3f(1.0));
  return vec4f(adjusted * u.opacity, u.opacity);
}
