// The boundary surface of a tetrahedral mesh (gpu3d/boundary.ts): one draw of its triangles (3
// vertices each, pulled from storage buffers), wound counterclockwise seen from outside, so the
// faces turned away from the camera are culled. Coloured by a value normalised to the colour
// range (0 low, 1 high) through the colormap texture: nodal values (P1) interpolated within each
// triangle and looked up per fragment, or the value of the tetrahedron a triangle belongs to,
// flat. Lit by a light at the camera shining along its view (Lambert on the face's normal, plus
// ambient). A triangle with a missing value is the page (transparent), as the slice leaves it
// out, but it hides what lies behind it.
//
// Clipped by an axis-aligned plane: the samples on its removed side are discarded, and so are
// those of a face lying in the plane (within the slicer's tolerance, `>=` on the removed side),
// so that only the cut face (cut.wgsl) draws there. The clip is evaluated per sample, so the edge
// of the clipped surface is as smooth as the edges of the triangles.
//
// The walls: a triangle knows the facet tags it belongs to (`tags`, bit k for the mesh's facet tag
// k); those drawn (`tint_mask`) tint it, each in its colour (`tints`) at `tint` over the field, in
// the order of their bits, before the light, so that the field still reads through the wall. The
// triangles past the boundary (`boundary`) are walls inside the mesh: drawn only while one of
// their tags is. `SURFACE_TAGS`, the number of tags, is declared by surface-pass.ts.
//
// `vs_pick` and `fs_pick` draw the frame's surface for a pick (renderer3d.ts), one texel of the
// picks' target per pick: the projection is moved and scaled so that the picked pixel of the
// canvas fills the texel (`pick`: the pixel's centre in NDC and the canvas in px), the depth
// unchanged. A pick writes the depth and the id 1, or the id 0 (the page) where the value is
// missing, as the page shows there.
//
// The positions are relative to the mesh's centre in f32 (um), as the slicer's.

struct Uniforms {
  view_proj: mat4x4f,
  // the unit vector towards the camera, the direction the light comes from
  to_eye: vec3f,
  opacity: f32,
  // the ambient light, and the diffuse light of a face facing the camera
  light: vec2f,
  // the value normalised to 0, and the width of the range
  lo: f32,
  width: f32,
  // the clip: x[axis] - position on the side `side` (1: above is removed, -1: below, 0: no clip),
  // a vertex within `tol` lies on the plane
  clip_axis: u32,
  clip_position: f32,
  clip_side: f32,
  clip_tol: f32,
  // 1: one value per tetrahedron (`cells`: the tetrahedron of each triangle); 0: one per vertex
  per_cell: u32,
  // the facet tags drawn (bit k: tag k), and the opacity of their tint
  tint_mask: u32,
  tint: f32,
  // the triangles of the boundary, the first ones; those after are walls inside the mesh
  boundary: u32,
  // 1: the shell of the iso mode (surface-pass.ts `SurfaceFrame.shell`), seen from either side and
  // lit on either; 0: seen from outside
  two_sided: u32,
  // a log colour scale: hi / lo of the range; 0: linear (log-place.wgsl, per fragment)
  log_ratio: f32,
}

struct Pick {
  // the picked pixel's centre in NDC, and the canvas in px
  centre: vec2f,
  scale: vec2f,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read> values: array<f32>;
@group(0) @binding(5) var colormap: texture_2d<f32>;
@group(0) @binding(6) var colormap_sampler: sampler;
@group(0) @binding(7) var<storage, read> tags: array<u32>;
// the colour of each facet tag, sRGB 0 to 1
@group(0) @binding(8) var<uniform> tints: array<vec4f, SURFACE_TAGS>;
@group(1) @binding(0) var<uniform> pick: Pick;

// below: a missing value (gpu-slice.ts uploads NaN as -3e38, slice.wgsl `MISSING_BELOW`)
const MISSING_BELOW: f32 = -1e37;
// the bound of a normalised value (geometry.ts `NORMALISED_BOUND`)
const BOUND: f32 = 1e6;
const ENTRIES: f32 = 256.0;

struct Varyings {
  @builtin(position) @invariant position: vec4f,
  @location(0) value: f32,
  @location(1) @interpolate(flat) flat_value: f32,
  @location(2) @interpolate(flat) valid: u32,
  @location(3) @interpolate(flat) light: f32,
  // the distance into the removed side, per sample
  @location(4) @interpolate(perspective, sample) removed: f32,
  // the tags drawn of the triangle
  @location(5) @interpolate(flat) walls: u32,
  // the depth only, no colour: the first draw of a side of the shell (instance 1, shell.ts)
  @location(6) @interpolate(flat) depth_only: u32,
}

fn vertex_at(v: u32) -> vec3f {
  return vec3f(positions[3u * v], positions[3u * v + 1u], positions[3u * v + 2u]);
}

// as slice.wgsl `normalised`: a range of no width puts its value in the middle
fn normalised(v: f32) -> f32 {
  if (u.width == 0.0) {
    return select(select(0.5, 1.0, v > u.lo), 0.0, v < u.lo);
  }
  return clamp((v - u.lo) / u.width, -BOUND, BOUND);
}

fn vary(i: u32) -> Varyings {
  let triangle = i / 3u;
  let a = triangles[3u * triangle];
  let b = triangles[3u * triangle + 1u];
  let c = triangles[3u * triangle + 2u];
  let p = vertex_at(triangles[i]);
  var out: Varyings;
  out.position = u.view_proj * vec4f(p, 1.0);
  if (u.per_cell == 1u) {
    let value = values[cells[triangle]];
    out.valid = select(0u, 1u, value >= MISSING_BELOW);
    out.value = normalised(value);
  } else {
    // the triangle is coloured only when all three of its values are there
    let lowest = min(values[a], min(values[b], values[c]));
    out.valid = select(0u, 1u, lowest >= MISSING_BELOW);
    out.value = normalised(values[triangles[i]]);
  }
  out.flat_value = out.value;
  let pa = vertex_at(a);
  let normal = normalize(cross(vertex_at(b) - pa, vertex_at(c) - pa));
  var facing = dot(normal, u.to_eye);
  if (u.two_sided == 1u) {
    facing = abs(facing);
  }
  out.light = u.light.x + u.light.y * max(facing, 0.0);
  var d = p[u.clip_axis] - u.clip_position;
  // on the plane: exactly, so a face in the plane is removed in every one of its samples
  if (abs(d) <= u.clip_tol) {
    d = 0.0;
  }
  out.removed = d * u.clip_side;
  out.walls = tags[triangle] & u.tint_mask;
  if (triangle >= u.boundary && out.walls == 0u) {
    // a wall inside the mesh whose tags are not drawn: a point, no fragments
    out.position = vec4f(2.0, 2.0, 2.0, 1.0);
  }
  return out;
}

@vertex
fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Varyings {
  var out = vary(i);
  out.depth_only = instance;
  return out;
}

// the clip position of the picks' target for `position` of the canvas (`Pick`)
fn picked(position: vec4f) -> vec4f {
  let xy = (position.xy - pick.centre * position.w) * pick.scale;
  return vec4f(xy, position.zw);
}

@vertex
fn vs_pick(@builtin(vertex_index) i: u32) -> Varyings {
  var out = vary(i);
  out.position = picked(out.position);
  return out;
}

@fragment
fn fs(in: Varyings) -> @location(0) vec4f {
  if (u.clip_side != 0.0 && in.removed >= 0.0) {
    discard;
  }
  // transparent: premultiplied, the colour there stays as it is
  if (in.valid == 0u || in.depth_only != 0u) {
    return vec4f(0.0);
  }
  let linear = select(in.value, in.flat_value, u.per_cell == 1u);
  let t = clamp(log_place(linear, u.log_ratio), 0.0, 1.0);
  // entry k sits at the centre of texel k: t = 0 on the first, t = 1 on the last, linear between
  let x = (t * (ENTRIES - 1.0) + 0.5) / ENTRIES;
  var colour = textureSampleLevel(colormap, colormap_sampler, vec2f(x, 0.5), 0.0).rgb;
  var walls = in.walls;
  while (walls != 0u) {
    let k = firstTrailingBit(walls);
    colour = mix(colour, tints[k].rgb, u.tint);
    walls &= walls - 1u;
  }
  return vec4f(colour * in.light * u.opacity, u.opacity);
}

@fragment
fn fs_pick(in: Varyings) -> @location(0) vec2f {
  if (u.clip_side != 0.0 && in.removed >= 0.0) {
    discard;
  }
  return vec2f(in.position.z, select(0.0, 1.0, in.valid == 1u));
}
