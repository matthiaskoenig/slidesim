// The inputs of the lobule demo: its scene, the 2D lobule of the panel's parameters (the `lobules`
// source of scene/1, built by `lobuleScene` of voxstrata.mjs) or one of the two 3D slabs, and the
// SPT study on it.
import DEMO_STUDY from './demo.study.json' with { type: 'json' }

/** The tag and map names of the demo's lobules: voxstrata fixes none. */
export const TAGS = {
  centre: 'central_wall',
  corner: 'portal_wall',
  outer: 'field_cut',
  area: 'tissue',
  zonation: 'zonation',
} as const

/** The parameters of `lobuleScene`. */
export interface LobuleParams {
  lobuleRadiusUm: number
  rings: number
  jitter: number
  seed: number
  centreRadiusUm: number
  cornerRadiusUm: number
  wallSizeUm: number
  interiorSizeUm: number
}

/** An input of the panel: its label, limits and default. */
export interface ParamSpec {
  id: keyof LobuleParams | 'minutes'
  label: string
  min: number
  max?: number
  step: number
  value: number
}

/** The inputs of the panel by group, with the defaults of the demo. */
export const PARAM_GROUPS: { legend: string; params: ParamSpec[] }[] = [
  {
    legend: 'Lobule',
    params: [
      { id: 'lobuleRadiusUm', label: 'Radius (µm)', min: 100, max: 600, step: 10, value: 300 },
      { id: 'rings', label: 'Rings', min: 0, max: 4, step: 1, value: 0 },
      { id: 'jitter', label: 'Jitter', min: 0, max: 0.25, step: 0.01, value: 0 },
      { id: 'seed', label: 'Seed', min: 0, step: 1, value: 0 },
      { id: 'centreRadiusUm', label: 'Central vein (µm)', min: 1, step: 1, value: 30 },
      { id: 'cornerRadiusUm', label: 'Portal veins (µm)', min: 1, step: 1, value: 25 },
    ],
  },
  {
    legend: 'Mesh',
    params: [
      { id: 'wallSizeUm', label: 'Wall size (µm)', min: 2, step: 1, value: 8 },
      { id: 'interiorSizeUm', label: 'Interior size (µm)', min: 2, step: 1, value: 30 },
    ],
  },
]

/** The simulated time: its input in the panel's Simulation group, beside the cores. */
export const MINUTES: ParamSpec = {
  id: 'minutes',
  label: 'Duration (min)',
  min: 1,
  max: 1440,
  step: 1,
  value: 30,
}

/** The slabs of the demo: one lobule in 3D, 75 µm high (the default) or 150 µm. */
export type SlabId = 'slab3d' | 'slab3d150'

/** The scenes of the demo: the lobule of the panel's parameters in 2D, or a slab in 3D. */
export type SceneId = 'lobule2d' | SlabId

/** The scenes in the order of the panel's control, beside the lobule's legend, with their names. */
export const SCENES: readonly { id: SceneId; label: string }[] = [
  { id: 'lobule2d', label: '2D' },
  { id: 'slab3d', label: '3D 75 µm' },
  { id: 'slab3d150', label: '3D 150 µm' },
]

/** Whether `scene` is a slab. */
export function isSlab(scene: SceneId): scene is SlabId {
  return scene !== 'lobule2d'
}

/** The scene of `?scene=` (`slab3d`, `slab3d150`), else the 2D lobule. */
export function sceneOf(text: string | undefined): SceneId {
  return SCENES.find((s) => s.id === text)?.id ?? 'lobule2d'
}

/**
 * The slab `height_um` high: one lobule of part A's 3D plan, as
 * testdata/studies/lobules3d/slab_h75.scene.json (75 µm) and slab.scene.json (150 µm) have it,
 * which a test holds these to.
 */
function slabScene(heightUm: number) {
  return {
    version: 'scene/1',
    dimension: 3,
    units: { length: 'um' },
    mesh: {
      format: 'lobules',
      lobule_radius_um: 300.0,
      rings: 0,
      jitter: 0.1,
      seed: 0,
      centre: { radius_um: 30.0, tag: TAGS.centre },
      corner: { radius_um: 25.0, tag: TAGS.corner },
      outer_tag: TAGS.outer,
      area_tag: TAGS.area,
      size: { wall_um: 20.0, interior_um: 50.0 },
      zonation: { map: TAGS.zonation },
      axial: { height_um: heightUm, spacing_um: 300.0 },
    },
  } as const
}

/** A slab of the demo, which the panel tells. */
export interface Slab {
  /** Its `scene/1`. */
  scene: ReturnType<typeof slabScene>
  /**
   * Its tetrahedra (its mesh, the same in every build: `wasm/host/tests/lobule3d.rs` and
   * `wasm/js/test/node.test.mjs` hold them to it).
   */
  tetrahedra: number
  /**
   * The wasm memory its run takes (GiB, the peak of a 30 min run in the browser): two fields at
   * about 24 kB per tetrahedron each, the memory of the solver natively too.
   */
  memoryGiB: number
}

/**
 * The memory (GiB) the default slab is held to (`HALF_CAP_BYTES` of wasm/host/tests/lobule3d.rs):
 * a browser may refuse to grow a wasm memory past it (some phones and tablets do), so a slab
 * which needs more says so in its hint.
 */
export const SMALL_MEMORY_GIB = 2

/**
 * The slabs: 75 µm high, the default, within `SMALL_MEMORY_GIB`, and part A's slab, 150 µm high,
 * which takes most of the 4 GiB of wasm32 and runs where the browser grows a memory that far.
 */
export const SLABS: Record<SlabId, Slab> = {
  slab3d: { scene: slabScene(75.0), tetrahedra: 32_035, memoryGiB: 1.8 },
  slab3d150: { scene: slabScene(150.0), tetrahedra: 63_974, memoryGiB: 3.6 },
}

/** The parameters of both slabs as the panel shows them (fixed: its inputs are disabled). */
export const SLAB_PARAMS: LobuleParams = {
  lobuleRadiusUm: SLABS.slab3d.scene.mesh.lobule_radius_um,
  rings: SLABS.slab3d.scene.mesh.rings,
  jitter: SLABS.slab3d.scene.mesh.jitter,
  seed: SLABS.slab3d.scene.mesh.seed,
  centreRadiusUm: SLABS.slab3d.scene.mesh.centre.radius_um,
  cornerRadiusUm: SLABS.slab3d.scene.mesh.corner.radius_um,
  wallSizeUm: SLABS.slab3d.scene.mesh.size.wall_um,
  interiorSizeUm: SLABS.slab3d.scene.mesh.size.interior_um,
}

/** Seconds between the output times (the frames). */
export const OUTPUT_EVERY_S = 60

/** The ids of the study's fields (S and P), in its order. */
export const FIELD_IDS = DEMO_STUDY.fields.map((f) => f.id)

/** The study by name on each scene, as the viewer's title shows it. */
export const STUDY_NAMES: Record<SceneId, string> = {
  lobule2d: 'SPT on the lobule',
  slab3d: 'SPT on the 75 µm slab',
  slab3d150: 'SPT on the 150 µm slab',
}

/**
 * The SPT study of the demo on the batched path (testdata/studies/lobules/spt_batched, its split
 * step 30 s, its time step 15 s), `minutes` long with an output every minute: `demo.study.json`
 * (the study without its end and output times, which the tests of the browser build read too)
 * with those.
 */
export function demoStudy(minutes: number): object {
  const end = minutes * 60
  const outputs: number[] = []
  for (let t = 0; t < end; t += OUTPUT_EVERY_S) outputs.push(t)
  outputs.push(end)
  return { ...DEMO_STUDY, time: { end, ...DEMO_STUDY.time, outputs } }
}
