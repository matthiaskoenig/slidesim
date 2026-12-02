// The inputs of the lobule demo: its scene, the 2D lobule of the panel's parameters (the `lobules`
// source of scene/1, built by `lobuleScene` of slidesim.mjs) or the 3D slab, and the SPT study on
// it.

/** The tag and map names of the demo's lobules: slidesim fixes none. */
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

/** The scenes of the demo: the lobule of the panel's parameters in 2D, or the slab in 3D. */
export type SceneId = 'lobule2d' | 'slab3d'

/** The scenes in the order of the panel's control, beside the lobule's legend, with their names. */
export const SCENES: readonly { id: SceneId; label: string }[] = [
  { id: 'lobule2d', label: '2D' },
  { id: 'slab3d', label: '3D slab' },
]

/** The scene of `?scene=` (`slab3d`), else the 2D lobule. */
export function sceneOf(text: string | undefined): SceneId {
  return text === 'slab3d' ? 'slab3d' : 'lobule2d'
}

/**
 * The slab: one lobule of part A's 3D plan (testdata/studies/lobules3d/slab_h75.scene.json, which
 * a test holds this to), 75 µm high, 32,035 tetrahedra. Half the height of part A's slab
 * (`slab.scene.json`, 63,974 tetrahedra), whose run with the demo's two fields would take about
 * 3.6 GiB, past the 2 GiB the browser build is held to.
 */
export const SLAB_SCENE = {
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
    axial: { height_um: 75.0, spacing_um: 300.0 },
  },
} as const

/** The slab's parameters as the panel shows them (fixed: its inputs are disabled). */
export const SLAB_PARAMS: LobuleParams = {
  lobuleRadiusUm: SLAB_SCENE.mesh.lobule_radius_um,
  rings: SLAB_SCENE.mesh.rings,
  jitter: SLAB_SCENE.mesh.jitter,
  seed: SLAB_SCENE.mesh.seed,
  centreRadiusUm: SLAB_SCENE.mesh.centre.radius_um,
  cornerRadiusUm: SLAB_SCENE.mesh.corner.radius_um,
  wallSizeUm: SLAB_SCENE.mesh.size.wall_um,
  interiorSizeUm: SLAB_SCENE.mesh.size.interior_um,
}

/** Seconds between the output times (the frames). */
export const OUTPUT_EVERY_S = 60

/** The fields of the study, S and P, with their concentration at the portal walls (mM). */
const PORTAL_MM: Record<string, number> = { S: 5.0, P: 0.0 }

/** The ids of the study's fields, in its order. */
export const FIELD_IDS = Object.keys(PORTAL_MM)

/** The study by name on each scene, as the viewer's title shows it. */
export const STUDY_NAMES: Record<SceneId, string> = {
  lobule2d: 'SPT on the lobule',
  slab3d: 'SPT on the slab',
}

/**
 * The SPT study of the lobule on the batched path (testdata/studies/lobules/spt_batched),
 * `minutes` long with an output every minute.
 */
export function demoStudy(minutes: number): object {
  const end = minutes * 60
  const outputs: number[] = []
  for (let t = 0; t < end; t += OUTPUT_EVERY_S) outputs.push(t)
  outputs.push(end)
  const field = (id: string, dirichlet: number) => ({
    id,
    diffusion: 700.0,
    decay: 0.0,
    source: 0.0,
    porosity: 0.15,
    advection: true,
    initial: 0.0,
    boundaries: [{ tag: 'portal_wall', dirichlet }],
  })
  return {
    version: 'study/1',
    scene: 'scene.json',
    fields: FIELD_IDS.map((id) => field(id, PORTAL_MM[id] ?? 0)),
    perfusion: {
      viscosity: 0.0024,
      k_along: 0.0156,
      k_across: 0.0175,
      direction: { map: 'zonation', g0: 0.00043 },
      boundaries: [
        { tag: 'portal_wall', pressure: 390.0 },
        { tag: 'central_wall', pressure: 0.0 },
      ],
    },
    cells: {
      model: 'spt_liver_cell.xml',
      solver: 'batched',
      time_unit_s: 60.0,
      species: [
        { species: 'S_ext', field: 'S' },
        { species: 'P_ext', field: 'P' },
      ],
      volumes: { blood: 'Vext', cells: 'Vli' },
      parameters: [
        { id: 'pattern', value: 7 },
        {
          id: 'position',
          value: {
            map: 'zonation',
            points: [
              [0, 0],
              [1, 1],
            ],
          },
        },
        {
          id: 'protein_ext',
          value: {
            map: 'zonation',
            points: [
              [0, 0.1],
              [1, 1],
            ],
          },
        },
      ],
      split_step: 30.0,
      outputs: ['protein'],
    },
    solver: { linear_rtol: 1e-6 },
    time: { end, dt: 15.0, adaptive: false, outputs },
    mesh: { refinements: 0 },
  }
}
