// The inputs of the lobule demo: the parameters of a parametric liver lobule (the `lobules`
// source of scene/1, built by `lobuleScene` of slidesim.mjs) and the SPT study on it.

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

/** Seconds between the output times (the frames). */
export const OUTPUT_EVERY_S = 60

/** The fields of the study, S and P, with their concentration at the portal walls (mM). */
const PORTAL_MM: Record<string, number> = { S: 5.0, P: 0.0 }

/** The ids of the study's fields, in its order. */
export const FIELD_IDS = Object.keys(PORTAL_MM)

/** The study by name, as the viewer's title shows it. */
export const STUDY_NAME = 'SPT on the lobule'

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
