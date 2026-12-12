// Once for all end-to-end tests and workers: two stores of `voxstrata run`, where the native
// binary exists (scripts/check.sh builds it), made side by side: the default lobule with the SPT
// model (6 outputs over 10 min) and the tiny 3D lobule (testdata/studies/lobules3d/spt.study.json,
// 3 outputs over 30 min). Their directories (holding `result.zarr`) go to the tests in
// `LOBULE_RUN_ENV` and `LOBULE3D_RUN_ENV`; without the binary the variables stay unset and the
// tests which need the stores are skipped. The timing gates (`npm run e2e:perf`) need neither:
// `VOXSTRATA_VIEWER_NO_RUNS` set, nothing is run.
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

/** The environment variable which names the run's directory. */
export const LOBULE_RUN_ENV = 'VOXSTRATA_VIEWER_LOBULE_RUN'

/** The output times of the run, s. */
export const LOBULE_TIMES = [0, 120, 240, 360, 480, 600]

/** The environment variable which names the 3D run's directory. */
export const LOBULE3D_RUN_ENV = 'VOXSTRATA_VIEWER_LOBULE3D_RUN'

/** The output times of the 3D run, s. */
export const LOBULE3D_TIMES = [0, 900, 1800]

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const VOXSTRATA = join(REPO, 'target/release/voxstrata')

interface Study {
  scene: string
  cells: { model: string }
  time: { end: number; outputs: number[] }
}

/**
 * The study `file` of `dir` with its paths absolute and the output times `times`, written to
 * `path`.
 */
async function study(dir: string, file: string, times: number[], path: string): Promise<void> {
  const s = JSON.parse(await readFile(join(dir, file), 'utf8')) as Study
  s.scene = join(dir, s.scene)
  s.cells.model = join(dir, s.cells.model)
  s.time.end = times.at(-1) ?? 0
  s.time.outputs = times
  await writeFile(path, JSON.stringify(s))
}

/** `voxstrata run <file> --out <out>`; rejects with its output when it fails. */
function run(file: string, out: string): Promise<void> {
  return new Promise((done, fail) => {
    const child = spawn(VOXSTRATA, ['run', file, '--out', out], {
      env: { ...process.env, HWLOC_COMPONENTS: '-gl' },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let output = ''
    const keep = (chunk: Buffer) => (output += chunk.toString())
    child.stdout.on('data', keep)
    child.stderr.on('data', keep)
    const timer = setTimeout(() => child.kill(), 180_000)
    child.on('close', (status) => {
      clearTimeout(timer)
      if (status === 0) done()
      else fail(new Error(`voxstrata run failed (${String(status)}):\n${output}`))
    })
  })
}

export default async function globalSetup(): Promise<(() => Promise<void>) | undefined> {
  if (!existsSync(VOXSTRATA) || process.env.VOXSTRATA_VIEWER_NO_RUNS) return undefined
  const dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-lobule-'))
  const studies = join(REPO, 'testdata/studies')
  const flat = join(dir, 'run.study.json')
  const tiny = join(dir, 'run3d.study.json')
  try {
    await study(join(studies, 'lobules'), 'spt_quick.study.json', LOBULE_TIMES, flat)
    await study(join(studies, 'lobules3d'), 'spt.study.json', LOBULE3D_TIMES, tiny)
    // both to their end, so that none outlives a failure of the other
    const runs = await Promise.allSettled([
      run(flat, join(dir, 'run')),
      run(tiny, join(dir, 'run3d')),
    ])
    for (const r of runs) if (r.status === 'rejected') throw r.reason
  } catch (error) {
    await rm(dir, { recursive: true, force: true })
    throw error
  }
  process.env[LOBULE_RUN_ENV] = join(dir, 'run')
  process.env[LOBULE3D_RUN_ENV] = join(dir, 'run3d')
  return () => rm(dir, { recursive: true, force: true })
}
