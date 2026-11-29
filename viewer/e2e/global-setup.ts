// Once for all end-to-end tests and workers:
//
// - a store of `slidesim run` (the default lobule with the SPT model, 6 outputs over 10 min),
//   where the native binary exists (scripts/check.sh builds it). Its directory (holding
//   `result.zarr`) goes to the tests in `LOBULE_RUN_ENV`;
// - the live page, the lobule demo, as scripts/wasm/bundle.sh assembles it (the viewer's build
//   beside the browser build of slidesim), where the browser build exists (scripts/wasm/build.sh).
//   Its directory goes to the tests in `LIVE_BUNDLE_ENV`.
//
// Without the binary or the browser build the variable stays unset and the tests which need it
// are skipped.
import { spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

/** The environment variable which names the run's directory. */
export const LOBULE_RUN_ENV = 'SLIDESIM_VIEWER_LOBULE_RUN'

/** The environment variable which names the directory of the live page's bundle. */
export const LIVE_BUNDLE_ENV = 'SLIDESIM_VIEWER_LIVE_BUNDLE'

/** The output times of the run, s. */
export const LOBULE_TIMES = [0, 120, 240, 360, 480, 600]

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const SLIDESIM = join(REPO, 'target/release/slidesim')

/** What the bundle copies of the browser build (scripts/wasm/build.sh makes them). */
const BROWSER_BUILD = [
  'target/wasm/slidesim.wasm',
  'target/wasm/artifacts.env',
  'wasm/js/sbmlsim-core/compile.mjs',
].map((path) => join(REPO, path))

export default async function globalSetup(): Promise<() => Promise<void>> {
  const cleanups = await Promise.all([lobuleRun(), liveBundle()])
  return async () => {
    for (const cleanup of cleanups) await cleanup?.()
  }
}

/** The live page in a directory of its own, `undefined` without the browser build. */
async function liveBundle(): Promise<(() => Promise<void>) | undefined> {
  if (!BROWSER_BUILD.every((file) => existsSync(file))) return undefined
  const dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-live-'))
  const out = join(dir, 'lobule')
  const done = spawnSync(join(REPO, 'scripts/wasm/bundle.sh'), [out], {
    encoding: 'utf8',
    timeout: 180_000,
  })
  if (done.status !== 0) {
    await rm(dir, { recursive: true, force: true })
    throw new Error(`bundle.sh failed (${String(done.status)}):\n${done.stdout}\n${done.stderr}`)
  }
  process.env[LIVE_BUNDLE_ENV] = out
  return () => rm(dir, { recursive: true, force: true })
}

/** The store of `slidesim run`, `undefined` without the native binary. */
async function lobuleRun(): Promise<(() => Promise<void>) | undefined> {
  if (!existsSync(SLIDESIM)) return undefined
  const dir = await mkdtemp(join(tmpdir(), 'slidesim-viewer-lobule-'))
  const lobules = join(REPO, 'testdata/studies/lobules')
  const study = JSON.parse(await readFile(join(lobules, 'spt_quick.study.json'), 'utf8')) as {
    scene: string
    cells: { model: string }
    time: { end: number; outputs: number[] }
  }
  study.scene = join(lobules, study.scene)
  study.cells.model = join(lobules, study.cells.model)
  study.time.end = LOBULE_TIMES.at(-1) ?? 0
  study.time.outputs = LOBULE_TIMES
  const file = join(dir, 'run.study.json')
  await writeFile(file, JSON.stringify(study))
  const run = join(dir, 'run')
  const done = spawnSync(SLIDESIM, ['run', file, '--out', run], {
    encoding: 'utf8',
    timeout: 120_000,
    env: { ...process.env, HWLOC_COMPONENTS: '-gl' },
  })
  if (done.status !== 0) {
    await rm(dir, { recursive: true, force: true })
    throw new Error(`slidesim run failed (${String(done.status)}):\n${done.stdout}\n${done.stderr}`)
  }
  process.env[LOBULE_RUN_ENV] = run
  return () => rm(dir, { recursive: true, force: true })
}
