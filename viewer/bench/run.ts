// The 3D renderer benchmark (bench/README.md): writes the Kuhn box stores
// (scripts/fixture-result.ts `fixtureBox3d`) once into a cache directory, serves them, serves the
// bench page with the Vite dev server, and runs each candidate in a fresh Chromium on each WebGPU
// adapter asked for; prints the medians and writes every sample as JSON. Local only: the numbers
// depend on the machine, CI runs none of it.
//
//   node bench/run.ts [--backends hardware,swiftshader] [--n 70,55] [--candidates A,B,C,C-webgpu]
//                     [--loads 20] [--repeats 20] [--moves 50] [--out results.json] [--cache DIR]
//                     [--shots DIR (the last frame of each candidate)]
import { existsSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { loadavg, tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { chromium, type Browser } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'
import { fixtureBox3d } from '../scripts/fixture-result.ts'
import { serve, type Served } from '../scripts/serve.ts'
import type { BenchConfig, BenchResult, CandidateName } from './slice.ts'

const VIEWER = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const PORT = 5187
const COMMON = ['--js-flags=--expose-gc', '--enable-precise-memory-info']
/** The flags of each adapter: the machine's GPU, or SwiftShader as in CI (playwright.config.ts). */
const BACKENDS: Record<string, string[]> = {
  hardware: [
    '--enable-unsafe-webgpu',
    '--enable-features=Vulkan',
    '--use-angle=vulkan',
    '--ignore-gpu-blocklist',
  ],
  swiftshader: [
    '--enable-unsafe-webgpu',
    '--use-webgpu-adapter=swiftshader',
    '--use-angle=swiftshader',
    '--enable-features=Vulkan',
    '--use-vulkan=swiftshader',
  ],
}

const { values: args } = parseArgs({
  options: {
    backends: { type: 'string', default: 'hardware,swiftshader' },
    n: { type: 'string', default: '70,55' },
    candidates: { type: 'string', default: 'A,B,C,C-webgpu' },
    loads: { type: 'string', default: '20' },
    repeats: { type: 'string', default: '20' },
    moves: { type: 'string', default: '50' },
    out: { type: 'string', default: 'bench-results.json' },
    cache: { type: 'string', default: join(tmpdir(), 'voxstrata-bench-box3d') },
    shots: { type: 'string' },
  },
})

const list = (s: string) => s.split(',').filter(Boolean)

let browser: Browser | undefined
let vite: ViteDevServer | undefined
let served: Served | undefined

async function close(): Promise<void> {
  await browser?.close().catch(() => undefined)
  browser = undefined
  await vite?.close()
  vite = undefined
  await served?.close()
  served = undefined
}

for (const signal of ['SIGINT', 'SIGTERM'] as const) {
  process.on(signal, () => {
    void close().finally(() => process.exit(130))
  })
}

const median = (xs: number[]) => {
  const s = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b)
  if (s.length === 0) return NaN
  const m = s.length >> 1
  return s.length % 2 ? (s[m] ?? NaN) : ((s[m - 1] ?? 0) + (s[m] ?? 0)) / 2
}
const quantile = (xs: number[], q: number) => {
  const s = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b)
  return s[Math.min(s.length - 1, Math.floor(q * s.length))] ?? NaN
}
const ms = (x: number) => (Number.isFinite(x) ? x.toFixed(x < 10 ? 2 : 1) : '-')
const mb = (x: number) => (Number.isFinite(x) ? (x / 2 ** 20).toFixed(0) : '-')

async function main(): Promise<void> {
  const sizes = list(args.n).map(Number)
  const stores = new Map<number, string>()
  for (const n of sizes) {
    const dir = join(args.cache, `n${String(n)}`)
    if (!existsSync(join(dir, 'result.zarr', 'zarr.json'))) {
      process.stdout.write(`writing the store n = ${String(n)} into ${dir} ...\n`)
      await fixtureBox3d(dir, { n, times: [0, 60, 120, 180], written: 4 })
    }
    stores.set(n, dir)
  }
  served = await serve(args.cache)
  vite = await createServer({
    root: VIEWER,
    configFile: join(VIEWER, 'vite.config.ts'),
    logLevel: 'warn',
    server: { host: '127.0.0.1', port: PORT, strictPort: true },
    // vtk.js pre-bundled before the page loads (not found later, which reloads the page)
    optimizeDeps: { entries: ['bench/slice.html'] },
  })
  await vite.listen()
  const results: (BenchResult & { backend: string; n: number; load1: [number, number] })[] = []
  for (const backend of list(args.backends)) {
    for (const n of sizes) {
      for (const candidate of list(args.candidates) as CandidateName[]) {
        const config: BenchConfig = {
          store: `${served.url}n${String(n)}/result.zarr`,
          candidate,
          loads: Number(args.loads),
          repeats: Number(args.repeats),
          moves: Number(args.moves),
        }
        const before = loadavg()[0] ?? NaN
        browser = await chromium.launch({ args: [...(BACKENDS[backend] ?? []), ...COMMON] })
        try {
          const page = await browser.newPage({ viewport: { width: 820, height: 1240 } })
          page.on('console', (m) => {
            if (m.type() === 'error' || m.type() === 'warning') {
              process.stderr.write(`[${backend} n${String(n)} ${candidate}] ${m.text()}\n`)
            }
          })
          page.on('pageerror', (e) => {
            process.stderr.write(`[${backend} n${String(n)} ${candidate}] ${e.message}\n`)
          })
          await page.goto(`http://127.0.0.1:${String(PORT)}/bench/slice.html`)
          await page.waitForFunction(() => 'bench' in window)
          const result = await page.evaluate((c) => window.bench.run(c), config)
          results.push({ ...result, backend, n, load1: [before, loadavg()[0] ?? NaN] })
          if (args.shots) {
            await mkdir(args.shots, { recursive: true })
            await page.locator(candidate.startsWith('C') ? '#vtk' : '#gpu').screenshot({
              path: join(args.shots, `${backend}-n${String(n)}-${candidate}.png`),
            })
          }
          process.stdout.write(
            `${backend} n=${String(n)} ${candidate}: move ${ms(median(result.move))} ms, ` +
              `first ${ms(median(result.first))}, load ${ms(median(result.load))}, ` +
              `step ${ms(median(result.step))}, pan ${ms(median(result.pan))}\n`,
          )
        } catch (error) {
          process.stderr.write(`${backend} n=${String(n)} ${candidate} failed: ${String(error)}\n`)
        } finally {
          await browser.close()
          browser = undefined
        }
      }
    }
  }
  await writeFile(args.out, JSON.stringify(results, null, 1))
  const rows = results.map((r) =>
    [
      r.backend,
      `${(r.tetrahedra / 1e6).toFixed(2)}e6`,
      r.candidate,
      ms(median(r.load)),
      ms(median(r.first)),
      ms(median(r.move)),
      ms(quantile(r.move, 0.9)),
      ms(median(r.sliceOnly)),
      ms(median(r.step)),
      ms(median(r.cellStep)),
      ms(median(r.pan)),
      mb(r.heap),
      mb(r.workerBytes),
      mb(r.gpu),
      r.fitted ? 'yes' : 'NO',
      (r.area / 360000).toFixed(6),
      r.valueError.toExponential(1),
      r.load1.map((x) => x.toFixed(1)).join(' to '),
    ].join(' | '),
  )
  const columns = [
    'adapter',
    'tets',
    'cand.',
    'load',
    'first slice',
    'slider move',
    'move p90',
    'slice alone',
    'time step',
    'cell step',
    'pan',
    'heap MB',
    'worker MB',
    'GPU MB',
    'fitted',
    'area / L^2',
    'value err',
    'load (1 min)',
  ]
  process.stdout.write(
    [
      `| ${columns.join(' | ')} |`,
      `|${columns.map(() => '---|').join('')}`,
      ...rows.map((r) => `| ${r} |`),
    ].join('\n') + '\n',
  )
  const adapters = new Map(
    results.map((r) => [r.backend, `${JSON.stringify(r.adapter)} / ${r.webgl}`]),
  )
  for (const [backend, adapter] of adapters) process.stdout.write(`${backend}: ${adapter}\n`)
  // the CPUs the run was confined to, as the launcher passes them (docs/development.md)
  process.stdout.write(`CPUs: ${process.env.PROC_CPUS ?? 'all'}\n`)
}

main()
  .catch((error: unknown) => {
    process.stderr.write(`${String(error)}\n`)
    process.exitCode = 1
  })
  .finally(() => close())
