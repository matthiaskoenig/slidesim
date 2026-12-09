// The voxel viewer's timing gates (docs/superpowers/specs/2026-12-09-voxel-viewer-design.md,
// "Budgets and gates"), on this machine's GPU, on the stores of a hepatobiliary run read from a
// local server: `SLIDESIM_VOXEL_STORE` (the run of set 10 at 200 um, 8.4 GB; default its place in
// /datam2/workspaces/slidesim-bile-runs) and, when set, `SLIDESIM_VOXEL_STORE_100` (100 um, 20 GB).
// Skipped where a store is not there. On SwiftShader the numbers are printed, not gated.
import { existsSync } from 'node:fs'
import { dirname } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { serve, type Served } from '../scripts/serve'
import { launchChromium } from './gpu-browser'

const STORE_200 =
  process.env.SLIDESIM_VOXEL_STORE ?? '/datam2/workspaces/slidesim-bile-runs/bile-200um/result.zarr'
const STORE_100 = process.env.SLIDESIM_VOXEL_STORE_100

const FIRST_PICTURE_MS = 1000
const TURN_MS = 16
/**
 * The turning's warm-up, its first frames until no brick is loading (the coarser levels a moving
 * view draws arrive meanwhile): the 90th percentile of their times, a looser bound (on this
 * machine's integrated GPU about 30 to 34 ms over about 40 frames, the machine loaded).
 */
const TURN_WARMUP_P90_MS = 60
/** The most frames of the warm-up. */
const TURN_WARMUP_FRAMES = 600
const NEW_TIME_COARSE_MS = 100
const NEW_TIME_FULL_MS = 1000
/** The times stepped to, three for the best of (not the next time: the viewer prefetches it). */
const NEW_TIMES = [120, 60, 150]
const SLICE_COARSE_MS = 50
const SLICE_FULL_MS = 500
const ISO_CHANGE_MS = 200
const ATLAS_MIB = 256

/** Four panels: the volume and three slices of the agent in blood, cells, bile and the MRI. */
function view(dims: [number, number, number], voxelUm: number): object {
  const centre = dims.map((d) => (d * voxelUm) / 2)
  return {
    stores: [],
    time: 60,
    slice: centre,
    panels: [
      { store: 0, image: 'ged', view: 'volume', axis: 2, colormap: 'viridis' },
      { store: 0, image: 'cells.ged', view: 'slice', axis: 2, colormap: 'viridis' },
      { store: 0, image: 'ged_bile', view: 'slice', axis: 1, colormap: 'magma' },
      { store: 0, image: 'mri', view: 'slice', axis: 0, colormap: 'grey' },
    ],
  }
}

function median(values: number[]): number {
  return percentile(values, 0.5)
}

/** The value of `values` at fraction `q` of them, sorted (the lower of two). */
function percentile(values: number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.floor((sorted.length - 1) * q)] ?? NaN
}

/**
 * Turns the camera by 2 degrees a frame, for `frames` frames, or (`until loaded`) until no brick
 * is loading (at most `TURN_WARMUP_FRAMES`); the times of the frames drawn meanwhile, from their
 * start to the GPU done.
 */
async function turnFrames(page: Page, frames: number | 'until loaded'): Promise<number[]> {
  const before = await page.evaluate(() => window.voxelViewer?.stats()?.frameMs.length ?? 0)
  await page.evaluate(
    async ({ frames, most }) => {
      for (let k = 0; k < (frames === 'until loaded' ? most : frames); k++) {
        window.voxelViewer?.turn(2)
        await new Promise((done) => requestAnimationFrame(done))
        if (frames === 'until loaded' && k > 0 && window.voxelViewer?.stats()?.loading === 0) break
      }
    },
    { frames, most: TURN_WARMUP_FRAMES },
  )
  // the last frames' GPU work done
  await page.evaluate(() => new Promise((done) => setTimeout(done, 100)))
  return page.evaluate((n) => (window.voxelViewer?.stats()?.frameMs ?? []).slice(n), before)
}

/** What the gates wait for in the page. */
type Until = 'ready' | 'first picture' | 'loaded' | { shownAt: number }

/** Waits until `what` holds in the page; the ms it took, measured in the page. */
async function until(page: Page, what: Until, timeout: number): Promise<number> {
  return page.evaluate(
    async ({ what, timeout }) => {
      const holds = (): boolean => {
        const v = window.voxelViewer
        if (what === 'ready') return v?.ready === true
        const s = v?.stats()
        if (what === 'first picture') return s?.firstPicture !== undefined
        if (what === 'loaded') return s?.loading === 0
        return v?.shownAt(what.shownAt) === true
      }
      const start = performance.now()
      while (!holds()) {
        if (performance.now() - start > timeout) {
          throw new Error(`${JSON.stringify(what)}: not within ${String(timeout)} ms`)
        }
        await new Promise((done) => requestAnimationFrame(done))
      }
      return performance.now() - start
    },
    { what, timeout },
  )
}

for (const [name, store] of [
  ['200 um', STORE_200],
  ['100 um', STORE_100],
] as const) {
  test(`the voxel viewer's gates on the bile run at ${name}`, async ({ baseURL }) => {
    test.skip(!store || !existsSync(store), `no store at ${String(store)}`)
    if (!store) return
    test.setTimeout(600_000)
    const server: Served = await serve(dirname(store))
    const { browser, adapter, hardware } = await launchChromium(
      `${baseURL ?? ''}/e2e/harness/slice.html`,
    )
    const gate = (value: number, budget: number, what: string): void => {
      console.log(
        `${what} (${name}; ${adapter ?? 'no adapter'}): ${value.toFixed(1)} ms, budget ${String(budget)} ms`,
      )
      if (hardware) expect(value, what).toBeLessThan(budget)
    }
    try {
      const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
      const errors: string[] = []
      page.on('pageerror', (error) => errors.push(String(error)))
      const meta = JSON.parse(
        await (await fetch(`${server.url}${store.split('/').at(-1) ?? ''}/zarr.json`)).text(),
      ) as {
        attributes: { slidesim: { grid: { dims: [number, number, number]; voxel_um: number } } }
      }
      const { dims, voxel_um } = meta.attributes.slidesim.grid
      const url = `${server.url}${store.split('/').at(-1) ?? ''}`
      await page.goto(
        `${baseURL ?? ''}/voxel.html?store=${encodeURIComponent(url)}&budget=${String(ATLAS_MIB)}&v=${encodeURIComponent(JSON.stringify(view(dims, voxel_um)))}`,
      )
      await until(page, 'ready', 60_000)
      await until(page, 'first picture', 60_000)
      const first = await page.evaluate(() => window.voxelViewer?.stats()?.firstPicture ?? NaN)
      gate(first, FIRST_PICTURE_MS, 'first picture')
      await until(page, 'loaded', 120_000)

      // turning: a step per frame, the frames' times from their start to the GPU done; first
      // until the bricks of the moving view have arrived (the warm-up, its own looser bound),
      // then 90 frames
      const warmup = await turnFrames(page, 'until loaded')
      console.log(`warm-up frames: ${warmup.map((ms) => ms.toFixed(0)).join(' ')}`)
      gate(
        percentile(warmup, 0.9),
        TURN_WARMUP_P90_MS,
        `turning's warm-up, 4 panels (p90 of ${String(warmup.length)} frames)`,
      )
      const turned = await turnFrames(page, 90)
      gate(median(turned), TURN_MS, `turning, 4 panels (median of ${String(turned.length)} frames)`)

      // a new time: coarse, then everything wanted; the fetches and the decoding run on the CPU,
      // so the best of three new times is gated (another process's burst is not the viewer's)
      const coarse: number[] = []
      const fulls: number[] = []
      for (const t of NEW_TIMES) {
        await page.evaluate((t) => window.voxelViewer?.setTime(t), t)
        coarse.push(await until(page, { shownAt: t }, 30_000))
        fulls.push(await until(page, 'loaded', 60_000))
        console.log(
          `new time ${String(t)}: coarse ${coarse.at(-1)?.toFixed(1) ?? ''} ms, full ${fulls.at(-1)?.toFixed(1) ?? ''} ms`,
        )
      }
      gate(Math.min(...coarse), NEW_TIME_COARSE_MS, 'new time, coarse (best of 3)')
      gate(Math.min(...fulls), NEW_TIME_FULL_MS, 'new time, full (best of 3)')

      // a slice moved by a third of the grid: the first frame drawn after the move, then until
      // everything it wants has arrived, both from the move
      const moved = await page.evaluate(
        async (um) => {
          const v = window.voxelViewer
          if (!v) throw new Error('no viewer')
          const frames = v.stats()?.frames ?? 0
          const start = performance.now()
          v.setSlice(2, um)
          while ((v.stats()?.frames ?? 0) <= frames)
            await new Promise((done) => requestAnimationFrame(done))
          const first = performance.now() - start
          await new Promise((done) => requestAnimationFrame(done))
          while ((v.stats()?.loading ?? 0) > 0)
            await new Promise((done) => requestAnimationFrame(done))
          return { first, full: performance.now() - start }
        },
        (dims[2] * voxel_um) / 3,
      )
      gate(moved.first, SLICE_COARSE_MS, 'slice move, first frame')
      gate(moved.full, SLICE_FULL_MS, 'slice move, full')

      // iso-surfaces: the volume panel turned into an iso view, its level's bricks loaded; then
      // new values on the resident bricks, from the change to the surfaces built (best of 3)
      await page.evaluate(() => window.voxelViewer?.setPanel(0, { view: 'iso' }))
      await page.waitForFunction(() => window.voxelViewer?.stats()?.iso !== undefined, null, {
        timeout: 60_000,
      })
      await until(page, 'loaded', 60_000)
      const [lo, hi] = (await page.evaluate(() => window.voxelViewer?.rangeOf(0))) ?? [0, 1]
      const changes: number[] = []
      for (const k of [1, 2, 3]) {
        const values = [lo + ((hi - lo) * k) / 5, lo + ((hi - lo) * (k + 1)) / 5]
        changes.push(
          await page.evaluate(async (values) => {
            const v = window.voxelViewer
            if (!v) throw new Error('no viewer')
            const start = performance.now()
            v.setPanel(0, { iso: values })
            const key = JSON.stringify(values)
            while (!(v.stats()?.iso?.key ?? '').includes(key)) {
              if (performance.now() - start > 30_000) throw new Error('no iso build')
              await new Promise((done) => requestAnimationFrame(done))
            }
            return performance.now() - start
          }, values),
        )
      }
      const iso = await page.evaluate(() => window.voxelViewer?.stats()?.iso)
      console.log(
        `iso: level ${String(iso?.level)}, builds ${changes.map((c) => c.toFixed(1)).join(', ')} ms`,
      )
      gate(Math.min(...changes), ISO_CHANGE_MS, 'iso change (best of 3)')

      const stats = await page.evaluate(() => window.voxelViewer?.stats())
      const bricks = [...(stats?.brickMs ?? [])].sort((a, b) => a - b)
      console.log(
        `bricks: ${String(bricks.length)} timed, median ${String(bricks[Math.floor(bricks.length / 2)])} ms, p90 ${String(bricks[Math.floor(0.9 * bricks.length)])} ms`,
      )
      expect(stats?.atlasBytes).toBeLessThanOrEqual(ATLAS_MIB * 1024 ** 2)
      console.log(
        `atlas ${String((stats?.atlasBytes ?? 0) / 1024 ** 2)} MiB, resident ${String(stats?.resident)}`,
      )
      expect(errors).toEqual([])
      await page.close()
    } finally {
      await browser.close()
      await server.close()
    }
  })
}

test('flow_lines_from_256_seeds_take_under_200_ms', async ({ baseURL }) => {
  // the harness's uniform channel (e2e/harness/voxel-flow.ts), 16 x 16 seeds on a plane, 256
  // steps each (half each way): from the trace's start to its lines read back
  test.setTimeout(120_000)
  const { browser, adapter, hardware } = await launchChromium(
    `${baseURL ?? ''}/e2e/harness/slice.html`,
  )
  try {
    const page = await browser.newPage()
    await page.goto(`${baseURL ?? ''}/e2e/harness/voxel-flow.html`)
    await page.waitForFunction(() => 'voxelFlow' in window)
    await page.evaluate(() => window.voxelFlow.init([2, 1, 0.5]))
    const seeds: number[] = []
    for (let j = 0; j < 16; j++)
      for (let i = 0; i < 16; i++) seeds.push(4 + 7.5 * i, 2 + 3.75 * j, 4)
    const times: number[] = []
    for (let round = 0; round < 3; round++) {
      times.push((await page.evaluate((s) => window.voxelFlow.trace(s, 256, 0.5), seeds)).ms)
    }
    const best = Math.min(...times)
    console.log(
      `flow lines, 256 seeds (${adapter ?? 'no adapter'}): ${times.map((t) => t.toFixed(1)).join(', ')} ms, budget 200 ms`,
    )
    if (hardware) expect(best).toBeLessThan(200)
  } finally {
    await browser.close()
  }
})
