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
const NEW_TIME_COARSE_MS = 100
const NEW_TIME_FULL_MS = 1000
const SLICE_COARSE_MS = 50
const SLICE_FULL_MS = 500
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
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.floor((sorted.length - 1) / 2)] ?? NaN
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

      // turning: a step per frame, the frames' times from their start to the GPU done
      const before = await page.evaluate(() => window.voxelViewer?.stats()?.frameMs.length ?? 0)
      await page.evaluate(async () => {
        for (let k = 0; k < 90; k++) {
          window.voxelViewer?.turn(2)
          await new Promise((done) => requestAnimationFrame(done))
        }
      })
      const turned = await page.evaluate(
        (n) => (window.voxelViewer?.stats()?.frameMs ?? []).slice(n),
        before,
      )
      gate(median(turned), TURN_MS, `turning, 4 panels (median of ${String(turned.length)} frames)`)

      // a new time: coarse, then everything wanted
      await page.evaluate(() => window.voxelViewer?.setTime(120))
      gate(await until(page, { shownAt: 120 }, 30_000), NEW_TIME_COARSE_MS, 'new time, coarse')
      const before2 = await page.evaluate(() => window.voxelViewer?.stats()?.brickMs.length ?? 0)
      const full = await until(page, 'loaded', 60_000)
      const b = (await page.evaluate(() => window.voxelViewer?.stats()?.brickMs ?? []))
        .slice(before2)
        .sort((x, y) => x - y)
      console.log(
        `new time: ${String(b.length)} bricks, median ${String(b[Math.floor(b.length / 2)])} ms`,
      )
      gate(full, NEW_TIME_FULL_MS, 'new time, full')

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
