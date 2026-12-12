// The timing gates of the 3D view (local only: `npm run e2e:perf`, which scripts/check.sh runs and
// the CI viewer job does not), on the machine's GPU (e2e/gpu-browser.ts; on SwiftShader the
// numbers are printed and not gated):
//
// - turning the seven lobules (testdata/studies/lobules3d/perfusion.study.json, 451,779
//   tetrahedra, the largest example) in the viewer's page: a frame within 16 ms, the median of 60
//   frames of a turn by the arrow key, one per animation frame as a drag gives them, after 10
//   which warm it up, each timed from the start of its work to the GPU having done it
//   (`renderer3dStats().frameMs`); the intervals of the animation frames are printed beside.
//   The store is a run of voxstrata kept outside the repository, at `VOXSTRATA_PERF_LOBULES7`
//   (default ~/results/voxstrata/lobules7-h150-308f3c9/result.zarr): without it the gate is
//   skipped, saying so;
// - a move of the clip plane on 10^6 tetrahedra (the Kuhn box of the 3D fixture, n = 55: 998,250)
//   drawn within 100 ms, from the slider's input to the frame on the screen, as the slice's gate
//   (slice.perf.ts);
// - in the iso mode on 10^6 tetrahedra: a change of an iso level, and a new time (its values
//   loaded once before), drawn within 200 ms, from the input to the frame of the iso-surfaces on
//   the screen;
// - in the volume mode on 10^6 tetrahedra, at opacity 100 % and 5 %: a new time (its values
//   loaded once before) drawn within 500 ms, from the input to the frame of its cloud on the
//   screen (the values resampled into the texture and ray marched); a frame of a turn at 5 %
//   (each ray through the whole box; the coarse frames of a moving view) within 33 ms, also at
//   2e6; turning the seven lobules in the volume mode printed;
// - 2e6 tetrahedra (n = 70: 2,058,000): turning, the clip, the iso and the volume mode, printed,
//   but the volume's turn.
//
// Each gated time is measured on a GPU the other processes leave alone (gpu-share.ts).
import { existsSync } from 'node:fs'
import { mkdtemp, rm } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { BOX3D_SIDE, fixtureBox3d } from '../scripts/fixture-result'
import { serve, type Served } from '../scripts/serve'
import { launchChromium } from './gpu-browser'
import { gateMessage, QuietGpu } from './gpu-share'

/** The store of the seven lobules. */
const LOBULES7 =
  process.env.VOXSTRATA_PERF_LOBULES7 ??
  join(homedir(), 'results/voxstrata/lobules7-h150-308f3c9/result.zarr')
/** The frames of a turn timed, after those which warm it up; the gate on their median, ms. */
const FRAMES = 60
const WARM = 10
const TURN_GATE_MS = 16
/** The clip moves measured, and the gate on their median, ms. */
const MOVES = 21
const CLIP_GATE_MS = 100
/** The iso level changes and new times measured, and the gate on their medians, ms. */
const ISO_CHANGES = 15
const ISO_GATE_MS = 200
/** The gate on the median of the volume mode's new times, ms. */
const VOLUME_GATE_MS = 500
/** The gate on the median frame of a turn of the volume at 5 % opacity (a moving view), ms. */
const VOLUME_TURN_GATE_MS = 33
/** Cubes per side of the boxes: 10^6 and 2e6 tetrahedra. */
const MILLION = 55
const TWO_MILLION = 70

let dir: string
let server: Served

test.beforeAll(async () => {
  test.setTimeout(600_000)
  dir = await mkdtemp(join(tmpdir(), 'voxstrata-viewer-perf3d-'))
  for (const n of [MILLION, TWO_MILLION]) {
    // two times: the iso mode's new time
    await fixtureBox3d(join(dir, `box${String(n)}`), { n, times: [0, 60], written: 2 })
  }
  server = await serve(dir)
})

test.afterAll(async () => {
  await server.close()
  await rm(dir, { recursive: true, force: true })
})

/** Median and 95th percentile of `times`, and all of them, ms. */
function summary(times: number[]): { median: number; p95: number; text: string } {
  const sorted = [...times].sort((a, b) => a - b)
  const at = (q: number) => sorted[Math.floor(q * (sorted.length - 1))] ?? NaN
  const [median, p95] = [at(0.5), at(0.95)]
  return {
    median,
    p95,
    text: `median ${median.toFixed(1)} ms, p95 ${p95.toFixed(1)} ms (${String(times.length)})`,
  }
}

/** Notes on the test that it ran on SwiftShader, whose times are not those of a GPU. */
function swiftShader(): void {
  test.info().annotations.push({
    type: 'backend',
    description: 'SwiftShader: no GPU found (or VOXSTRATA_PERF_BACKEND=swiftshader), not gated',
  })
}

/** A gate of `ms` not held on SwiftShader: said in the log and on the test. */
function notGated(ms: number): void {
  console.log(`not gated: the ${String(ms)} ms are those of a GPU`)
  swiftShader()
}

/** Opens the viewer's page on `store` in the 3D view, until its first frame is drawn. */
async function open3d(page: Page, base: string, store: string, query = ''): Promise<void> {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(String(error)))
  await page.goto(`${base}/?result=${encodeURIComponent(store)}&view=3d${query}`)
  const viewer = page.locator('.viewer')
  await expect(viewer).toHaveAttribute('data-drawn-slice', /^3d:/, { timeout: 180_000 })
  await expect(viewer).toHaveAttribute('data-busy', 'false', { timeout: 60_000 })
  expect(errors).toEqual([])
}

/** What a turn measured: the frames' times, and the intervals of the animation frames, ms. */
interface Turned {
  frames: number[]
  intervals: number[]
}

/**
 * Turns the view of the first panel by the arrow key, a step on each animation frame as a drag
 * does: `WARM` steps, until their frames are done, then `FRAMES` steps, whose frames' times
 * (from the start of their work to the GPU having done them) and animation frames' intervals it
 * gives, ms.
 */
async function turn(page: Page): Promise<Turned> {
  const cam = await page.locator('.view-panels').getAttribute('data-cam')
  const turned = await page.evaluate(
    async ({ count, warm }) => {
      const path = '/src/gpu3d/renderer3d.ts'
      const module = (await import(path)) as typeof import('../src/gpu3d/renderer3d')
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot
      const canvas = root?.querySelector('.mesh-view3d canvas')
      if (!canvas) throw new Error('no 3D canvas')
      const frame = () => new Promise<number>((done) => requestAnimationFrame(done))
      const task = () => new Promise((done) => setTimeout(done))
      /** Steps one per animation frame; the times of the animation frames. */
      const steps = async (n: number): Promise<number[]> => {
        const at: number[] = []
        for (let k = 0; k < n; k++) {
          // a step in a task after each frame, as the input events of a drag come: drawn in
          // the next animation frame
          at.push(await frame())
          await task()
          canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }))
        }
        return at
      }
      /** Waits until the frames drawn are done on the GPU: the frames timed then. */
      const done = async (): Promise<number> => {
        const end = performance.now() + 5_000
        let stats = module.renderer3dStats()
        while (stats.timed < stats.frames && performance.now() < end) {
          await frame()
          stats = module.renderer3dStats()
        }
        return stats.timed
      }
      await steps(warm)
      const start = await done()
      const at = await steps(count)
      const timed = (await done()) - start
      if (timed < count - 1) throw new Error(`${String(timed)} frames for ${String(count)} steps`)
      const stats = module.renderer3dStats()
      return {
        frames: stats.frameMs.slice(stats.frameMs.length - timed),
        intervals: at.slice(1).map((t, k) => t - (at[k] ?? t)),
      }
    },
    { count: FRAMES, warm: WARM },
  )
  // it turned
  await expect(page.locator('.view-panels')).not.toHaveAttribute('data-cam', cam ?? '')
  return turned
}

/**
 * Moves the clip plane of the box by the slider `MOVES` times: each from its input
 * to the frame of the new plane drawn, ms.
 */
function moveClip(page: Page): Promise<number[]> {
  return page.evaluate(
    async ({ moves, side }) => {
      const root = document.querySelector('voxstrata-viewer')?.shadowRoot
      const viewer = root?.querySelector('.viewer')
      const slider = root?.querySelector<HTMLInputElement>('input[aria-label="Slice position"]')
      if (!viewer || !slider) throw new Error('no viewer')
      const out: number[] = []
      for (let k = 0; k < moves; k++) {
        // from 1 % to 99 % of the side, between the layers of vertices, to 0.1 um
        const at = (0.01 + (0.98 * k) / (moves - 1)) * side + 0.37
        const position = Math.round(at * 10) / 10
        const expected = `3d:z:${String(position)}:below`
        const drawn = new Promise<void>((done) => {
          const observer = new MutationObserver(() => {
            if (viewer.getAttribute('data-drawn-slice') === expected) {
              observer.disconnect()
              done()
            }
          })
          observer.observe(viewer, { attributes: true, attributeFilter: ['data-drawn-slice'] })
        })
        const start = performance.now()
        slider.value = String(position)
        slider.dispatchEvent(new Event('input', { bubbles: true }))
        await drawn
        out.push(performance.now() - start)
        await new Promise((r) => setTimeout(r, 50))
      }
      return out
    },
    { moves: MOVES, side: BOX3D_SIDE },
  )
}

/**
 * Changes the first iso level of the first panel `ISO_CHANGES` times: each from its input to the
 * frame of its iso-surfaces drawn (the panel's `data-iso`), ms.
 */
function changeIso(page: Page): Promise<number[]> {
  return page.evaluate(async (changes) => {
    const root = document.querySelector('voxstrata-viewer')?.shadowRoot
    const view = root?.querySelector('.mesh-view3d')
    const input = root?.querySelector<HTMLInputElement>('input[aria-label="Iso level 1 of S"]')
    if (!view || !input) throw new Error('no iso level')
    const out: number[] = []
    for (let k = 0; k < changes; k++) {
      // across the field's values at t = 0 (0 to 3.6), on none of the vertices'
      const level = String(Math.round((0.3 + (3 * k) / (changes - 1)) * 1000 + 0.37) / 1000)
      const drawn = new Promise<void>((done) => {
        const observer = new MutationObserver(() => {
          if (view.getAttribute('data-iso')?.startsWith(`${level},`)) {
            observer.disconnect()
            done()
          }
        })
        observer.observe(view, { attributes: true, attributeFilter: ['data-iso'] })
      })
      const start = performance.now()
      input.value = level
      input.dispatchEvent(new Event('change', { bubbles: true }))
      await drawn
      out.push(performance.now() - start)
      await new Promise((r) => setTimeout(r, 50))
    }
    return out
  }, ISO_CHANGES)
}

/**
 * Moves the time between its two output times by the slider `ISO_CHANGES` times, each once loaded
 * before: each from the input to the frame of the time drawn (its iso-surfaces, or its cloud), ms.
 */
function stepTime(page: Page): Promise<number[]> {
  return page.evaluate(async (changes) => {
    const root = document.querySelector('voxstrata-viewer')?.shadowRoot
    const viewer = root?.querySelector('.viewer')
    const slider = root?.querySelector<HTMLInputElement>('input[aria-label="Time"]')
    if (!viewer || !slider) throw new Error('no time slider')
    /** To time `t`: the ms from the input to its frame drawn. */
    const to = async (t: number): Promise<number> => {
      const drawn = new Promise<void>((done) => {
        const observer = new MutationObserver(() => {
          if (
            viewer.getAttribute('data-drawn') === `field:S@${String(t)}` &&
            viewer.getAttribute('data-busy') === 'false'
          ) {
            observer.disconnect()
            done()
          }
        })
        observer.observe(viewer, { attributes: true })
      })
      const start = performance.now()
      slider.value = String(t)
      slider.dispatchEvent(new Event('input', { bubbles: true }))
      await drawn
      return performance.now() - start
    }
    // the values of both times loaded once, from whichever is shown
    const other = () => 1 - Number(slider.value)
    await to(other())
    await to(other())
    const out: number[] = []
    for (let k = 0; k < changes; k++) {
      out.push(await to(other()))
      await new Promise((r) => setTimeout(r, 50))
    }
    return out
  }, ISO_CHANGES)
}

/** Opens the box of `n` cubes a side in the iso mode, its boundary see-through, until drawn. */
async function openIso(page: Page, base: string, n: number): Promise<void> {
  await open3d(page, base, `${server.url}box${String(n)}/result.zarr`, '&mode=iso')
  await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-iso', /,/, { timeout: 60_000 })
}

/** Opens the box of `n` cubes a side in the volume mode, until its cloud is drawn. */
async function openVolume(page: Page, base: string, n: number): Promise<void> {
  await open3d(page, base, `${server.url}box${String(n)}/result.zarr`, '&mode=volume')
  await expect(page.locator('.mesh-view3d')).toHaveAttribute('data-mode', 'volume', {
    timeout: 60_000,
  })
}

test('turning the seven lobules < 16 ms per frame', async ({ baseURL }) => {
  test.skip(
    !existsSync(LOBULES7),
    `no store of the seven lobules at ${LOBULES7} (VOXSTRATA_PERF_LOBULES7): ` +
      'voxstrata run testdata/studies/lobules3d/perfusion.study.json',
  )
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  const lobules = await serve(dirname(LOBULES7))
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(page, base, `${lobules.url}${basename(LOBULES7)}`)
    const measured = await quiet.measure(() => turn(page))
    const turned = measured.value
    const { median, text } = summary(turned.frames)
    console.log(
      `turning the seven lobules (${adapter ?? 'no adapter'}): ${text}; ` +
        `animation frames every ${summary(turned.intervals).text}; ${measured.others}`,
    )
    if (hardware) expect(median, gateMessage(measured)).toBeLessThan(TURN_GATE_MS)
    else notGated(TURN_GATE_MS)
    // the volume mode: printed
    await page.close()
    const volume = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(volume, base, `${lobules.url}${basename(LOBULES7)}`, '&mode=volume')
    await expect(volume.locator('.mesh-view3d')).toHaveAttribute('data-mode', 'volume', {
      timeout: 60_000,
    })
    for (const opacity of ['1', '0.05']) {
      await volume.getByLabel('Tissue opacity').fill(opacity)
      await expect(volume.locator('.mesh-view3d')).toHaveAttribute(
        'data-look',
        new RegExp(` opacity:${opacity} `),
      )
      const cloud = await turn(volume)
      console.log(
        `turning the seven lobules in the volume mode at opacity ${opacity} ` +
          `(${adapter ?? 'no adapter'}): ${summary(cloud.frames).text}; animation frames every ` +
          `${summary(cloud.intervals).text}, not gated`,
      )
    }
  } finally {
    await browser.close()
    await lobules.close()
  }
})

test('clip move at 10^6 tets < 100 ms', async ({ baseURL }) => {
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(page, base, `${server.url}box${String(MILLION)}/result.zarr`)
    const moved = await quiet.measure(() => moveClip(page))
    const { median, text } = summary(moved.value)
    console.log(
      `clip move on ${String(6 * MILLION ** 3)} tetrahedra (${adapter ?? 'no adapter'}): ${text}; ` +
        moved.others,
    )
    if (hardware) expect(median, gateMessage(moved)).toBeLessThan(CLIP_GATE_MS)
    else notGated(CLIP_GATE_MS)
  } finally {
    await browser.close()
  }
})

test('iso level change and new time at 10^6 tets < 200 ms', async ({ baseURL }) => {
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await openIso(page, base, MILLION)
    const what = `${String(6 * MILLION ** 3)} tetrahedra (${adapter ?? 'no adapter'})`
    const changed = await quiet.measure(() => changeIso(page))
    const stepped = await quiet.measure(() => stepTime(page))
    const level = summary(changed.value)
    const time = summary(stepped.value)
    console.log(`iso level change on ${what}: ${level.text}; ${changed.others}`)
    console.log(`iso new time on ${what}: ${time.text}; ${stepped.others}`)
    if (hardware) {
      expect(level.median, gateMessage(changed)).toBeLessThan(ISO_GATE_MS)
      expect(time.median, gateMessage(stepped)).toBeLessThan(ISO_GATE_MS)
    } else notGated(ISO_GATE_MS)
  } finally {
    await browser.close()
  }
})

/** The median of a gated measurement, ms, and the message of its gate (`gateMessage`). */
interface Gated {
  median: number
  message: string
}

/**
 * In the volume mode at full opacity and thin (5 %: each ray through the whole box, no early
 * end): a new time (`stepTime`) and a turn, each printed and measured by `quiet`; their medians.
 */
async function volumeTimes(
  page: Page,
  what: string,
  quiet: QuietGpu,
): Promise<{ times: Gated[]; turns: Gated[] }> {
  const times: Gated[] = []
  const turns: Gated[] = []
  for (const opacity of ['1', '0.05']) {
    await page.getByLabel('Tissue opacity').fill(opacity)
    await expect(page.locator('.mesh-view3d')).toHaveAttribute(
      'data-look',
      new RegExp(` opacity:${opacity} `),
    )
    const stepped = await quiet.measure(() => stepTime(page))
    const time = summary(stepped.value)
    console.log(`volume new time at opacity ${opacity} on ${what}: ${time.text}; ${stepped.others}`)
    const measured = await quiet.measure(() => turn(page))
    const turned = measured.value
    console.log(
      `turning in the volume mode at opacity ${opacity} on ${what}: ` +
        `${summary(turned.frames).text}; animation frames every ` +
        `${summary(turned.intervals).text}; ${measured.others}`,
    )
    times.push({ median: time.median, message: gateMessage(stepped) })
    turns.push({ median: summary(turned.frames).median, message: gateMessage(measured) })
  }
  return { times, turns }
}

test('volume new time at 10^6 tets < 500 ms, turning at 5 % < 33 ms', async ({ baseURL }) => {
  test.setTimeout(300_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await openVolume(page, base, MILLION)
    const what = `${String(6 * MILLION ** 3)} tetrahedra (${adapter ?? 'no adapter'})`
    const { times, turns } = await volumeTimes(page, what, quiet)
    if (hardware) {
      for (const time of times) expect(time.median, time.message).toBeLessThan(VOLUME_GATE_MS)
      const thin = turns.at(-1)
      expect(thin?.median, thin?.message).toBeLessThan(VOLUME_TURN_GATE_MS)
    } else notGated(VOLUME_GATE_MS)
  } finally {
    await browser.close()
  }
})

test('2e6 reported, turning the volume at 5 % < 33 ms', async ({ baseURL }) => {
  test.setTimeout(600_000)
  const base = baseURL ?? ''
  const { browser, adapter, hardware } = await launchChromium(`${base}/e2e/harness/slice.html`)
  const quiet = new QuietGpu(hardware)
  if (!hardware) swiftShader()
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await open3d(page, base, `${server.url}box${String(TWO_MILLION)}/result.zarr`)
    const what = `${String(6 * TWO_MILLION ** 3)} tetrahedra (${adapter ?? 'no adapter'})`
    const turned = await turn(page)
    console.log(
      `turning ${what}: ${summary(turned.frames).text}; animation frames every ` +
        `${summary(turned.intervals).text}, not gated`,
    )
    console.log(`clip move on ${what}: ${summary(await moveClip(page)).text}, not gated`)
    // one page of 2e6 tetrahedra at a time
    await page.close()
    const iso = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await openIso(iso, base, TWO_MILLION)
    console.log(`iso level change on ${what}: ${summary(await changeIso(iso)).text}, not gated`)
    console.log(`iso new time on ${what}: ${summary(await stepTime(iso)).text}, not gated`)
    await iso.close()
    const volume = await browser.newPage({ viewport: { width: 1280, height: 800 } })
    await openVolume(volume, base, TWO_MILLION)
    // the new times printed, the turn of the thin cloud gated
    const { turns } = await volumeTimes(volume, what, quiet)
    const thin = turns.at(-1)
    if (hardware) expect(thin?.median, thin?.message).toBeLessThan(VOLUME_TURN_GATE_MS)
  } finally {
    await browser.close()
  }
})
