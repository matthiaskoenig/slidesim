// The 3D pick of the voxel engine: what a pixel of a panel's 3D view shows first, as the probe
// reads it under the pointer. One pass of a single texel draws the picked pixel of the canvas
// (as the 3D viewer's picks do, src/gpu3d/renderer3d.ts), the iso-surfaces (iso-pass.ts,
// shaders/pick.wgsl) and the vessels' tubes (vessel-tubes.ts) depth tested into it: its depth and
// the id of what is nearest there (`PICKED`), read back; the point picked lies at that depth on
// the pixel's ray. In a volume view a pixel with no surface picks where its ray enters the box
// the view keeps of the grid: the volume itself has no surface to pick, and its first voxel along
// the ray is there. It runs on pointer moves only, never per frame, outside the frames: no frame
// waits for it. `PickQueue` runs a pointer's picks one at a time, the latest position asked
// winning.
import { DEPTH_FORMAT, PICK_FORMAT, PICKED } from '../../src/gpu3d/surface-pass'
import { warmTubes } from '../../src/gpu3d/tubes'
import { eye, FOV_Y, project, unproject, type Orbit, type Vec3 } from '../../src/gpu3d/orbit'
import type { Box3 } from '../../src/slice/plane'
import type { Picked } from '../../src/ui/view3d'
import { isoPickPipeline, type IsoPass } from './iso-pass'
import type { VesselTubes } from './vessel-tubes'

/**
 * A point of a 3D view picked: on a cut face (the cutaway), an iso-surface, a vessel's tube, or
 * (`entry`) where the pixel's ray enters the box a volume view keeps of the grid.
 */
export interface VoxelPick extends Picked {
  surface: 'face' | 'iso' | 'tube' | 'entry'
}

/** What a pick of a 3D view sees: the frame's camera and what it draws. */
export interface PickScene {
  orbit: Orbit
  /** The grid's box, um: the one the view's projection encloses (`projMatrix`). */
  grid: Box3
  /** The canvas, device px, and its height in CSS px. */
  size: readonly [number, number]
  cssHeight: number
  /** World (um) to clip of the frame. */
  viewProj: Float32Array
  /** The iso-surfaces drawn, and the cutaway's box they are cut by. */
  iso?: { pass: IsoPass; clip?: { min: Vec3; max: Vec3 } | undefined } | undefined
  /** The tubes drawn, prepared for the frame (`VesselTubes.prepare`). */
  tubes?: VesselTubes | undefined
  /** The box the view keeps of the grid (um): what it draws lies within it (the cutaway's). */
  kept: Box3
  /** A volume view: a pixel with no surface picks where its ray enters `kept`. */
  entry: boolean
}

/** The point of `box` (um) where the segment from `near` to `far` enters it, if it meets it. */
export function rayEntry(near: Vec3, far: Vec3, box: Box3): Vec3 | undefined {
  const d: Vec3 = [far[0] - near[0], far[1] - near[1], far[2] - near[2]]
  let enter = 0
  let leave = 1
  /** The face entered through: its axis and its coordinate. */
  let face: { axis: 0 | 1 | 2; at: number } | undefined
  for (const a of [0, 1, 2] as const) {
    const lo = box.min[a]
    const hi = box.max[a]
    if (Math.abs(d[a]) < 1e-12) {
      if (near[a] < lo || near[a] > hi) return undefined
      continue
    }
    const t0 = (lo - near[a]) / d[a]
    const t1 = (hi - near[a]) / d[a]
    const [tIn, tOut] = t0 < t1 ? [t0, t1] : [t1, t0]
    if (tIn > enter) {
      enter = tIn
      face = { axis: a, at: d[a] > 0 ? lo : hi }
    }
    leave = Math.min(leave, tOut)
  }
  if (enter > leave) return undefined
  const p = [0, 1, 2].map((a) =>
    Math.min(box.max[a as 0], Math.max(box.min[a as 0], near[a as 0] + enter * d[a as 0])),
  ) as Vec3
  // on the face exactly, whatever the rounding
  if (face) p[face.axis] = face.at
  return p
}

/** One texel's pass of depth and identity, read back. */
export class PickPass {
  readonly #device: GPUDevice
  readonly #target: GPUTexture
  readonly #depth: GPUTexture
  /** The texel read back: one pick at a time reads it. */
  readonly #read: GPUBuffer
  /** A pick is read back. */
  #reading = false
  #iso: GPURenderPipeline | undefined
  #ready: Promise<void> | undefined

  constructor(device: GPUDevice) {
    this.#device = device
    this.#target = device.createTexture({
      label: 'voxel pick',
      size: [1, 1],
      format: PICK_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    })
    this.#depth = device.createTexture({
      label: 'voxel pick depth',
      size: [1, 1],
      format: DEPTH_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })
    this.#read = device.createBuffer({
      label: 'voxel pick read-back',
      size: 8,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
  }

  /**
   * Makes the picks' pipelines ahead (the iso-surfaces' and the tubes'), off the frame's path: the
   * first pick waits for them.
   */
  ready(): Promise<void> {
    // the tubes' pick draws into a target of its own format, whatever the canvas's
    this.#ready ??= Promise.all([
      isoPickPipeline(this.#device),
      warmTubes(this.#device, PICK_FORMAT, ['pick']),
    ]).then(([pipeline]) => {
      this.#iso = pipeline
    })
    return this.#ready
  }

  /**
   * The depth and the id (`PICKED`) of what `scene` shows nearest at the canvas's texel `texel`:
   * the pass encoded and submitted at once (call it after `ready`), read back. One at a time: a
   * read while another is read back throws.
   */
  async read(
    scene: PickScene,
    texel: readonly [number, number],
  ): Promise<{ z: number; id: number }> {
    const device = this.#device
    const read = this.#read
    if (this.#reading) throw new Error('a pick while another is read back')
    this.#reading = true
    try {
      const encoder = device.createCommandEncoder({ label: 'voxel pick' })
      const pass = encoder.beginRenderPass({
        label: 'voxel pick',
        colorAttachments: [
          {
            view: this.#target.createView(),
            clearValue: [1, PICKED.none, 0, 0],
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: this.#depth.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard',
        },
      })
      const { iso, tubes, viewProj, size } = scene
      if (iso) {
        if (!this.#iso) throw new Error('a pick before its pipelines are made (PickPass.ready)')
        iso.pass.encodePick(pass, this.#iso, {
          viewProj,
          ...(iso.clip ? { clip: iso.clip } : {}),
          texel,
          size,
        })
      }
      tubes?.encodePick(pass, texel, size)
      pass.end()
      encoder.copyTextureToBuffer({ texture: this.#target }, { buffer: read }, [1, 1])
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ)
      const [z = 1, id = PICKED.none] = new Float32Array(read.getMappedRange())
      return { z, id }
    } finally {
      if (read.mapState === 'mapped') read.unmap()
      this.#reading = false
    }
  }

  destroy(): void {
    this.#read.destroy()
    this.#target.destroy()
    this.#depth.destroy()
  }
}

/**
 * What `scene` shows first at `at` (device px of the canvas from its top left): a pass of its
 * surfaces where it has some (after `pick.ready`), else (`scene.entry`) where the ray enters the
 * box kept; none where the pixel shows nothing to pick, or lies beside the canvas.
 */
export async function pickAt(
  pick: PickPass,
  scene: PickScene,
  at: readonly [number, number],
): Promise<VoxelPick | undefined> {
  const [width, height] = scene.size
  const texel = [Math.floor(at[0]), Math.floor(at[1])] as const
  if (texel[0] < 0 || texel[1] < 0 || texel[0] >= width || texel[1] >= height) return undefined
  const { orbit, grid } = scene
  const aspect = width / Math.max(1, height)
  const ndc = (z: number): Vec3 => [
    ((texel[0] + 0.5) / width) * 2 - 1,
    1 - ((texel[1] + 0.5) / height) * 2,
    z,
  ]
  const seen = scene.iso || scene.tubes ? await pick.read(scene, texel) : undefined
  const id = Math.abs(seen?.id ?? PICKED.none)
  let found: { um: Vec3; surface: VoxelPick['surface']; vessel?: Picked['vessel'] } | undefined
  if (seen && id === PICKED.iso) {
    found = { um: unproject(orbit, aspect, grid, ndc(seen.z)), surface: 'iso' }
  } else if (seen && id >= PICKED.vessel) {
    const um = unproject(orbit, aspect, grid, ndc(seen.z))
    const vessel = scene.tubes?.hit(id - PICKED.vessel, um)
    found = { um, surface: 'tube', ...(vessel ? { vessel } : {}) }
  } else if (scene.entry) {
    const near = unproject(orbit, aspect, grid, ndc(0))
    const far = unproject(orbit, aspect, grid, ndc(1))
    const um = rayEntry(near, far, scene.kept)
    if (um) found = { um, surface: 'entry' }
  }
  if (!found) return undefined
  // within the box kept, as what is drawn is, whatever the rounding of its depth (a tube's cap on
  // a face of the box)
  const { kept } = scene
  for (const a of [0, 1, 2] as const) {
    found.um[a] = Math.min(kept.max[a], Math.max(kept.min[a], found.um[a]))
  }
  const e = eye(orbit)
  const d: Vec3 = [found.um[0] - e[0], found.um[1] - e[1], found.um[2] - e[2]]
  const length = Math.hypot(...d) || 1
  // two pixels (CSS) at its depth
  const depth = project(orbit, aspect, found.um)?.[2] ?? length
  const reach = (4 * depth * Math.tan(FOV_Y / 2)) / Math.max(1, scene.cssHeight)
  return {
    um: found.um,
    ray: [d[0] / length, d[1] / length, d[2] / length],
    reach,
    surface: found.surface,
    ...(found.vessel ? { vessel: found.vessel } : {}),
  }
}

/**
 * The picks of a pointer: at most one in flight, the latest position asked winning. The asks of a
 * frame are one pick, run at the next animation frame; those while a pick runs wait for it, and
 * then only the last of them runs. Every pick run is told (`told`, with the position it was
 * asked at), unless the queue was cleared since it was asked; one which failed is told as none
 * (nothing picked: the probe reads no stale point), and said on the console.
 */
export class PickQueue<T> {
  readonly #run: (at: [number, number]) => Promise<T>
  readonly #told: (result: T | undefined, at: [number, number]) => void
  #wanted: [number, number] | undefined
  #running = false
  #frame = 0
  /** Counted up by `clear`: a pick asked before it is not told. */
  #generation = 0

  constructor(
    run: (at: [number, number]) => Promise<T>,
    told: (result: T | undefined, at: [number, number]) => void,
  ) {
    this.#run = run
    this.#told = told
  }

  /** A pick at `at` (the canvas's CSS px), once the one in flight has ended. */
  ask(at: [number, number]): void {
    this.#wanted = at
    this.#schedule()
  }

  /** Drops the pick asked, and the telling of the one in flight. */
  clear(): void {
    this.#wanted = undefined
    this.#generation++
    cancelAnimationFrame(this.#frame)
    this.#frame = 0
  }

  /** The next pick at the next frame, where one is asked and none runs or waits for its frame. */
  #schedule(): void {
    if (!this.#wanted || this.#running || this.#frame !== 0) return
    this.#frame = requestAnimationFrame(() => {
      this.#frame = 0
      void this.#next()
    })
  }

  async #next(): Promise<void> {
    const at = this.#wanted
    if (!at) return
    this.#wanted = undefined
    this.#running = true
    const generation = this.#generation
    let result: T | undefined
    try {
      result = await this.#run(at)
    } catch (error) {
      console.error('a 3D pick failed', error)
    }
    try {
      if (generation === this.#generation) this.#told(result, at)
    } finally {
      this.#running = false
      this.#schedule()
    }
  }
}
