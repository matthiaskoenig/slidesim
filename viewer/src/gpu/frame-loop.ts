// The frame loop of a renderer (renderer.ts, gpu3d/renderer3d.ts): the frames asked for coalesce
// on the next animation frame, each request resolves once the GPU has done the frame which served
// it, and a lost device is recreated and drawn again without the caller doing anything. A request
// may carry a job of its frame (the 3D renderer's pick: a read-back of one pixel), resolved with
// the job's result; a frame whose work or read-back fails by the loss of the device leaves its
// requests waiting for the frame after the restore, so that a draw or a pick asked for while the
// device goes is served on the new one, by the same path.
import { currentDevice } from './device'

/** How long a failed slice or frame waits to tell a lost device (whose restore draws again), ms. */
export const LOSS_WAIT_MS = 1000

/** The delays of the attempts to restore a lost device, ms. */
const RESTORE_DELAYS = [0, 250, 1000, 2000, 4000]

/** What a renderer does for its frame loop. */
export interface FrameHost {
  /** Builds what lives on `device` from the renderer's state; throws when it cannot. */
  build(device: GPUDevice): void
  /** Draws a frame: takes the requests it serves (`FrameLoop.take`) and hands them back. */
  render(): void
  /** The device is gone: drops what lived on it and tells the listeners. */
  lost(): void
  /** Built again on a new device: tells the listeners (a frame follows). */
  restored(): void
}

/** A draw or a job asked for, waiting for a frame to serve it. */
export interface FrameRequest<J, R> {
  /** The frame's job (none: a draw). */
  job: J | undefined
  resolve: (value: R | undefined) => void
  reject: (error: Error) => void
}

export class FrameLoop<J = never, R = never> {
  private waiting: FrameRequest<J, R>[] = []
  /** Set when a lost device could not be restored: requests reject with it. */
  private failed: Error | undefined
  private frame: number | undefined
  /** The device the renderer is built on, while it is not lost. */
  private device: GPUDevice | undefined
  private gone = false

  constructor(private readonly host: FrameHost) {}

  /** Whether `destroy()` was called. */
  get destroyed(): boolean {
    return this.gone
  }

  /** Builds the renderer on `device` and watches for its loss; throws as `build` does. */
  start(device: GPUDevice): void {
    this.host.build(device)
    this.device = device
    void device.lost.then((info) => {
      this.lost(device, info)
    })
  }

  /**
   * A frame on the next animation frame (calls coalesce); resolves once the GPU has done it.
   * While the device is lost it waits for the restore; when the device cannot be restored, it
   * rejects (and so do the requests after). After `destroy()` it resolves at once.
   */
  draw(): Promise<void> {
    return this.request(undefined).then(() => undefined)
  }

  /**
   * `job` done in a frame, as `draw()`: resolves to its result, or to undefined after
   * `destroy()`.
   */
  request(job: J | undefined): Promise<R | undefined> {
    if (this.gone) return Promise.resolve(undefined)
    if (this.failed) return Promise.reject(this.failed)
    const done = new Promise<R | undefined>((resolve, reject) => {
      this.waiting.push({ job, resolve, reject })
    })
    this.schedule()
    return done
  }

  /** A frame on the next animation frame (calls coalesce), for the requests waiting. */
  schedule(): void {
    this.frame ??= requestAnimationFrame(() => {
      this.frame = undefined
      this.host.render()
    })
  }

  /** Whether the requests waiting are jobs only (no draw among them), and there is one. */
  onlyJobs(): boolean {
    return this.waiting.length > 0 && this.waiting.every((request) => request.job !== undefined)
  }

  /**
   * The requests a frame of what was asked for serves: all those waiting, but at most `jobs` of
   * those with a job, and none without one when not `draws` (a frame which draws nothing to the
   * canvas: the jobs alone); the others wait for the next frame, which is asked for.
   */
  take(jobs = Infinity, draws = true): FrameRequest<J, R>[] {
    const taken: FrameRequest<J, R>[] = []
    const left: FrameRequest<J, R>[] = []
    let count = 0
    for (const request of this.waiting) {
      if (request.job === undefined ? !draws : count++ >= jobs) left.push(request)
      else taken.push(request)
    }
    this.waiting = left
    if (left.length > 0) this.schedule()
    return taken
  }

  /**
   * The frame which serves `done` was submitted to `device`: they resolve once the GPU has done
   * it, to `results` (one per request, in their order) when the frame reads something back. When
   * the work or the read-back fails, they are served again after the restore, as `sliceFailed`.
   * Resolves once they are: whether the frame was done (false: it failed).
   */
  submitted(
    device: GPUDevice,
    done: FrameRequest<J, R>[],
    results?: Promise<(R | undefined)[]>,
  ): Promise<boolean> {
    const work = device.queue.onSubmittedWorkDone()
    const all = results ? Promise.all([work, results]).then(([, r]) => r) : work.then(() => [])
    return all.then(
      (values) => {
        done.forEach((request, k) => {
          request.resolve(values[k])
        })
        return true
      },
      (error: unknown) => {
        this.fail(device, done, error, 'A frame')
        return false
      },
    )
  }

  /**
   * A slice failed: by the loss of the device (the restore draws again), or else the requests
   * asked for until then fail with the error, and it is reported. Requests asked for after the
   * failure (of a later plane) are left to their own frames.
   */
  sliceFailed(device: GPUDevice, error: unknown): void {
    this.workFailed(device, error, 'The slice of the mesh')
  }

  /** The work `what` (`The iso-surfaces`) of the frames asked for failed, as `sliceFailed`. */
  workFailed(device: GPUDevice, error: unknown, what: string): void {
    this.fail(device, this.waiting.splice(0), error, what)
  }

  /**
   * Ends the loop: no more frames, the requests waiting resolve (to undefined). The renderer
   * frees what it holds itself.
   */
  destroy(): void {
    if (this.gone) return
    this.gone = true
    if (this.frame !== undefined) cancelAnimationFrame(this.frame)
    for (const { resolve } of this.waiting.splice(0)) resolve(undefined)
  }

  /**
   * `requests` failed on `device`: when it is lost (or replaced), they wait for the frame after
   * the restore; else they reject with `error`, which is reported as `what` failed.
   */
  private fail(
    device: GPUDevice,
    requests: FrameRequest<J, R>[],
    error: unknown,
    what: string,
  ): void {
    const lost = device.lost.then(() => true)
    const alive = new Promise<boolean>((done) => {
      setTimeout(() => {
        done(false)
      }, LOSS_WAIT_MS)
    })
    void Promise.race([lost, alive]).then((isLost) => {
      if (this.gone) {
        // as destroy() ends the requests waiting
        for (const { resolve } of requests) resolve(undefined)
        return
      }
      if (isLost || this.device !== device) {
        // served again on the restored device, as the requests asked for while it is lost
        this.waiting.unshift(...requests)
        this.schedule()
        return
      }
      const failure = error instanceof Error ? error : new Error(String(error))
      console.error(`${what} failed: ${failure.message}`)
      for (const { reject } of requests) reject(failure)
    })
  }

  /** The device is gone: a new one, built from the state, then drawn again. */
  private lost(device: GPUDevice, info: GPUDeviceLostInfo): void {
    if (this.gone || this.device !== device) return
    this.device = undefined
    console.warn(`WebGPU device lost (${info.reason}): ${info.message}`)
    this.host.lost()
    void this.restore()
  }

  private async restore(): Promise<void> {
    for (const delay of RESTORE_DELAYS) {
      await new Promise((done) => setTimeout(done, delay))
      if (this.gone) return
      try {
        this.start(await currentDevice())
      } catch (error) {
        console.warn('WebGPU device not restored yet:', error)
        continue
      }
      this.host.restored()
      // drawn again, with the requests asked for while it was lost
      void this.draw()
      return
    }
    this.failed = new Error('WebGPU device lost and not restored: reload the page')
    console.error(this.failed.message)
    for (const { reject } of this.waiting.splice(0)) reject(this.failed)
  }
}
