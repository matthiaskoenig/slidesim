// The WebGPU device of the renderers, the canvas each draws into, and the canvas's exact size in
// device pixels. The renderers of a page (the panels of the viewer) share one device: one
// adapter and one device serve all canvases, and a lost device is replaced once for all of them.
// WebGPU only: without it, `WebGPUUnavailableError` names the browsers which have it.

/** The browsers with WebGPU, for the message of `WebGPUUnavailableError`. */
export const SUPPORTED_BROWSERS =
  'a recent Chrome, Edge or Safari (version 26 or later), or Firefox on Windows or macOS'

export class WebGPUUnavailableError extends Error {
  constructor(reason: string) {
    super(`WebGPU is not available (${reason}). The viewer needs ${SUPPORTED_BROWSERS}.`)
    this.name = 'WebGPUUnavailableError'
  }
}

/**
 * A device, with its uncaptured errors (validation, out of memory) on the console; its buffers as
 * large as the adapter allows (`maxBufferSize`, `maxStorageBufferBindingSize`), not the default
 * 256 and 128 MiB: the voxel viewer's atlas of 512 MiB needs a buffer of its size (the
 * texture's clear), and the device was lost where it got the default.
 */
export async function acquireDevice(): Promise<GPUDevice> {
  if (!('gpu' in navigator)) throw new WebGPUUnavailableError('no navigator.gpu')
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw new WebGPUUnavailableError('no adapter')
  const limits = adapter.limits as Partial<GPUSupportedLimits> | undefined
  const requiredLimits: Record<string, number> = {}
  if (limits?.maxBufferSize) requiredLimits.maxBufferSize = limits.maxBufferSize
  if (limits?.maxStorageBufferBindingSize)
    requiredLimits.maxStorageBufferBindingSize = limits.maxStorageBufferBindingSize
  const device = await adapter.requestDevice({ requiredLimits })
  device.addEventListener('uncapturederror', (event) => {
    console.error(`WebGPU: ${event.error.message}`)
  })
  return device
}

/** The device the renderers share, while one is there and not lost. */
let shared: Promise<GPUDevice> | undefined
/** The renderers which hold it. */
let users = 0
/** The destroy of the shared device after its last release, waiting for the next macrotask. */
let ending: ReturnType<typeof setTimeout> | undefined

/**
 * The shared device, for one more renderer, which calls `releaseDevice()` once done with it.
 * Rejects as `acquireDevice` does (the renderer then holds nothing).
 */
export async function shareDevice(): Promise<GPUDevice> {
  users++
  try {
    return await currentDevice()
  } catch (error) {
    users--
    throw error
  }
}

/**
 * The shared device as it is now, for a renderer which holds it already: a new one after a loss
 * (the first renderer to ask makes it, the others get the same).
 */
export function currentDevice(): Promise<GPUDevice> {
  if (shared) return shared
  const made = acquireDevice()
  shared = made
  const forget = () => {
    if (shared === made) shared = undefined
  }
  void made.then((device) => device.lost.then(forget), forget)
  return made
}

/**
 * A renderer is done with the shared device: the last one destroys it, on the next macrotask
 * (a timer of 0 ms) if no renderer holds it by then. A renderer made before that, as the panels
 * of a view switched for those of another are (in the same task, by Vue), keeps the device, and
 * with it the pipelines and buffers the device's caches hold: a new device would build them all
 * again, on SwiftShader seconds. A renderer made after a macrotask (one which awaits a timer or
 * a fetch first) gets a new device.
 */
export function releaseDevice(): void {
  users = Math.max(users - 1, 0)
  if (users > 0 || ending !== undefined) return
  ending = setTimeout(() => {
    ending = undefined
    if (users > 0) return
    const last = shared
    shared = undefined
    if (!last) return
    void last.then(
      (device) => {
        device.destroy()
      },
      () => undefined,
    )
  }, 0)
}

/** The samples per pixel of the renderers' frames (4x multisampling). */
export const SAMPLES = 4

/** A storage buffer holding `data` (a live run's arrays may be in shared memory). */
export function storage(
  device: GPUDevice,
  label: string,
  data: Float32Array | Uint32Array,
): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: Math.max(data.byteLength, 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })
  device.queue.writeBuffer(buffer, 0, data as ArrayBufferView<ArrayBuffer>)
  return buffer
}

/** The format of the canvas: the preferred one, which is not an sRGB format. */
export function canvasFormat(): GPUTextureFormat {
  return navigator.gpu.getPreferredCanvasFormat()
}

/**
 * Configures `context` for `device`. The colours written are sRGB values (the colormap tables)
 * into a non-sRGB format, so they reach the screen as they are; premultiplied alpha, so that what
 * is not drawn shows the page.
 */
export function configure(context: GPUCanvasContext, device: GPUDevice): void {
  context.configure({
    device,
    format: canvasFormat(),
    alphaMode: 'premultiplied',
    colorSpace: 'srgb',
  })
}

/** The size of a canvas: CSS px, and the device px of its backing store. */
export interface CanvasSize {
  width: number
  height: number
  deviceWidth: number
  deviceHeight: number
}

/**
 * The device px of `css` CSS px: `device` (of the `device-pixel-content-box`, exact also at
 * fractional ratios) when it agrees with `devicePixelRatio` to the rounding, `css` times the ratio
 * rounded otherwise. They disagree where a browser lacks the box (Safari), and under an emulated
 * ratio (Chromium's device emulation, as in Playwright), where the box stays at the screen's
 * pixels while the page is drawn at the emulated ratio.
 */
function exact(device: number | undefined, css: number): number {
  const scaled = css * devicePixelRatio
  return device !== undefined && Math.abs(device - scaled) <= 1 ? device : Math.round(scaled)
}

/**
 * Watches the size of `canvas` in device pixels (`exact`), sets its backing store to it and
 * calls `fn`: on a resize (ResizeObserver), and on a change of `devicePixelRatio` (the
 * resolution media query), which a ResizeObserver does not report where the device-pixel box is
 * missing or emulated. Resolves after the first notification; the returned function stops it.
 */
export async function watchSize(
  canvas: HTMLCanvasElement,
  fn: (size: CanvasSize) => void,
): Promise<() => void> {
  let first: () => void = () => undefined
  const notified = new Promise<void>((done) => (first = done))
  // the last sizes the observer reported: CSS px, and device px where the browser has them
  let css: ResizeObserverSize | undefined
  let device: ResizeObserverSize | undefined
  const apply = () => {
    const width = css?.inlineSize ?? 0
    const height = css?.blockSize ?? 0
    const deviceWidth = exact(device?.inlineSize, width)
    const deviceHeight = exact(device?.blockSize, height)
    // a backing store of no pixels is not allowed: one pixel, drawn into but never seen
    const w = Math.max(deviceWidth, 1)
    const h = Math.max(deviceHeight, 1)
    if (canvas.width !== w) canvas.width = w
    if (canvas.height !== h) canvas.height = h
    fn({ width, height, deviceWidth, deviceHeight })
  }
  const observer = new ResizeObserver(([entry]) => {
    if (!entry) return
    css = entry.contentBoxSize[0]
    // not in Safari, whatever the types say
    const boxes = entry.devicePixelContentBoxSize as readonly ResizeObserverSize[] | undefined
    device = boxes?.[0]
    apply()
    first()
  })
  try {
    observer.observe(canvas, { box: 'device-pixel-content-box' })
  } catch {
    observer.observe(canvas, { box: 'content-box' })
  }
  // one query per ratio: when it stops matching, the ratio changed; then a query for the new one
  let resolution: MediaQueryList | undefined
  const onResolution = () => {
    watchResolution()
    if (css) apply()
  }
  const watchResolution = () => {
    resolution?.removeEventListener('change', onResolution)
    resolution = matchMedia(`(resolution: ${String(devicePixelRatio)}dppx)`)
    resolution.addEventListener('change', onResolution)
  }
  watchResolution()
  await notified
  return () => {
    observer.disconnect()
    resolution?.removeEventListener('change', onResolution)
  }
}
