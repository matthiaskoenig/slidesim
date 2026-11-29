// The WebGPU device of a renderer, the canvas it draws into, and the canvas's exact size in
// device pixels. WebGPU only: without it, `WebGPUUnavailableError` names the browsers which
// have it.

/** The browsers with WebGPU, for the message of `WebGPUUnavailableError`. */
export const SUPPORTED_BROWSERS =
  'a recent Chrome, Edge or Safari (version 26 or later), or Firefox on Windows or macOS'

export class WebGPUUnavailableError extends Error {
  constructor(reason: string) {
    super(`WebGPU is not available (${reason}). The viewer needs ${SUPPORTED_BROWSERS}.`)
    this.name = 'WebGPUUnavailableError'
  }
}

/** A device, with its uncaptured errors (validation, out of memory) on the console. */
export async function acquireDevice(): Promise<GPUDevice> {
  if (!('gpu' in navigator)) throw new WebGPUUnavailableError('no navigator.gpu')
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw new WebGPUUnavailableError('no adapter')
  const device = await adapter.requestDevice()
  device.addEventListener('uncapturederror', (event) => {
    console.error(`WebGPU: ${event.error.message}`)
  })
  return device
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
 * calls `fn`. Resolves after the first notification; the returned function stops it.
 */
export async function watchSize(
  canvas: HTMLCanvasElement,
  fn: (size: CanvasSize) => void,
): Promise<() => void> {
  let first: () => void = () => undefined
  const notified = new Promise<void>((done) => (first = done))
  const observer = new ResizeObserver(([entry]) => {
    if (!entry) return
    const css = entry.contentBoxSize[0]
    // not in Safari, whatever the types say
    const boxes = entry.devicePixelContentBoxSize as readonly ResizeObserverSize[] | undefined
    const device = boxes?.[0]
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
    first()
  })
  try {
    observer.observe(canvas, { box: 'device-pixel-content-box' })
  } catch {
    observer.observe(canvas, { box: 'content-box' })
  }
  await notified
  return () => {
    observer.disconnect()
  }
}
