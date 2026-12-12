// The cross-origin isolation of the live page, which the kernel pool needs (SharedArrayBuffer):
// GitHub Pages cannot send its headers, so the page's own service worker (coi.js, beside the
// page, scoped to its folder) adds them. On the first visit the page registers it and reloads
// once it is active, under a guard in sessionStorage; without it (no service worker, a private
// window, `?coi=0`, an install which fails) the page stays on one thread and never reloads in a
// loop.

/** The key in sessionStorage of the one reload under the service worker. */
const RELOADED = 'voxstrata.lobule-demo.coi-reload'

/** The longest wait for the service worker to activate, in ms. */
const ACTIVATE_MS = 10_000

/**
 * Resolves once `registration` has an active service worker. Rejects at once when its worker
 * becomes redundant (an install which failed), and after `ms` without either.
 */
function activated(registration: ServiceWorkerRegistration, ms: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error('the service worker did not activate'))
    }, ms)
    const settle = (error?: Error) => {
      clearTimeout(timer)
      if (error) reject(error)
      else resolve()
    }
    if (registration.active) {
      settle()
      return
    }
    const worker = registration.installing ?? registration.waiting
    if (!worker) {
      settle(new Error('no service worker'))
      return
    }
    worker.addEventListener('statechange', () => {
      if (worker.state === 'activated') settle()
      else if (worker.state === 'redundant') settle(new Error('the install failed'))
    })
  })
}

/**
 * Whether the page is cross-origin isolated. On the first visit it registers `coi` (the URL of
 * coi.js), and once the service worker is active it reloads the page, which then loads isolated:
 * that promise never resolves. The guard in sessionStorage is set before the wait, so there is one
 * attempt per session: no second reload, and no second wait after an install which failed or
 * hung. Without sessionStorage there is no attempt at all; with `skip` (`?coi=0`) neither.
 */
export async function settleIsolation(coi: URL, skip: boolean): Promise<boolean> {
  if (crossOriginIsolated) {
    try {
      sessionStorage.removeItem(RELOADED)
    } catch {
      // without sessionStorage there is no guard to clear
    }
    return true
  }
  if (skip || !('serviceWorker' in navigator)) return false
  try {
    if (sessionStorage.getItem(RELOADED) !== null) return false
  } catch {
    return false
  }
  try {
    const registration: unknown = await navigator.serviceWorker.register(coi)
    // a browser which stubs the service workers out (an automation's option) registers nothing
    if (!(registration instanceof ServiceWorkerRegistration)) return false
    sessionStorage.setItem(RELOADED, '1')
    await activated(registration, ACTIVATE_MS)
  } catch {
    return false
  }
  location.reload()
  return new Promise<boolean>(() => undefined)
}
