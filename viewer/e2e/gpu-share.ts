// The GPU of the local timing gates is shared: the desktop, a browser of the user's, another
// worktree's timing gates draw on it too, and what they draw is time the frames under test wait
// for (an integrated GPU's engine is time-sliced between its users). The load average does not
// tell it: their work is the GPU's, not the CPUs'. On the Intel UHD 770 of the development machine
// the vessels' gate from near, see-through, took 12 ms with the GPU to itself, 15 ms while another
// page kept 40 % of it busy, 20 ms beside a page of Firefox at half of it, and a busy GPU makes it
// hundreds of ms, at any load average.
//
// So a gate measures on a GPU the other processes leave alone (`onQuietGpu`): it waits until they
// do, measures, and measures again where they used it meanwhile. What they used is read from
// Linux's DRM client statistics (the `drm-engine-*` times of each open device file in
// /proc/<pid>/fdinfo, docs.kernel.org/gpu/drm-usage-stats.html; the `drm-cycles-*` of xe), of
// every process but those of this test (the browsers it launched): elsewhere, or for a driver
// without them (NVIDIA's), nothing is known and the gate measures as it is.
import { readdir, readFile, readlink } from 'node:fs/promises'
import { pid as self } from 'node:process'

/**
 * The share of an engine's time the other processes may use while a gate measures: above what the
 * desktop's compositor takes (gnome-shell, 5 to 10 %), below a page which draws all the time.
 */
export const QUIET_SHARE = 0.2
/** How long a gate waits for the other processes to leave the GPU alone, ms. */
const QUIET_WAIT_MS = 120_000
/** The window over which the GPU is found quiet before a measurement, ms. */
const QUIET_WINDOW_MS = 1_000
/** The measurements of a gate on a GPU the other processes used meanwhile, at most. */
const ATTEMPTS = 3

/** An engine's busy time of a DRM client: ns (`drm-engine-*`), or cycles of the total (xe). */
interface Busy {
  ns?: bigint
  cycles?: bigint
  total?: bigint
  /** the engines of this class the time is over (`drm-engine-capacity-*`) */
  capacity: number
}

/** A DRM client (a context on a GPU) of a process, as its fdinfo tells it. */
export interface DrmClient {
  /** the device and the client's id on it: the same for every file of the client */
  key: string
  engines: Map<string, Busy>
}

/** The DRM client of the fdinfo `text` of an open file; undefined for another file. */
export function parseFdinfo(text: string): DrmClient | undefined {
  const fields = new Map<string, string>()
  for (const line of text.split('\n')) {
    const colon = line.indexOf(':')
    if (colon > 0) fields.set(line.slice(0, colon), line.slice(colon + 1).trim())
  }
  const id = fields.get('drm-client-id')
  if (id === undefined) return undefined
  const engines = new Map<string, Busy>()
  const engine = (name: string): Busy => {
    let busy = engines.get(name)
    if (!busy) {
      busy = { capacity: 1 }
      engines.set(name, busy)
    }
    return busy
  }
  const count = (value: string) => BigInt(value.split(/\s+/)[0] ?? '0')
  for (const [field, value] of fields) {
    let match = /^drm-engine-capacity-(.+)$/.exec(field)
    if (match?.[1]) {
      engine(match[1]).capacity = Math.max(1, Number(value))
      continue
    }
    match = /^drm-engine-(.+)$/.exec(field)
    if (match?.[1] && value.endsWith(' ns')) {
      engine(match[1]).ns = count(value)
      continue
    }
    match = /^drm-total-cycles-(.+)$/.exec(field)
    if (match?.[1]) {
      engine(match[1]).total = count(value)
      continue
    }
    match = /^drm-cycles-(.+)$/.exec(field)
    if (match?.[1]) engine(match[1]).cycles = count(value)
  }
  return { key: `${fields.get('drm-pdev') ?? ''}/${id}`, engines }
}

/** The DRM clients of the processes other than this one and its own, by their name, at a time. */
export interface Snapshot {
  /** performance.now() */
  at: number
  clients: Map<string, { name: string; client: DrmClient }>
}

/** The share of an engine's time of `name` (a process) between two snapshots. */
export interface Share {
  /** the largest share of an engine's time the other processes used, 0 to 1 (and more) */
  share: number
  /** the processes which used it, their names and shares, the largest first */
  users: { name: string; share: number }[]
}

/**
 * What the clients of `after` used of the GPU since `before`: per engine, the sum over the clients
 * of their busy time over the time between (over its cycles for xe), the largest of the engines;
 * and per process name, the largest share of an engine of its clients. A client of one snapshot
 * alone (opened or closed between) is left out.
 */
export function shareBetween(before: Snapshot, after: Snapshot): Share {
  const ns = (after.at - before.at) * 1e6
  const engines = new Map<string, number>()
  const users = new Map<string, number>()
  for (const [key, now] of after.clients) {
    const then = before.clients.get(key)
    if (!then || ns <= 0) continue
    let largest = 0
    for (const [name, busy] of now.client.engines) {
      const was = then.client.engines.get(name)
      if (!was) continue
      let share = 0
      if (busy.ns !== undefined && was.ns !== undefined) {
        share = Number(busy.ns - was.ns) / ns / busy.capacity
      } else if (
        busy.cycles !== undefined &&
        was.cycles !== undefined &&
        busy.total !== undefined &&
        was.total !== undefined &&
        busy.total > was.total
      ) {
        share = Number(busy.cycles - was.cycles) / Number(busy.total - was.total)
      }
      share = Math.max(0, share)
      engines.set(name, (engines.get(name) ?? 0) + share)
      largest = Math.max(largest, share)
    }
    users.set(now.name, Math.max(users.get(now.name) ?? 0, largest))
  }
  return {
    share: Math.max(0, ...engines.values()),
    users: [...users]
      .map(([name, share]) => ({ name, share }))
      .filter(({ share }) => share >= 0.005)
      .sort((a, b) => b.share - a.share),
  }
}

/** `share` as text: `firefox-bin 48 %, gnome-shell 5 %`. */
export function sharedBy(share: Share): string {
  const percent = (value: number) => `${String(Math.round(value * 100))} %`
  const users = share.users.map(({ name, share }) => `${name} ${percent(share)}`).join(', ')
  return `other processes used ${percent(share.share)} of the GPU (${users || 'none'})`
}

/** The pid of each process and its parent's, and its name; undefined where /proc is not. */
async function processes(): Promise<Map<number, { parent: number; name: string }> | undefined> {
  let entries: string[]
  try {
    entries = await readdir('/proc')
  } catch {
    return undefined
  }
  const found = new Map<number, { parent: number; name: string }>()
  await Promise.all(
    entries
      .filter((entry) => /^\d+$/.test(entry))
      .map(async (entry) => {
        try {
          // pid (name) state ppid ...: the name may hold spaces and parentheses
          const stat = await readFile(`/proc/${entry}/stat`, 'utf8')
          const close = stat.lastIndexOf(')')
          const name = stat.slice(stat.indexOf('(') + 1, close)
          const parent = Number(stat.slice(close + 2).split(' ')[1])
          found.set(Number(entry), { parent, name })
        } catch {
          // gone, or not ours to read
        }
      }),
  )
  return found
}

/** The DRM clients of the processes but this one and its descendants, now; undefined off Linux. */
export async function snapshot(): Promise<Snapshot | undefined> {
  const all = await processes()
  if (!all) return undefined
  const own = (pid: number): boolean => {
    for (let at = pid, hops = 0; at > 1 && hops < 64; hops++) {
      if (at === self) return true
      const next = all.get(at)?.parent
      if (next === undefined) return false
      at = next
    }
    return false
  }
  const clients = new Map<string, { name: string; client: DrmClient }>()
  await Promise.all(
    [...all].map(async ([pid, { name }]) => {
      if (own(pid)) return
      let fds: string[]
      try {
        fds = await readdir(`/proc/${String(pid)}/fd`)
      } catch {
        return
      }
      for (const fd of fds) {
        try {
          if (!(await readlink(`/proc/${String(pid)}/fd/${fd}`)).startsWith('/dev/dri/')) continue
          const client = parseFdinfo(await readFile(`/proc/${String(pid)}/fdinfo/${fd}`, 'utf8'))
          if (client) clients.set(client.key, { name, client })
        } catch {
          // closed meanwhile
        }
      }
    }),
  )
  return { at: performance.now(), clients }
}

const sleep = (ms: number) => new Promise((done) => setTimeout(done, ms))

/** Waits until the other processes used less than `QUIET_SHARE` of the GPU over a window. */
async function quiet(): Promise<void> {
  const end = performance.now() + QUIET_WAIT_MS
  let said = false
  for (;;) {
    const before = await snapshot()
    if (!before) return
    await sleep(QUIET_WINDOW_MS)
    const after = await snapshot()
    if (!after) return
    const share = shareBetween(before, after)
    if (share.share < QUIET_SHARE) return
    if (performance.now() > end) {
      console.log(
        `the GPU is not quiet after ${String(QUIET_WAIT_MS / 1000)} s: ${sharedBy(share)}`,
      )
      return
    }
    if (!said) console.log(`waiting for a quiet GPU: ${sharedBy(share)}`)
    said = true
  }
}

/** A measurement of `onQuietGpu`. */
export interface Measured<T> {
  value: T
  /** what the other processes used of the GPU meanwhile, as text (`sharedBy`) */
  others: string
  /** whether that was `QUIET_SHARE` or more: the time is not the viewer's alone */
  shared: boolean
}

/**
 * Runs `measure` on a GPU the other processes leave alone: waits until they do, and measures again
 * (up to `ATTEMPTS` times) where they used `QUIET_SHARE` of it or more meanwhile. Its last value,
 * and what the others used of the GPU during it.
 */
export async function onQuietGpu<T>(measure: () => Promise<T>): Promise<Measured<T>> {
  for (let attempt = 1; ; attempt++) {
    await quiet()
    const before = await snapshot()
    const value = await measure()
    const after = await snapshot()
    if (!before || !after) return { value, others: "the GPU's other users unknown", shared: false }
    const share = shareBetween(before, after)
    const others = sharedBy(share)
    const shared = share.share >= QUIET_SHARE
    if (!shared || attempt >= ATTEMPTS) return { value, others, shared }
    console.log(`measured again: ${others}`)
  }
}

/** The message of a gate on `measured`: `what`, and the GPU's other users where they shared it. */
export function gateMessage(measured: Measured<unknown>, what = ''): string {
  if (!measured.shared) return what
  return what ? `${what}; ${measured.others}` : measured.others
}
