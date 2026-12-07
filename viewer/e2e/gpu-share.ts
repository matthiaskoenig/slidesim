// The GPU of the local timing gates is shared: the desktop, a browser of the user's, another
// worktree's timing gates draw on it too, and what they draw is time the frames under test wait
// for (an integrated GPU's engine is time-sliced between its users). The load average does not
// tell it: their work is the GPU's, not the CPUs'. On the Intel UHD 770 of the development machine
// the vessels' gate from near, see-through, took 12 ms with the GPU to itself, 15 ms while another
// page kept 40 % of it busy, 20 ms beside a page of Firefox at half of it, and a busy GPU makes it
// hundreds of ms, at any load average.
//
// So a gate measures on a GPU the other processes leave alone (`QuietGpu`): it waits until they
// do, measures, and measures again where they used it meanwhile, within a budget of time per test
// well inside the test's timeout, so that a GPU which stays busy ends in the gate's own message
// (which names the processes), not in a timeout. What they used is read from Linux's DRM client
// statistics (the `drm-engine-*` times of each open device file in /proc/<pid>/fdinfo,
// docs.kernel.org/gpu/drm-usage-stats.html; the `drm-cycles-*` of xe), of every process but
// those of this test (the browsers it launched). Where no DRM client of another process is seen
// (not Linux, /proc mounted with hidepid or the other users' processes not readable, a container,
// a driver without the statistics such as NVIDIA's) the share is unknown, said so, and the gate
// measures as it is: the desktop's compositor has a client wherever the GPU drives a display, so
// none at all is a GPU whose other users cannot be seen, not one without them.
import { readdir, readFile, readlink } from 'node:fs/promises'
import { pid } from 'node:process'

/**
 * The share of an engine's time the other processes may use while a gate measures. The desktop's
 * compositor (gnome-shell) takes 5 to 20 % of the development machine's GPU, so a lower limit
 * waits minutes; at the limit a frame of 12.5 ms on a GPU to itself takes up to 12.5 / 0.8 =
 * 15.6 ms, within the 16 ms of the turning gates.
 */
export const QUIET_SHARE = 0.2
/** How long the measurements of a test wait for a quiet GPU and measure again, at most, ms. */
export const QUIET_BUDGET_MS = 60_000
/** The window over which the GPU is found quiet before a measurement, ms. */
export const QUIET_WINDOW_MS = 1_000
/** The measurements of a gate, at most: again while the other processes used the GPU. */
export const ATTEMPTS = 3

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
  /** performance.now(), the middle of the reads */
  at: number
  /** none: nothing is known of the other processes (this test's own clients are not in it) */
  clients: Map<string, { name: string; client: DrmClient }>
}

/** What the other processes used of the GPU between two snapshots. */
export interface Share {
  /** the largest share of an engine's time they used, summed over them, 0 to 1 (and more) */
  share: number
  /** the processes which used it, their names and shares (summed over their clients) */
  users: { name: string; share: number }[]
}

/**
 * What the clients of `after` used of the GPU since `before`: per engine, the sum over the clients
 * of their busy time over the time between (over its cycles for xe), the largest of the engines;
 * and per process name, the sum over its clients of their largest share of an engine. Undefined
 * where no DRM client of another process was seen in either (nothing is known).
 *
 * A client (or an engine of one) of `after` alone opened in the window: all its time so far
 * counts, no more than it can have used in the window (the safe side), at most the whole engine;
 * with xe's cycles, which have no start in the window, it is left out. A client of `before` alone
 * closed in the window: what it used of the window is not known, left out.
 */
export function shareBetween(before: Snapshot, after: Snapshot): Share | undefined {
  if (before.clients.size === 0 && after.clients.size === 0) return undefined
  const ns = (after.at - before.at) * 1e6
  const engines = new Map<string, number>()
  const users = new Map<string, number>()
  if (ns <= 0) return { share: 0, users: [] }
  for (const [key, now] of after.clients) {
    const then = before.clients.get(key)
    let largest = 0
    for (const [name, busy] of now.client.engines) {
      const was = then?.client.engines.get(name)
      let share = 0
      if (busy.ns !== undefined) {
        let used = busy.ns - (was?.ns ?? 0n)
        // a counter which went back (the id of a closed client reused by another, a wrap): the
        // client counts as new, all of its time
        if (used < 0n) used = busy.ns
        share = Math.min(1, Number(used) / ns / busy.capacity)
      } else if (
        busy.cycles !== undefined &&
        was?.cycles !== undefined &&
        busy.total !== undefined &&
        was.total !== undefined &&
        busy.total > was.total
      ) {
        // cycles which went back (as above): nothing known of the window, none
        share = Math.max(0, Number(busy.cycles - was.cycles) / Number(busy.total - was.total))
      }
      engines.set(name, (engines.get(name) ?? 0) + share)
      largest = Math.max(largest, share)
    }
    users.set(now.name, (users.get(now.name) ?? 0) + largest)
  }
  return {
    share: Math.max(0, ...engines.values()),
    users: [...users]
      .map(([name, share]) => ({ name, share }))
      .filter(({ share }) => share >= 0.005)
      .sort((a, b) => b.share - a.share),
  }
}

/** `share` as text: `other processes used 48 % of the GPU (firefox-bin 45 %, gnome-shell 3 %)`. */
export function sharedBy(share: Share | undefined): string {
  if (!share) return "the GPU's other users unknown (no DRM client statistics)"
  const percent = (value: number) => `${String(Math.round(value * 100))} %`
  const users = share.users.map(({ name, share }) => `${name} ${percent(share)}`).join(', ')
  return `other processes used ${percent(share.share)} of the GPU (${users || 'none'})`
}

/** The reads of /proc, `root` (`/proc`) of a fake in the tests. */
export interface ProcFs {
  root: string
  readdir(path: string): Promise<string[]>
  readFile(path: string): Promise<string>
  readlink(path: string): Promise<string>
}

/** Linux's /proc. */
export const PROC: ProcFs = {
  root: '/proc',
  readdir: (path) => readdir(path),
  readFile: (path) => readFile(path, 'utf8'),
  readlink: (path) => readlink(path),
}

/** The pid of each process, its parent's and its name; undefined where /proc is not. */
async function processes(fs: ProcFs): Promise<Map<number, { parent: number; name: string }>> {
  const found = new Map<number, { parent: number; name: string }>()
  let entries: string[]
  try {
    entries = await fs.readdir(fs.root)
  } catch {
    return found
  }
  await Promise.all(
    entries
      .filter((entry) => /^\d+$/.test(entry))
      .map(async (entry) => {
        try {
          // pid (name) state ppid ...: the name may hold spaces and parentheses
          const stat = await fs.readFile(`${fs.root}/${entry}/stat`)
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

/**
 * The DRM clients of the processes but `self` and its descendants (the browsers this test
 * launched), now, as `fs` gives them; files and processes which cannot be read are left out.
 */
export async function snapshot(
  fs: ProcFs = PROC,
  self: number = pid,
  now: () => number = () => performance.now(),
): Promise<Snapshot> {
  const start = now()
  const all = await processes(fs)
  const own = (proc: number): boolean => {
    for (let at = proc, hops = 0; at > 0 && hops < 64; hops++) {
      if (at === self) return true
      const next = all.get(at)?.parent
      if (next === undefined) return false
      at = next
    }
    return false
  }
  const clients = new Map<string, { name: string; client: DrmClient }>()
  await Promise.all(
    [...all].map(async ([proc, { name }]) => {
      const dir = `${fs.root}/${String(proc)}`
      let fds: string[]
      try {
        fds = await fs.readdir(`${dir}/fd`)
      } catch {
        return
      }
      if (own(proc)) return
      for (const fd of fds) {
        try {
          if (!(await fs.readlink(`${dir}/fd/${fd}`)).startsWith('/dev/dri/')) continue
          const client = parseFdinfo(await fs.readFile(`${dir}/fdinfo/${fd}`))
          if (client) clients.set(client.key, { name, client })
        } catch {
          // closed meanwhile, or not ours to read
        }
      }
    }),
  )
  return { at: (start + now()) / 2, clients }
}

/** A measurement of `QuietGpu`. */
export interface Measured<T> {
  value: T
  /** what the other processes used of the GPU meanwhile, as text (`sharedBy`) */
  others: string
  /** whether that was `QUIET_SHARE` or more: the time is not the viewer's alone */
  shared: boolean
}

/** What `QuietGpu` works with: the tests' fakes, else the machine's. */
export interface QuietDeps {
  snapshot: () => Promise<Snapshot>
  sleep: (ms: number) => Promise<void>
  now: () => number
  log: (text: string) => void
}

const MACHINE: QuietDeps = {
  snapshot: () => snapshot(),
  sleep: (ms) => new Promise((done) => setTimeout(done, ms)),
  now: () => performance.now(),
  log: (text) => {
    console.log(text)
  },
}

/**
 * The measurements of a test on a GPU the other processes leave alone: each waits until they do,
 * and measures again (up to `ATTEMPTS` times) where they used `QUIET_SHARE` of it or more
 * meanwhile, while the test's budget lasts (`QUIET_BUDGET_MS` of waiting and of measurements
 * again, over all of them); then it measures once more, as it is. Off a GPU (`watched` false: on
 * SwiftShader, which draws on the CPUs) each just measures.
 */
export class QuietGpu {
  private readonly watched: boolean
  private readonly deps: QuietDeps
  /** the budget left, ms */
  private left: number
  private spent = false

  constructor(watched: boolean, budgetMs = QUIET_BUDGET_MS, deps: QuietDeps = MACHINE) {
    this.watched = watched
    this.deps = deps
    this.left = budgetMs
  }

  /** Runs `measure` on a quiet GPU: its last value, and what the others used of the GPU then. */
  async measure<T>(measure: () => Promise<T>): Promise<Measured<T>> {
    if (!this.watched)
      return { value: await measure(), others: 'the GPU not watched', shared: false }
    for (let attempt = 1; ; attempt++) {
      await this.quiet()
      const start = this.deps.now()
      const before = await this.deps.snapshot()
      const value = await measure()
      const after = await this.deps.snapshot()
      if (attempt > 1) this.left -= this.deps.now() - start
      const share = shareBetween(before, after)
      const others = sharedBy(share)
      const shared = share !== undefined && share.share >= QUIET_SHARE
      if (!shared || attempt >= ATTEMPTS || this.left <= 0) return { value, others, shared }
      this.deps.log(`measured again: ${others}`)
    }
  }

  /** Waits until the other processes used less than `QUIET_SHARE` of the GPU, while it may. */
  private async quiet(): Promise<void> {
    let said = false
    while (this.left > 0) {
      const start = this.deps.now()
      const before = await this.deps.snapshot()
      await this.deps.sleep(QUIET_WINDOW_MS)
      const after = await this.deps.snapshot()
      this.left -= this.deps.now() - start
      const share = shareBetween(before, after)
      if (!share || share.share < QUIET_SHARE) return
      if (!said) this.deps.log(`waiting for a quiet GPU: ${sharedBy(share)}`)
      said = true
    }
    if (!this.spent) this.deps.log('no more waiting for a quiet GPU: the budget of the test spent')
    this.spent = true
  }
}

/** The message of a gate on `measured`: `what`, and the GPU's other users where they shared it. */
export function gateMessage(measured: Measured<unknown>, what = ''): string {
  if (!measured.shared) return what
  return what ? `${what}; ${measured.others}` : measured.others
}
