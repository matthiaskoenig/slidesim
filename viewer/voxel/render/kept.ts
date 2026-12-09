// The last few values of a cache (the vessels' lumen values per store, field and time), kept by
// the frame that last used each: past `limit`, the least recently used are dropped, but never one
// used in the frame at hand, so that a frame which wants more than `limit` (many panels playing
// many times ahead) does not drop what it reads again in the same frame, and read it again.

export class Kept<V> {
  readonly #limit: number
  /** The values by key, the least recently used first, with the frame each was last used in. */
  readonly #entries = new Map<string, { value: V; frame: number }>()

  constructor(limit: number) {
    this.#limit = limit
  }

  get size(): number {
    return this.#entries.size
  }

  /** The value of `key`, used in `frame`; undefined where none is kept. */
  get(key: string, frame: number): V | undefined {
    const entry = this.#entries.get(key)
    if (!entry) return undefined
    this.#entries.delete(key)
    this.#entries.set(key, { value: entry.value, frame })
    return entry.value
  }

  /** Whether a value of `key` is kept, without using it. */
  has(key: string): boolean {
    return this.#entries.has(key)
  }

  /** Keeps `value` for `key`, used in `frame`; the keys dropped to make room. */
  set(key: string, value: V, frame: number): string[] {
    this.#entries.delete(key)
    this.#entries.set(key, { value, frame })
    const dropped: string[] = []
    for (const [k, entry] of this.#entries) {
      if (this.#entries.size <= this.#limit) break
      if (entry.frame >= frame) continue
      this.#entries.delete(k)
      dropped.push(k)
    }
    return dropped
  }

  delete(key: string): void {
    this.#entries.delete(key)
  }
}
