// A cache of the least recently used entries, bounded by their bytes: the slide's tiles on the
// GPU. An entry in use (`keep`) is never evicted, so the bound may be exceeded by those alone.

export class LruBytes<V> {
  /** Insertion order is use order: the first entry is the least recently used. */
  private readonly entries = new Map<string, { value: V; bytes: number }>()
  private total = 0

  constructor(
    /** The bytes the entries may hold together. */
    private limit: number,
    /** Called with each entry which leaves the cache (evicted, replaced, deleted or cleared). */
    private readonly release: (value: V) => void = () => undefined,
  ) {}

  /** The bytes the entries may hold together. */
  get budget(): number {
    return this.limit
  }

  /** A new budget; a smaller one evicts down to it, but for `keep`. */
  setBudget(bytes: number, keep: ReadonlySet<string> = new Set()): void {
    this.limit = bytes
    this.evict(keep)
  }

  /** The bytes of the entries. */
  get bytes(): number {
    return this.total
  }

  get size(): number {
    return this.entries.size
  }

  has(key: string): boolean {
    return this.entries.has(key)
  }

  /** The entry of `key`, now the most recently used. */
  get(key: string): V | undefined {
    const entry = this.entries.get(key)
    if (!entry) return undefined
    this.entries.delete(key)
    this.entries.set(key, entry)
    return entry.value
  }

  /** The entry of `key` without using it. */
  peek(key: string): V | undefined {
    return this.entries.get(key)?.value
  }

  /** Adds `value` as the most recently used; then evicts down to the budget, but for `keep`. */
  set(key: string, value: V, bytes: number, keep: ReadonlySet<string> = new Set()): void {
    this.delete(key)
    this.entries.set(key, { value, bytes })
    this.total += bytes
    this.evict(new Set([...keep, key]))
  }

  /** Evicts the least recently used entries but `keep` until the bytes are within the budget. */
  evict(keep: ReadonlySet<string> = new Set()): void {
    for (const [key, entry] of this.entries) {
      if (this.total <= this.limit) return
      if (keep.has(key)) continue
      this.entries.delete(key)
      this.total -= entry.bytes
      this.release(entry.value)
    }
  }

  delete(key: string): void {
    const entry = this.entries.get(key)
    if (!entry) return
    this.entries.delete(key)
    this.total -= entry.bytes
    this.release(entry.value)
  }

  clear(): void {
    for (const key of [...this.entries.keys()]) this.delete(key)
  }
}
