// The slots of the atlas: how many bricks a memory budget holds and how they tile the 3D texture,
// and which brick holds which slot, the least recently drawn giving its slot to a new one.
import { BRICK } from '../store/meta'

/** The bytes of one brick in the atlas (r32float). */
export const BRICK_BYTES = BRICK ** 3 * 4

/** A 3D texture is at most 2048 texels along each axis (WebGPU's default limit). */
const MAX_AXIS = Math.floor(2048 / BRICK)

/**
 * The slots of a budget, as a whole number of bricks laid out `[x, y, z]` with x and y equal powers
 * of two at most `z`, and no axis past the texture's limit.
 */
export function slotLayout(budgetBytes: number): { slots: number; axes: [number, number, number] } {
  const want = Math.max(1, Math.floor(budgetBytes / BRICK_BYTES))
  let best: [number, number, number] = [1, 1, 1]
  for (let xy = 1; xy <= MAX_AXIS; xy *= 2) {
    const z = Math.min(MAX_AXIS, Math.floor(want / (xy * xy)))
    if (z < xy) break
    if (xy * xy * z > best[0] * best[1] * best[2]) best = [xy, xy, z]
  }
  return { slots: best[0] * best[1] * best[2], axes: best }
}

export class SlotAllocator {
  readonly #slots: number
  readonly #slotOf = new Map<string, number>()
  readonly #idOf: (string | undefined)[]
  readonly #drawn: number[]
  #free: number[]

  constructor(slots: number) {
    this.#slots = slots
    this.#idOf = Array.from({ length: slots }, () => undefined)
    this.#drawn = Array.from({ length: slots }, () => -Infinity)
    this.#free = Array.from({ length: slots }, (_, i) => slots - 1 - i)
  }

  get slots(): number {
    return this.#slots
  }

  get used(): number {
    return this.#slotOf.size
  }

  has(id: string): boolean {
    return this.#slotOf.has(id)
  }

  slotOf(id: string): number | undefined {
    return this.#slotOf.get(id)
  }

  /** Marks the brick drawn in `frame`. */
  touch(id: string, frame: number): void {
    const slot = this.#slotOf.get(id)
    if (slot !== undefined) this.#drawn[slot] = frame
  }

  /**
   * A slot for brick `id` drawn in `frame`: a free one, else that of the least recently drawn brick
   * (`evicted`); `slot` -1 where every brick was drawn in `frame` itself.
   */
  acquire(id: string, frame: number): { slot: number; evicted?: string } {
    const held = this.#slotOf.get(id)
    if (held !== undefined) {
      this.#drawn[held] = frame
      return { slot: held }
    }
    let slot = this.#free.pop()
    let evicted: string | undefined
    if (slot === undefined) {
      let oldest = -1
      for (let s = 0; s < this.#slots; s++) {
        if (
          (this.#drawn[s] ?? 0) < frame &&
          (oldest < 0 || (this.#drawn[s] ?? 0) < (this.#drawn[oldest] ?? 0))
        ) {
          oldest = s
        }
      }
      if (oldest < 0) return { slot: -1 }
      slot = oldest
      evicted = this.#idOf[slot]
      if (evicted !== undefined) this.#slotOf.delete(evicted)
    }
    this.#slotOf.set(id, slot)
    this.#idOf[slot] = id
    this.#drawn[slot] = frame
    return evicted !== undefined ? { slot, evicted } : { slot }
  }

  /** Frees the slot of brick `id`. */
  release(id: string): void {
    const slot = this.#slotOf.get(id)
    if (slot === undefined) return
    this.#slotOf.delete(id)
    this.#idOf[slot] = undefined
    this.#drawn[slot] = -Infinity
    this.#free.push(slot)
  }
}
