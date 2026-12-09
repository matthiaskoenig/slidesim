// A brick: one 64^3 chunk of an image's level at one output time, in one of the viewer's stores.

export interface BrickKey {
  /** The store's index in the viewer. */
  store: number
  /** The field or property. */
  image: string
  level: number
  /** The output time's index (0 for a property). */
  time: number
  /** The brick's index along x, y and z within its level. */
  x: number
  y: number
  z: number
}

export function brickId(k: BrickKey): string {
  return `${String(k.store)}/${k.image}/${String(k.level)}/${String(k.time)}/${String(k.x)},${String(k.y)},${String(k.z)}`
}
