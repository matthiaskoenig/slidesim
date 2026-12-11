// The selected variables as the page's URL holds them (`?vars=S,protein,pressure,zonation`): by
// name, a field before a cell value before an image of the imaging (`mri`) before the steady
// pressure before a fixed property of the same name; one which shares its name with one before it
// by its key (`cells:S`, `flow:pressure`, `property:S`). Names the store does not have are left
// out.
import type { LayerOption } from './types'

/** The keys of the variables `text` names, in its order, each once. */
export function parseVars(
  text: string | null | undefined,
  layers: readonly LayerOption[],
): string[] {
  const keys = new Set(layers.map((l) => l.key))
  const out: string[] = []
  for (const token of (text ?? '').split(',')) {
    const name = token.trim()
    if (!name) continue
    const key = keys.has(name)
      ? name
      : (
          layers.find((l) => l.kind === 'field' && l.id === name) ??
          layers.find((l) => l.kind === 'cells' && l.id === name) ??
          layers.find((l) => l.kind === 'imaging' && l.id === name) ??
          layers.find((l) => l.kind === 'flow' && l.id === name) ??
          layers.find((l) => l.kind === 'property' && l.id === name)
        )?.key
    if (key && !out.includes(key)) out.push(key)
  }
  return out
}

/** `keys` as the URL holds them: names, and keys where a name would mean another variable. */
export function formatVars(keys: readonly string[], layers: readonly LayerOption[]): string {
  return keys
    .map((key) => {
      const layer = layers.find((l) => l.key === key)
      if (!layer) return key
      const first = parseVars(layer.id, layers)[0]
      return first === key ? layer.id : key
    })
    .join(',')
}

/** The variables shown at first: those `text` names, else the first of `layers`. */
export function selectionOf(
  text: string | null | undefined,
  layers: readonly LayerOption[],
): string[] {
  const keys = parseVars(text, layers)
  if (keys.length > 0) return keys
  const first = layers[0]
  return first ? [first.key] : []
}
