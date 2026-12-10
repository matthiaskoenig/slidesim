// What the panels of the 3D view tell about their pictures, in the viewer's notice line: each
// sentence once, said of the panels which say it when others do not (`S: ...`); and what each
// told of its last frame, kept by panel (`told`).

/** A panel's sentences, and the name of its variable. */
export interface PanelNotices {
  label: string
  sentences: readonly string[]
}

/**
 * The sentences of `panels`, each once in the order they come: as it is when every panel says it,
 * else after the variables of those which do (`S, P: ...`).
 */
export function groupNotices(panels: readonly PanelNotices[]): string[] {
  const by = new Map<string, string[]>()
  for (const { label, sentences } of panels) {
    for (const sentence of new Set(sentences))
      by.set(sentence, [...(by.get(sentence) ?? []), label])
  }
  return [...by].map(([sentence, labels]) =>
    labels.length < panels.length ? `${labels.join(', ')}: ${sentence}` : sentence,
  )
}

/**
 * `record` with `entry` at `key` (what panel `key` told of the frame it drew): the same record
 * when it holds an equal entry there (its fields the same, an array field by its elements), as a
 * frame which drew what the one before did tells the same, so that what reads the record (the
 * notes, the canvas's description) is not run again for nothing.
 */
export function told<T extends Record<string, unknown>>(
  record: Record<string, T | undefined>,
  key: string,
  entry: T,
): Record<string, T | undefined> {
  const was = record[key]
  const same = (a: unknown, b: unknown) =>
    Array.isArray(a) && Array.isArray(b)
      ? a.length === b.length && a.every((x, k) => Object.is(x, b[k]))
      : Object.is(a, b)
  if (was && Object.keys(entry).every((name) => same(was[name], entry[name]))) return record
  return { ...record, [key]: entry }
}

/** An error (or a message) as a sentence: capitalised, ended by a stop; empty for none. */
export function errorSentence(e: unknown): string {
  const text = e instanceof Error ? e.message : String(e)
  if (!text) return ''
  const capital = text.charAt(0).toUpperCase() + text.slice(1)
  return /[.!?]$/.test(capital) ? capital : `${capital}.`
}
