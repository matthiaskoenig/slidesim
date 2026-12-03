// What the panels of the 3D view tell about their pictures, in the viewer's notice line: each
// sentence once, said of the panels which say it when others do not (`S: ...`).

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
