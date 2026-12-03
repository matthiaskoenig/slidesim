// The ink of the page: the colour of its text where a view lies (theme.css `--_fg`, dark on a
// light page, light on a dark one), which lines drawn faint over a see-through picture take, so
// that they read where the picture is clear. Followed as the scheme changes: the system's, a
// page's own (an attribute of its root or body, as a theme toggle sets it) or the viewer's
// `theme`.

/** The colour `text` (a computed `rgb(...)`) as 0 to 1; none when it is no such colour. */
export function parseInk(text: string): [number, number, number] | undefined {
  const m = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/.exec(text)
  if (!m) return undefined
  const [r, g, b] = [m[1], m[2], m[3]].map((v) => Number(v) / 255)
  if (r === undefined || g === undefined || b === undefined) return undefined
  return [r, g, b]
}

/**
 * Calls `changed` with the ink of `element` now (`first` true) and whenever it changes; returns
 * the end of the watch.
 */
export function watchInk(
  element: Element,
  changed: (ink: [number, number, number], first: boolean) => void,
): () => void {
  let last = ''
  const check = (first: boolean) => {
    const text = getComputedStyle(element).color
    if (text === last) return
    last = text
    const ink = parseInk(text)
    if (ink) changed(ink, first)
  }
  check(true)
  const again = () => {
    check(false)
  }
  const media = matchMedia('(prefers-color-scheme: dark)')
  media.addEventListener('change', again)
  const observer = new MutationObserver(again)
  const root = element.getRootNode()
  const host = root instanceof ShadowRoot ? root.host : undefined
  for (const target of [document.documentElement, document.body, host]) {
    if (target) observer.observe(target, { attributes: true })
  }
  return () => {
    media.removeEventListener('change', again)
    observer.disconnect()
  }
}
