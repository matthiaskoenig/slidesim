// The vessel trees of the 3D view in the page's URL: `trees=A,V` the trees shown (absent: all of
// the result's; `none`: none), `vop=0.5` the vessels' opacity (absent: 1, opaque), `wtrees=1`
// the whole trees (absent: cut by the mesh's box). A value the view does not take is shown as
// the default, with a note which says so (view3d.ts `Parsed`): a tree the result has not is left
// out (all of them shown when it names none the result has).
import { computed, ref, watch, type WritableComputedRef } from 'vue'
import type { Parsed } from './view3d'

/** The word of `trees=` for no tree shown (empty is all of them). */
export const NO_TREES = 'none'

/**
 * The trees of `trees=` among the result's `trees`, in their order: all for none given, none for
 * `none`; a name the result has not is left out, and said; all of them where it names none the
 * result has.
 */
export function parseTrees(text: string | undefined, trees: readonly string[]): Parsed<string[]> {
  if (!text) return { value: [...trees], note: '' }
  if (text === NO_TREES) return { value: [], note: '' }
  const given = text.split(',').filter(Boolean)
  const unknown = given.filter((name) => !trees.includes(name))
  const known = trees.filter((name) => given.includes(name))
  if (unknown.length === 0) return { value: known, note: '' }
  const which =
    `The result has no vessel tree${unknown.length === 1 ? '' : 's'} ${unknown.join(', ')} ` +
    `(it has ${trees.join(', ')})`
  if (known.length === 0) return { value: [...trees], note: `${which}: all are shown.` }
  return { value: known, note: `${which}.` }
}

/** `shown` of the result's `trees` as `trees=` takes them: empty for all of them. */
export function formatTrees(shown: readonly string[], trees: readonly string[]): string {
  const kept = trees.filter((name) => shown.includes(name))
  if (kept.length === trees.length) return ''
  return kept.length === 0 ? NO_TREES : kept.join(',')
}

/** The vessels' opacity of `vop=`: a share from 0 to 1; else opaque. */
export function parseVesselOpacity(text: string | undefined): Parsed<number> {
  if (!text) return { value: 1, note: '' }
  const value = Number(text)
  if (Number.isFinite(value) && value >= 0 && value <= 1) return { value, note: '' }
  return {
    value: 1,
    note: `The vessels' opacity ${text} is not a share from 0 to 1: they are opaque.`,
  }
}

/** The vessels' opacity as `vop=` takes it: empty for opaque. */
export function formatVesselOpacity(opacity: number): string {
  return opacity === 1 ? '' : String(opacity)
}

/** The whole trees of `wtrees=`: `1` on, `0` (or none) off; else off. */
export function parseWholeTrees(text: string | undefined): Parsed<boolean> {
  if (!text || text === '0') return { value: false, note: '' }
  if (text === '1') return { value: true, note: '' }
  return {
    value: false,
    note: `The whole trees ${text} is neither 1 nor 0: the trees are cut by the mesh's box.`,
  }
}

/** The whole trees as `wtrees=` takes them: empty for off. */
export function formatWholeTrees(on: boolean): string {
  return on ? '1' : ''
}

/** The parameters of the address of the vessels. */
export type VesselParam = 'trees' | 'vop' | 'wtrees'

/** What the vessels' controls and canvases share: the trees shown and their opacity. */
export interface VesselView {
  /** The trees shown, in the result's order; set by the user, it is reported. */
  shown: WritableComputedRef<string[]>
  /** The vessels' opacity, 0 to 1; set by the user, it is reported. */
  opacity: WritableComputedRef<number>
  /** The whole trees (else cut by the mesh's box); set by the user, it is reported. */
  whole: WritableComputedRef<boolean>
}

/**
 * The trees shown, the vessels' opacity and the whole trees of a result with the vessel trees
 * `trees`, from the host's `trees=`, `vop=` and `wtrees=` (`given`): what they give that the view
 * does not take is shown as the default and said (`note`, until the user chooses again), and the
 * address takes it as shown (`report`); the user's choices are reported as the address holds
 * them. The host's later values are shown, not reported back.
 */
export function vesselView(
  trees: readonly string[],
  given: () => { trees: string | undefined; vop: string | undefined; wtrees?: string | undefined },
  report: (name: VesselParam, text: string) => void,
  note: (name: VesselParam, note: string) => void,
): VesselView {
  const first = given()
  const parsedTrees = parseTrees(first.trees, trees)
  const parsedOpacity = parseVesselOpacity(first.vop)
  const parsedWhole = parseWholeTrees(first.wtrees)
  const shown = ref(parsedTrees.value)
  const opacity = ref(parsedOpacity.value)
  const whole = ref(parsedWhole.value)
  if (trees.length > 0) {
    note('trees', parsedTrees.note)
    note('vop', parsedOpacity.note)
    note('wtrees', parsedWhole.note)
    if (first.wtrees !== undefined && first.wtrees !== formatWholeTrees(whole.value)) {
      report('wtrees', formatWholeTrees(whole.value))
    }
    if (first.trees !== undefined && first.trees !== formatTrees(shown.value, trees)) {
      report('trees', formatTrees(shown.value, trees))
    }
    if (first.vop !== undefined && first.vop !== formatVesselOpacity(opacity.value)) {
      report('vop', formatVesselOpacity(opacity.value))
    }
  }
  watch(
    () => given().trees,
    (text) => {
      if (trees.length === 0 || (text ?? '') === formatTrees(shown.value, trees)) return
      const { value, note: said } = parseTrees(text, trees)
      shown.value = value
      note('trees', said)
    },
  )
  watch(
    () => given().vop,
    (text) => {
      if (trees.length === 0 || (text ?? '') === formatVesselOpacity(opacity.value)) return
      const { value, note: said } = parseVesselOpacity(text)
      opacity.value = value
      note('vop', said)
    },
  )
  watch(
    () => given().wtrees,
    (text) => {
      if (trees.length === 0 || (text ?? '') === formatWholeTrees(whole.value)) return
      const { value, note: said } = parseWholeTrees(text)
      whole.value = value
      note('wtrees', said)
    },
  )
  return {
    whole: computed({
      get: () => whole.value,
      set: (next) => {
        whole.value = next
        note('wtrees', '')
        report('wtrees', formatWholeTrees(next))
      },
    }),
    shown: computed({
      get: () => shown.value,
      set: (next) => {
        shown.value = trees.filter((name) => next.includes(name))
        note('trees', '')
        report('trees', formatTrees(shown.value, trees))
      },
    }),
    opacity: computed({
      get: () => opacity.value,
      set: (next) => {
        opacity.value = next
        note('vop', '')
        report('vop', formatVesselOpacity(next))
      },
    }),
  }
}
