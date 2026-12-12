<!--
  The information of a panel's image: an `i` button beside its menu, opening a popover with the
  image's description (its group's `voxstrata`, `ImageInfo`): its name, units and kind, what it
  shows, and how its values come about: the method, the level it is made at, its inputs and its
  parameters with their values, units and sources (numbered, each source once; a DOI a link). An
  image of a store written before the descriptions says so.
-->
<script setup lang="ts">
import { computed, onBeforeUnmount, ref, useId } from 'vue'
import { displayUnits } from './format'
import type { ImageInfo, Source } from '../../voxel/store/meta'

const props = defineProps<{
  /** The image's name in the store. */
  name: string
  info: ImageInfo | undefined
}>()

const id = useId()
const popover = ref<HTMLElement>()
const button = ref<HTMLButtonElement>()
const open = ref(false)

const KINDS: Record<ImageInfo['kind'], string> = {
  field: 'field',
  cell_state: 'cell state',
  observation: 'observation',
  property: 'property',
}

/** The sources of the parameters, each once, numbered by their first use. */
const sources = computed(() => {
  const list: Source[] = []
  const keys: string[] = []
  for (const p of props.info?.derivation.parameters ?? []) {
    if (!p.source) continue
    const key = `${p.source.citation}\u0000${p.source.doi ?? ''}`
    if (!keys.includes(key)) {
      keys.push(key)
      list.push(p.source)
    }
  }
  return { list, numberOf: (s: Source) => keys.indexOf(`${s.citation}\u0000${s.doi ?? ''}`) + 1 }
})

/** A value as written: up to 6 significant digits, an exponent where it is very small or large. */
function formatValue(v: number): string {
  if (v === 0) return '0'
  const a = Math.abs(v)
  const text =
    a >= 1e-3 && a < 1e6
      ? String(Number(v.toPrecision(6)))
      : (() => {
          const [m = '', e = ''] = v.toExponential(5).split('e')
          return `${String(Number(m))}e${String(Number(e))}`
        })()
  return text.replace(/-/g, '−')
}

/** The pieces of `text`, its web addresses as links. */
function linked(text: string): { text: string; href?: string }[] {
  const parts: { text: string; href?: string }[] = []
  let last = 0
  for (const m of text.matchAll(/https?:\/\/[^\s;,)]+[^\s;,.)]/g)) {
    const at = m.index
    if (at > last) parts.push({ text: text.slice(last, at) })
    parts.push({ text: m[0], href: m[0] })
    last = at + m[0].length
  }
  if (last < text.length) parts.push({ text: text.slice(last) })
  return parts
}

/** Places the popover under its button, inside the window (above it where there is more room). */
function place(): void {
  const p = popover.value
  const b = button.value
  if (!p || !b) return
  const r = b.getBoundingClientRect()
  const margin = 8
  const width = Math.min(560, window.innerWidth - 2 * margin)
  const below = window.innerHeight - r.bottom - margin - 6
  const above = r.top - margin - 6
  const up = below < 260 && above > below
  p.style.width = `${String(width)}px`
  p.style.left = `${String(Math.max(margin, Math.min(r.left, window.innerWidth - width - margin)))}px`
  p.style.maxHeight = `${String(Math.max(120, up ? above : below))}px`
  p.style.top = up ? '' : `${String(r.bottom + 6)}px`
  p.style.bottom = up ? `${String(window.innerHeight - r.top + 6)}px` : ''
}

/** Places the popover again as the page moves under it; not as the popover scrolls itself. */
function follow(event: Event): void {
  if (event.type === 'scroll' && popover.value?.contains(event.target as Node)) return
  place()
}

function onToggle(event: Event): void {
  const state = (event as ToggleEvent).newState
  if (state === 'open') {
    place()
    window.addEventListener('resize', follow)
    window.addEventListener('scroll', follow, true)
  } else {
    const now = focusedInTree()
    focusInside = now !== null && (popover.value?.contains(now) ?? false)
    window.removeEventListener('resize', follow)
    window.removeEventListener('scroll', follow, true)
  }
  open.value = state === 'open'
}

/** The element focused in the popover's tree (its shadow root's, inside the element). */
function focusedInTree(): Element | null {
  const root = popover.value?.getRootNode() as Document | ShadowRoot | undefined
  return root?.activeElement ?? null
}

/** The popover held the focus as it began to close. */
let focusInside = false

/**
 * Takes the focus once open, so that it scrolls by the keyboard. Closed, the focus it held goes
 * back to its button: the browser gives it to the element hosting the viewer's shadow root, the
 * element the page sees focused, which would lose the reader's place.
 */
function onShown(event: Event): void {
  const p = popover.value
  if ((event as ToggleEvent).newState === 'open') {
    p?.focus({ preventScroll: true })
    return
  }
  const now = focusedInTree()
  if (focusInside && (now === null || (p?.contains(now) ?? false))) button.value?.focus()
  focusInside = false
}

onBeforeUnmount(() => {
  window.removeEventListener('resize', follow)
  window.removeEventListener('scroll', follow, true)
})
</script>

<template>
  <button
    ref="button"
    type="button"
    class="info-button"
    :popovertarget="id"
    :aria-expanded="open"
    :aria-label="`about ${name}`"
    :title="`about ${name}`"
  >
    i
  </button>
  <div
    :id="id"
    ref="popover"
    popover="auto"
    tabindex="0"
    class="info"
    role="dialog"
    :aria-label="`about ${name}`"
    @beforetoggle="onToggle"
    @toggle="onShown"
  >
    <template v-if="info">
      <header class="info-head">
        <h3 class="long-name">{{ info.long_name }}</h3>
        <span v-if="info.units" class="info-chip units">{{ displayUnits(info.units) }}</span>
        <span v-else class="info-chip units soft">no units</span>
        <span class="info-chip kind">{{ KINDS[info.kind] ?? info.kind }}</span>
        <span class="image-name">{{ name }}</span>
      </header>
      <p class="description">
        <template v-for="(part, k) in linked(info.description)" :key="k">
          <a v-if="part.href" :href="part.href" target="_blank" rel="noopener">{{ part.text }}</a>
          <template v-else>{{ part.text }}</template>
        </template>
      </p>
      <h4>Derivation</h4>
      <p class="method">
        <template v-for="(part, k) in linked(info.derivation.method)" :key="k">
          <a v-if="part.href" :href="part.href" target="_blank" rel="noopener">{{ part.text }}</a>
          <template v-else>{{ part.text }}</template>
        </template>
      </p>
      <p v-if="info.derivation.level != null" class="level">
        Made at level {{ info.derivation.level }} of the pyramid.
      </p>
      <template v-if="info.derivation.inputs.length">
        <h4>Inputs</h4>
        <ul class="inputs">
          <li v-for="(input, k) in info.derivation.inputs" :key="k" data-input>
            <span class="name">{{ input.name }}</span><span
              v-if="input.compartment"
              class="compartment"
            >
              in {{ input.compartment }}</span
            ><span class="role">: {{ input.role }}</span>
          </li>
        </ul>
      </template>
      <template v-if="info.derivation.parameters.length">
        <h4>Parameters</h4>
        <table class="parameters">
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col" class="num">Value</th>
              <th scope="col">Units</th>
              <th scope="col" class="num">Source</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(p, k) in info.derivation.parameters" :key="k" :data-parameter="p.name">
              <th scope="row">{{ p.name }}</th>
              <td class="num value">{{ formatValue(p.value) }}</td>
              <td class="param-units">{{ displayUnits(p.units) }}</td>
              <td class="num source">
                <span v-if="p.source" :title="p.source.citation"
                  >[{{ sources.numberOf(p.source) }}]</span
                >
                <span v-else class="soft" title="a choice of the model">model</span>
              </td>
            </tr>
          </tbody>
        </table>
        <ol v-if="sources.list.length" class="sources">
          <li v-for="(s, k) in sources.list" :key="k" data-source>
            <span class="source-number">[{{ k + 1 }}]</span>
            <span class="citation"
              >{{ s.citation
              }}<template v-if="s.doi"
                >.
                <a :href="`https://doi.org/${s.doi}`" target="_blank" rel="noopener"
                  >doi:{{ s.doi }}</a
                ></template
              ></span
            >
          </li>
        </ol>
      </template>
    </template>
    <p v-else class="not-recorded">
      Not recorded: this store was written before the engine described its images, so
      <span class="name">{{ name }}</span> has no description.
    </p>
  </div>
</template>

<style scoped>
.info-button {
  flex: none;
  box-sizing: border-box;
  width: 20px;
  height: 20px;
  margin: 0;
  padding: 0;
  border: 1px solid var(--_line);
  border-radius: 50%;
  background: var(--_bg-card);
  font-family: Georgia, 'Times New Roman', serif;
  font-size: 12px;
  font-style: italic;
  font-weight: 600;
  line-height: 1;
  color: var(--_fg-soft);
  cursor: pointer;
}
.info-button:hover {
  border-color: var(--_fg-soft);
  color: var(--_fg);
}
.info-button:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: 1px;
}
.info-button[aria-expanded='true'] {
  color: var(--_accent);
  border-color: var(--_accent);
}
.info {
  position: fixed;
  inset: auto;
  box-sizing: border-box;
  margin: 0;
  padding: 12px 14px 14px;
  overflow: auto;
  color: var(--_fg);
  background: var(--_bg-card);
  border: 1px solid var(--_line);
  border-radius: var(--_radius);
  box-shadow: 0 10px 32px rgb(0 0 0 / 20%);
  font-family: var(--_font);
  font-size: 12.5px;
  line-height: 1.5;
}
.info:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: -2px;
}
.info-head {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: baseline;
  margin-bottom: 6px;
}
.long-name {
  margin: 0 4px 0 0;
  font-size: 14px;
  font-weight: 600;
}
.info-chip {
  padding: 0 7px;
  border: 1px solid var(--_line);
  border-radius: 999px;
  color: var(--_fg-soft);
  font-size: 11px;
  line-height: 18px;
  white-space: nowrap;
}
.info-chip.units:not(.soft) {
  color: var(--_fg);
}
.image-name {
  margin-left: auto;
  color: var(--_fg-soft);
}
/* an image's name, in the text's font as everywhere in the viewer (its menus, the descriptions) */
.name {
  font-weight: 600;
}
p {
  margin: 0 0 8px;
}
h4 {
  margin: 12px 0 4px;
  color: var(--_fg-soft);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.method {
  overflow-wrap: anywhere;
}
.level {
  color: var(--_fg-soft);
}
.inputs {
  margin: 0;
  padding-left: 18px;
}
.inputs li + li {
  margin-top: 1px;
}
.role {
  color: var(--_fg-soft);
}
.parameters {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
.parameters th,
.parameters td {
  padding: 2px 10px 2px 0;
  text-align: left;
  vertical-align: baseline;
}
.parameters th:last-child,
.parameters td:last-child {
  padding-right: 0;
}
.parameters thead th {
  color: var(--_fg-soft);
  font-size: 11px;
  font-weight: 600;
  border-bottom: 1px solid var(--_line);
}
.parameters tbody th {
  font-weight: 400;
}
.parameters tbody tr + tr > * {
  border-top: 1px solid color-mix(in srgb, var(--_line) 60%, transparent);
}
.parameters .num {
  text-align: right;
}
.value,
.param-units,
.source {
  white-space: nowrap;
}
.source {
  color: var(--_fg-soft);
}
.sources {
  margin: 8px 0 0;
  padding: 0;
  list-style: none;
  color: var(--_fg-soft);
  font-size: 11.5px;
}
.sources li {
  display: flex;
  gap: 6px;
}
.sources li + li {
  margin-top: 3px;
}
.source-number {
  flex: none;
  min-width: 2.2em;
  font-variant-numeric: tabular-nums;
}
.citation {
  overflow-wrap: anywhere;
}
.soft {
  color: var(--_fg-soft);
}
a {
  color: var(--_accent);
  text-decoration: none;
  overflow-wrap: anywhere;
}
a:hover {
  text-decoration: underline;
}
.not-recorded {
  margin: 0;
  color: var(--_fg-soft);
}
</style>
