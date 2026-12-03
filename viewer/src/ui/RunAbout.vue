<!--
  About this run: a disclosure with the information of the run (`run`, run-info.ts): the study and
  the scene, the builds of slidesim and sbmlsim-core, the processes and threads, the solver's
  settings, when it started and finished, the wall time of each phase (a bar each, by the longest)
  and, in disclosures of their own, the study as run and its scene as JSON. Read again as the run
  goes on (its phases and its end change); a live run's arrives with its end. Nothing without it.
-->
<script setup lang="ts">
import { computed, shallowRef, watch } from 'vue'
import type { ResultSource, RunInfo } from '../source/types'
import { isAbort } from './frames'
import { formatDuration, phaseRows, runFacts } from './run-info'

const props = defineProps<{
  source: ResultSource
  /** The root attribute `scene`: the scene's file. */
  scene: string
  /** The output times written: a run going on is read again as they grow. */
  written: number
  /** The run ended. */
  complete: boolean
  /** The slide shown under the mesh, with what it is where it was registered onto the frame. */
  slide?: { name: string; note?: string | undefined } | undefined
}>()

const emit = defineEmits<{
  /** Reading the run information failed: what to tell; `''` once a read succeeds again. */
  error: [message: string]
}>()

const run = shallowRef<RunInfo | null>(null)
let controller: AbortController | undefined
watch(
  () => [props.written, props.complete] as const,
  () => {
    const source = props.source
    if (!source.run) return
    controller?.abort()
    const ours = new AbortController()
    controller = ours
    source
      .run(ours.signal)
      .then((next) => {
        if (ours.signal.aborted) return
        emit('error', '')
        if (next) run.value = next
      })
      .catch((error: unknown) => {
        if (isAbort(error)) return
        const why = error instanceof Error ? error.message : String(error)
        emit('error', `the run information could not be read: ${why}`)
      })
  },
  { immediate: true },
)

const facts = computed(() => {
  if (!run.value) return []
  const rows = runFacts(run.value, props.scene)
  const slide = props.slide
  // the slide is the viewer's, not the run's, so it goes after the run's own facts
  if (slide) {
    rows.push({ label: 'Slide', value: slide.note ? `${slide.name} (${slide.note})` : slide.name })
  }
  return rows
})
const phases = computed(() => (run.value ? phaseRows(run.value.phases) : []))
const json = (value: unknown) => JSON.stringify(value, null, 2)
</script>

<template>
  <details v-if="run" class="about">
    <summary class="about-summary heading">About this run</summary>
    <dl class="facts">
      <template v-for="fact in facts" :key="fact.label">
        <dt class="label">{{ fact.label }}</dt>
        <dd :data-fact="fact.label">{{ fact.value }}</dd>
      </template>
    </dl>
    <table v-if="phases.length" class="phases">
      <caption class="label">
        Wall time per phase
        <span class="phases-note">(process 0)</span>
      </caption>
      <tbody>
        <tr v-for="p in phases" :key="p.name" :data-phase="p.name">
          <th scope="row">{{ p.name }}</th>
          <td class="phase-bar" aria-hidden="true">
            <span :style="{ width: `${String(100 * p.share)}%` }"></span>
          </td>
          <td class="phase-time">{{ formatDuration(p.seconds) }}</td>
        </tr>
      </tbody>
    </table>
    <details class="json" data-json="study">
      <summary class="label">The study as run (JSON)</summary>
      <pre tabindex="0" role="region" aria-label="The study as run, JSON">{{
        json(run.study)
      }}</pre>
    </details>
    <details class="json" data-json="scene">
      <summary class="label">The scene (JSON)</summary>
      <pre tabindex="0" role="region" aria-label="The scene, JSON">{{ json(run.scene) }}</pre>
    </details>
  </details>
</template>

<style scoped>
.about {
  min-width: 0;
}

.about-summary {
  display: flex;
  gap: 6px;
  align-items: center;
  min-height: 22px;
  cursor: pointer;
  list-style: none;
}

.about-summary::-webkit-details-marker {
  display: none;
}

/* the disclosure's triangle: right while closed, down while open */
.about-summary::before {
  flex: none;
  width: 0;
  height: 0;
  border-top: 4px solid transparent;
  border-bottom: 4px solid transparent;
  border-left: 6px solid var(--_fg-soft);
  content: '';
  transition: transform 0.12s;
}

.about[open] > .about-summary::before {
  transform: rotate(90deg);
}

.about-summary:focus-visible,
.json summary:focus-visible,
pre:focus-visible {
  border-radius: 4px;
  outline: 2px solid var(--_accent);
  outline-offset: 1px;
}

.facts {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  align-items: baseline;
  gap: 3px 10px;
  margin: 8px 0 0;
}

.facts dt {
  line-height: inherit;
}

.facts dd {
  min-width: 0;
  margin: 0;
  overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums;
}

.phases {
  width: 100%;
  margin-top: 10px;
  border-collapse: collapse;
}

.phases caption {
  margin-bottom: 3px;
  text-align: left;
}

.phases-note {
  white-space: nowrap;
}

.phases th {
  padding: 1px 8px 1px 0;
  font-weight: 400;
  text-align: left;
  white-space: nowrap;
}

.phase-bar {
  width: 100%;
  padding: 0;
}

.phase-bar span {
  display: block;
  min-width: 1px;
  height: 6px;
  border-radius: 3px;
  background: var(--_accent);
}

.phase-time {
  padding: 1px 0 1px 8px;
  font-variant-numeric: tabular-nums;
  text-align: right;
  white-space: nowrap;
}

.json {
  margin-top: 8px;
}

.json summary {
  cursor: pointer;
}

pre {
  overflow: auto;
  max-height: 320px;
  margin: 4px 0 0;
  padding: 6px 8px;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-card);
  font-size: var(--_font-size-small);
  line-height: 1.35;
}
</style>
