<!--
  About this run, the same entry in the side panel for both kinds of store. Of a result on a mesh
  (its run information `run`, run-info.ts) a disclosure: the study and the scene, the builds of
  voxstrata and sbmlsim-core, the processes and threads, the solver's settings, when it started and
  finished, the wall time of each phase (a bar each, by the longest) and, in disclosures of their
  own, the study as run and its scene as JSON; nothing without it. Of a voxel store (the record of
  its run, `voxstrata.provenance`) a button which opens the record in a dialog
  (RunRecordDialog.vue), too wide for the side panel; a store written before the engine recorded
  its runs says so there. The shell reads the record again as the run goes on (its phases and its
  end change); a live run's arrives with its end.
-->
<script setup lang="ts">
import { computed, ref } from 'vue'
import type { RunRecord } from '../source/types'
import { formatDuration, phaseRows, runFacts } from './run-info'
import RunRecordDialog from './RunRecordDialog.vue'

const props = defineProps<{
  /** The record of the run, as last read; `null` where the store has none (yet). */
  record: RunRecord | null
  /** Why the record could not be read (a sentence); '' where it was. */
  error?: string | undefined
  /** The kind of the store: a mesh's shows nothing without a record, a voxel store's says so. */
  kind: 'fem' | 'voxel'
  /** The run's name in words (the study's), which the voxel record's dialog names. */
  title: string
  /** The store's URL: the tooltip of its name in the voxel record's dialog. */
  href: string
  /** The slide shown under the mesh, with what it is where it was registered onto the frame. */
  slide?: { name: string; note?: string | undefined } | undefined
}>()

const run = computed(() => (props.record?.kind === 'fem' ? props.record : undefined))
const facts = computed(() => {
  if (!run.value) return []
  const rows = runFacts(run.value.info, run.value.scene)
  const slide = props.slide
  // the slide is the viewer's, not the run's, so it goes after the run's own facts
  if (slide) {
    rows.push({ label: 'Slide', value: slide.note ? `${slide.name} (${slide.note})` : slide.name })
  }
  return rows
})
const phases = computed(() => (run.value ? phaseRows(run.value.info.phases) : []))
const json = (value: unknown) => JSON.stringify(value, null, 2)

/** The voxel record's dialog is open. */
const open = ref(false)
const records = computed(() => [
  {
    record: props.record?.kind === 'voxel' ? props.record : null,
    error: props.error,
    name: props.title,
    href: props.href,
  },
])
</script>

<template>
  <details v-if="kind === 'fem' && run" class="about">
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
        json(run.info.study)
      }}</pre>
    </details>
    <details class="json" data-json="scene">
      <summary class="label">The scene (JSON)</summary>
      <pre tabindex="0" role="region" aria-label="The scene, JSON">{{ json(run.info.scene) }}</pre>
    </details>
  </details>
  <div v-else-if="kind === 'voxel'" class="about-record">
    <button
      type="button"
      class="about-summary about-open heading"
      aria-haspopup="dialog"
      :aria-expanded="open"
      @click="open = true"
    >
      About this run
      <!-- it opens a window of its own -->
      <svg class="opens" viewBox="0 0 12 12" width="12" height="12" aria-hidden="true">
        <path d="M5 1.5H1.5v9h9V7M7 1.5h3.5V5M10.5 1.5 5.5 6.5" />
      </svg>
    </button>
    <RunRecordDialog :open="open" :records="records" @close="open = false" />
  </div>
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

.about-open {
  /* the summary's look: no box of a button */
  width: 100%;
  padding: 0;
  border: 0;
  background: none;
  color: var(--_fg);
  font-family: inherit;
  line-height: inherit;
  text-align: left;
}

.opens {
  flex: none;
  fill: none;
  stroke: var(--_fg-soft);
  stroke-width: 1.3;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.about-open:hover .opens {
  stroke: var(--_accent);
}

.about-summary::-webkit-details-marker {
  display: none;
}

/* the disclosure's triangle: right while closed, down while open (not on the voxel record's button,
   which opens a dialog, no expand in place) */
.about > .about-summary::before {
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

.about-record {
  min-width: 0;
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
