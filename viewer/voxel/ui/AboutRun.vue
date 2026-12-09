<!--
  About this run: a dialog with the record of a store's run (`slidesim.provenance`, run-record.ts)
  in sections: the inputs (each stored one downloadable), the grid and what it is made of, the run
  and its runtimes, the engine and the machine, and the study as the run loaded it. A store written
  before the engine recorded its runs says so. With several stores, a menu picks the store.
-->
<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { VoxelMeta } from '../store/meta'
import type { VoxelStore } from '../store/open'
import {
  commandArgs,
  compositionFacts,
  engineFacts,
  infrastructureFacts,
  inputRows,
  memoryFacts,
  phaseRows,
  runFacts,
  treeRows,
  voxelFacts,
} from './run-record'
import { formatDuration } from '../../src/ui/run-info'

const props = defineProps<{
  open: boolean
  stores: VoxelStore[]
  names: string[]
}>()

const emit = defineEmits<{ close: [] }>()

const dialog = ref<HTMLDialogElement>()
const chosen = ref(0)
const failure = ref('')

watch(
  () => props.open,
  (open) => {
    const d = dialog.value
    if (!d) return
    if (open && !d.open) {
      failure.value = ''
      d.showModal()
    } else if (!open && d.open) {
      d.close()
    }
  },
  { flush: 'post' },
)

const store = computed(() => props.stores[chosen.value])
const meta = computed<VoxelMeta | undefined>(() => store.value?.meta)
const record = computed(() => meta.value?.provenance)

const inputs = computed(() => (record.value ? inputRows(record.value) : []))
const trees = computed(() => (record.value ? treeRows(record.value) : []))
const phases = computed(() => (record.value ? phaseRows(record.value) : []))
const settings = computed(() => JSON.stringify(record.value?.settings ?? {}, null, 2))

/** The stored copy of the study as the run loaded it. */
const RESOLVED = 'inputs/study.resolved.json'

/** The file name of the stored copy at `path`. */
function fileOf(path: string): string {
  return path.split('/').pop() ?? path
}

/** Saves the stored input at `path` as its file, from the store's bytes (any origin, a folder). */
async function download(path: string): Promise<void> {
  const s = store.value
  if (!s) return
  failure.value = ''
  try {
    const blob = await s.input(path)
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = fileOf(path)
    a.click()
    setTimeout(() => {
      URL.revokeObjectURL(url)
    }, 10_000)
  } catch (err) {
    failure.value = String(err instanceof Error ? err.message : err)
  }
}

/** Closes on a click on the backdrop, outside the dialog's box. */
function onClick(event: MouseEvent): void {
  if (event.target === dialog.value) emit('close')
}
</script>

<template>
  <dialog
    ref="dialog"
    class="about"
    aria-labelledby="about-title"
    @close="emit('close')"
    @click="onClick"
  >
    <header class="about-head">
      <h2 id="about-title">About this run</h2>
      <select v-if="names.length > 1" v-model.number="chosen" aria-label="store of the record">
        <option v-for="(name, i) in names" :key="i" :value="i">{{ name }}</option>
      </select>
      <span v-else class="store-name" :title="meta?.href">{{ names[0] }}</span>
      <button type="button" class="close" aria-label="close" @click="emit('close')">×</button>
    </header>
    <div v-if="!record" class="about-body">
      <p class="not-recorded" role="note">
        Not recorded: this store was written before the engine recorded its runs, so it holds
        neither the record of its run nor the descriptions of its images.
      </p>
    </div>
    <div v-else class="about-body">
      <p v-if="failure" class="failure" role="alert">{{ failure }}</p>
      <section class="card wide" data-section="Simulation">
        <h3>Simulation</h3>
        <table class="grid-table inputs">
          <thead>
            <tr>
              <th scope="col">Input</th>
              <th scope="col">File</th>
              <th scope="col" class="num">Size</th>
              <th scope="col">SHA-256</th>
              <th scope="col"><span class="visually-hidden">Copy</span></th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in inputs" :key="row.role" :data-input="row.role">
              <th scope="row">{{ row.role }}</th>
              <td class="file">{{ row.file.name }}</td>
              <td class="num">{{ row.size }}</td>
              <td class="hash" :title="row.file.sha256">{{ row.file.sha256.slice(0, 16) }}</td>
              <td class="action">
                <a
                  v-if="row.file.stored"
                  :href="store?.inputUrl(row.file.stored) ?? '#'"
                  :download="fileOf(row.file.stored)"
                  @click.prevent="download(row.file.stored)"
                  >Download</a
                >
                <span
                  v-else
                  class="soft"
                  title="the vessel set is large: the store does not copy it"
                  >not stored</span
                >
              </td>
            </tr>
          </tbody>
        </table>
      </section>

      <section class="card" data-section="Voxels">
        <h3>Voxels</h3>
        <dl class="facts">
          <template v-for="f in voxelFacts(record)" :key="f.label">
            <dt>{{ f.label }}</dt>
            <dd :title="f.title">{{ f.value }}</dd>
          </template>
        </dl>
      </section>

      <section class="card" data-section="Composition">
        <h3>Composition</h3>
        <dl class="facts">
          <template v-for="f in compositionFacts(record)" :key="f.label">
            <dt>{{ f.label }}</dt>
            <dd>{{ f.value }}</dd>
          </template>
        </dl>
        <table v-if="trees.length" class="grid-table trees">
          <thead>
            <tr>
              <th scope="col">Tree</th>
              <th scope="col" class="num">Pieces</th>
              <th scope="col" class="num">Terminals</th>
              <th scope="col" class="num">Roots</th>
              <th scope="col" class="num">Lumen</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="t in trees" :key="t.tree" :data-tree="t.tree">
              <th scope="row">{{ t.tree }}</th>
              <td class="num">{{ t.pieces }}</td>
              <td class="num">{{ t.terminals }}</td>
              <td class="num">{{ t.roots }}</td>
              <td class="num">{{ t.lumen }}</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section class="card" data-section="Run">
        <h3>Run</h3>
        <dl class="facts">
          <template v-for="f in runFacts(record)" :key="f.label">
            <dt>{{ f.label }}</dt>
            <dd>{{ f.value }}</dd>
          </template>
        </dl>
        <p class="command" aria-label="command line">
          <template v-for="(arg, k) in commandArgs(record)" :key="k"
            ><span class="arg">{{ arg }}</span
            >{{ ' ' }}</template
          >
        </p>
      </section>

      <section class="card" data-section="Runtimes">
        <h3>Runtimes</h3>
        <p v-if="!record.runtimes" class="soft">Not recorded: the run has not ended.</p>
        <template v-else>
          <table class="phases">
            <tbody>
              <tr v-for="p in phases" :key="p.name" :data-phase="p.name">
                <th scope="row">{{ p.name }}</th>
                <td class="bar" aria-hidden="true">
                  <span :style="{ width: `${String(100 * p.share)}%` }"></span>
                </td>
                <td class="num">{{ p.time }}</td>
              </tr>
            </tbody>
          </table>
          <table v-if="record.runtimes.fields.length" class="grid-table fields">
            <thead>
              <tr>
                <th scope="col">Field</th>
                <th scope="col" class="num">Plan</th>
                <th scope="col" class="num">Steps</th>
                <th scope="col" class="num">Output</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="f in record.runtimes.fields" :key="f.field">
                <th scope="row">{{ f.field }}</th>
                <td class="num">{{ formatDuration(f.plan_s) }}</td>
                <td class="num">{{ formatDuration(f.steps_s) }}</td>
                <td class="num">{{ formatDuration(f.output_s) }}</td>
              </tr>
            </tbody>
          </table>
          <dl class="facts">
            <template v-for="f in memoryFacts(record)" :key="f.label">
              <dt>{{ f.label }}</dt>
              <dd>{{ f.value }}</dd>
            </template>
          </dl>
        </template>
      </section>

      <section class="card" data-section="Engine">
        <h3>Engine</h3>
        <dl class="facts">
          <template v-for="f in engineFacts(record)" :key="f.label">
            <dt>{{ f.label }}</dt>
            <dd :title="f.title">{{ f.value }}</dd>
          </template>
        </dl>
      </section>

      <section class="card" data-section="Infrastructure">
        <h3>Infrastructure</h3>
        <dl class="facts">
          <template v-for="(f, k) in infrastructureFacts(record)" :key="k">
            <dt>{{ f.label }}</dt>
            <dd>{{ f.value }}</dd>
          </template>
        </dl>
      </section>

      <section class="card wide" data-section="Settings">
        <h3>Settings</h3>
        <p class="soft">
          The study as the run loaded it, its defaults filled in.
          <a
            :href="store?.inputUrl(RESOLVED) ?? '#'"
            :download="fileOf(RESOLVED)"
            @click.prevent="download(RESOLVED)"
            >Download {{ fileOf(RESOLVED) }}</a
          >
        </p>
        <details class="json">
          <summary>The settings (JSON)</summary>
          <pre tabindex="0" aria-label="the settings, JSON">{{ settings }}</pre>
        </details>
      </section>
    </div>
  </dialog>
</template>

<style scoped>
.about {
  width: min(960px, calc(100vw - 32px));
  max-height: calc(100vh - 48px);
  padding: 0;
  overflow: hidden;
  color: var(--_fg);
  background: var(--_bg);
  border: 1px solid var(--_line);
  border-radius: var(--_radius);
  box-shadow: 0 12px 40px rgb(0 0 0 / 22%);
  font-family: var(--_font);
  font-size: 13px;
  line-height: 1.45;
}
.about[open] {
  display: flex;
  flex-direction: column;
}
.about::backdrop {
  background: rgb(16 24 40 / 40%);
}
.about-head {
  display: flex;
  gap: 10px;
  align-items: center;
  padding: 12px 16px;
  border-bottom: 1px solid var(--_line);
}
.about-head h2 {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}
.store-name {
  min-width: 0;
  overflow: hidden;
  color: var(--_fg-soft);
  font-size: 12px;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.about-head .close {
  margin-left: auto;
  width: 26px;
  height: 26px;
  padding: 0;
  font-size: 16px;
  line-height: 1;
}
.about-body {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 12px;
  align-items: start;
  padding: 14px 16px 16px;
  overflow: auto;
}
.card {
  min-width: 0;
  padding: 10px 12px 12px;
  border: 1px solid var(--_line);
  border-radius: 8px;
  background: var(--_bg-card);
}
.wide {
  grid-column: 1 / -1;
}
h3 {
  margin: 0 0 8px;
  color: var(--_fg-soft);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.facts {
  display: grid;
  grid-template-columns: max-content minmax(0, 1fr);
  gap: 3px 14px;
  margin: 0;
}
.facts dt {
  color: var(--_fg-soft);
}
.facts dd {
  min-width: 0;
  margin: 0;
  overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums;
}
.facts + .grid-table,
.phases + .grid-table,
.grid-table + .facts,
.facts + .command {
  margin-top: 10px;
}
.grid-table {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
.grid-table th,
.grid-table td {
  padding: 3px 10px 3px 0;
  text-align: left;
  vertical-align: baseline;
  white-space: nowrap;
}
.grid-table th:last-child,
.grid-table td:last-child {
  padding-right: 0;
}
.grid-table thead th {
  color: var(--_fg-soft);
  font-size: 11px;
  font-weight: 600;
  border-bottom: 1px solid var(--_line);
}
.grid-table tbody th {
  font-weight: 500;
}
.grid-table tbody tr + tr > * {
  border-top: 1px solid color-mix(in srgb, var(--_line) 60%, transparent);
}
.num {
  text-align: right !important;
}
.file {
  white-space: normal !important;
  overflow-wrap: anywhere;
}
.hash {
  color: var(--_fg-soft);
  font-family: var(--_font-mono);
  font-size: 11px;
}
.action {
  text-align: right !important;
}
.soft {
  color: var(--_fg-soft);
}
p.soft {
  margin: 0 0 8px;
}
a {
  color: var(--_accent);
  text-decoration: none;
}
a:hover {
  text-decoration: underline;
}
a:focus-visible,
summary:focus-visible,
pre:focus-visible {
  border-radius: 3px;
  outline: 2px solid var(--_accent);
  outline-offset: 1px;
}
.phases {
  width: 100%;
  border-collapse: collapse;
}
.phases th {
  padding: 1px 10px 1px 0;
  font-weight: 400;
  text-align: left;
  white-space: nowrap;
}
.phases .bar {
  width: 100%;
  padding: 0;
}
.bar span {
  display: block;
  min-width: 1px;
  height: 6px;
  border-radius: 3px;
  background: var(--_accent);
}
.phases .num {
  padding: 1px 0 1px 10px;
  white-space: nowrap;
}
.command {
  margin: 10px 0 0;
  padding: 6px 8px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--_fg) 5%, transparent);
  font-family: var(--_font-mono);
  font-size: 11px;
  line-height: 1.5;
}
/* the command breaks between its arguments, never inside one (`--threads`) */
.arg {
  white-space: nowrap;
}
.json summary {
  cursor: pointer;
  color: var(--_fg-soft);
}
.json pre {
  max-height: 320px;
  margin: 6px 0 0;
  padding: 6px 8px;
  overflow: auto;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: color-mix(in srgb, var(--_fg) 5%, transparent);
  font-family: var(--_font-mono);
  font-size: 11px;
  line-height: 1.35;
}
.not-recorded {
  grid-column: 1 / -1;
  margin: 0;
  color: var(--_fg-soft);
}
.failure {
  grid-column: 1 / -1;
  margin: 0;
  color: var(--_error);
}
.visually-hidden {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
</style>
