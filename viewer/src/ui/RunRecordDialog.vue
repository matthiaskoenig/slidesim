<!--
  The record of a voxel store's run (`voxstrata.provenance`, run-record.ts) in a dialog, which
  RunAbout.vue opens: in sections, the inputs (each stored one downloadable), the grid and what it
  is made of, the run and its runtimes, the engine and the machine, and the study as the run loaded
  it. A store written before the engine recorded its runs says so. With several stores, a menu
  picks the store.
-->
<script setup lang="ts">
import { computed, ref, useId, watch } from 'vue'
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
} from '../../voxel/ui/run-record'
import type { RunRecord } from '../source/types'
import { formatDuration } from './run-info'

/** The record of a voxel store's run. */
export type VoxelRecord = Extract<RunRecord, { kind: 'voxel' }>

const props = defineProps<{
  open: boolean
  /**
   * The records of the stores, each with the store's name and URL (its tooltip); `null` where a
   * store has none, or where it could not be read (`error`, the sentence which says why).
   */
  records: { record: VoxelRecord | null; error?: string | undefined; name: string; href: string }[]
}>()

const emit = defineEmits<{ close: [] }>()

const titleId = useId()
const dialog = ref<HTMLDialogElement>()
const chosen = ref(0)
/** Why the download of an input failed, by its path: shown beside its link. */
const failures = ref<Record<string, string>>({})

watch(
  () => props.open,
  (open) => {
    const d = dialog.value
    if (!d) return
    if (open && !d.open) {
      failures.value = {}
      d.showModal()
    } else if (!open && d.open) {
      d.close()
    }
  },
  { flush: 'post' },
)

// the stores changed (one opened): the first one's record, as when the dialog first opens
watch(
  () => props.records.length,
  () => {
    chosen.value = 0
    failures.value = {}
  },
)

/** The record chosen, of the store whose name the head shows. */
const chosenRecord = computed(() => props.records[chosen.value]?.record ?? undefined)
/** Why the chosen store's record could not be read; '' where it was. */
const chosenError = computed(() => props.records[chosen.value]?.error ?? '')
const record = computed(() => chosenRecord.value?.provenance)

const settings = computed(() => JSON.stringify(record.value?.settings ?? {}, null, 2))

/** The stored copy of the study as the run loaded it. */
const RESOLVED = 'inputs/study.resolved.json'

/** The file name of the stored copy at `path`. */
function fileOf(path: string): string {
  return path.split('/').pop() ?? path
}

/** Saves the stored input at `path` as its file, from the store's bytes (any origin, a folder). */
async function download(path: string): Promise<void> {
  const s = chosenRecord.value
  if (!s) return
  failures.value = { ...failures.value, [path]: '' }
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
    // the dialog names the store: its URL is left out of the reason
    const why = String(err instanceof Error ? err.message : err).replace(/^the store at \S+: /, '')
    failures.value = { ...failures.value, [path]: why }
  }
}

function onChoose(event: Event): void {
  chosen.value = Number((event.target as HTMLSelectElement).value)
  failures.value = {}
}

/** Closes on a click on the backdrop, outside the dialog's box. */
function onClick(event: MouseEvent): void {
  if (event.target === dialog.value) emit('close')
}
</script>

<template>
  <dialog
    ref="dialog"
    class="record-dialog"
    :aria-labelledby="titleId"
    @close="emit('close')"
    @click="onClick"
  >
    <header class="about-head">
      <h2 :id="titleId">About this run</h2>
      <select
        v-if="records.length > 1"
        :value="chosen"
        aria-label="store of the record"
        @change="onChoose"
      >
        <option v-for="(s, i) in records" :key="i" :value="i">{{ s.name }}</option>
      </select>
      <span v-else class="store-name" :title="records[0]?.href">{{ records[0]?.name }}</span>
      <button type="button" class="close" aria-label="close" @click="emit('close')">×</button>
    </header>
    <!-- the sections exist only while the dialog is open: nothing is computed behind it -->
    <template v-if="open">
      <div v-if="!record && chosenError" class="about-body" tabindex="0">
        <p class="not-recorded" role="alert">{{ chosenError }}</p>
      </div>
      <div v-else-if="!record" class="about-body" tabindex="0">
        <p class="not-recorded" role="note">
          Not recorded: this store was written before the engine recorded its runs, so it holds
          neither the record of its run nor the descriptions of its images.
        </p>
      </div>
      <div v-else class="about-body" tabindex="0" aria-label="the record of the run">
        <section class="card wide" data-section="Simulation">
          <h3>Simulation</h3>
          <table v-if="record.simulation" class="grid-table inputs">
            <thead>
              <tr>
                <th scope="col">Input</th>
                <th scope="col">File</th>
                <th scope="col" class="num">Size</th>
                <th scope="col" class="hash">SHA-256</th>
                <th scope="col"><span class="visually-hidden">Copy</span></th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="row in inputRows(record.simulation)"
                :key="row.role"
                :data-input="row.role"
              >
                <th scope="row">{{ row.role }}</th>
                <td class="file">{{ row.file.name }}</td>
                <td class="num">{{ row.size }}</td>
                <td class="hash" :title="row.file.sha256">{{ row.file.sha256.slice(0, 16) }}</td>
                <td class="action">
                  <template v-if="row.file.stored">
                    <a
                      :href="chosenRecord?.inputUrl(row.file.stored) ?? '#'"
                      :download="fileOf(row.file.stored)"
                      @click.prevent="download(row.file.stored)"
                      >Download</a
                    >
                    <span v-if="failures[row.file.stored]" class="failure" role="alert">{{
                      failures[row.file.stored]
                    }}</span>
                  </template>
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
          <p v-else class="soft section-missing">Not recorded.</p>
        </section>

        <section class="card" data-section="Voxels">
          <h3>Voxels</h3>
          <dl v-if="record.voxels" class="facts">
            <template v-for="f in voxelFacts(record.voxels)" :key="f.label">
              <dt>{{ f.label }}</dt>
              <dd :title="f.title">{{ f.value }}</dd>
            </template>
          </dl>
          <p v-else class="soft section-missing">Not recorded.</p>
        </section>

        <section class="card" data-section="Composition">
          <h3>Composition</h3>
          <template v-if="record.composition">
            <dl class="facts">
              <template
                v-for="f in compositionFacts(record.composition, record.voxels)"
                :key="f.label"
              >
                <dt>{{ f.label }}</dt>
                <dd>{{ f.value }}</dd>
              </template>
            </dl>
            <table v-if="treeRows(record.composition).length" class="grid-table trees">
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
                <tr v-for="t in treeRows(record.composition)" :key="t.tree" :data-tree="t.tree">
                  <th scope="row">{{ t.tree }}</th>
                  <td class="num">{{ t.pieces }}</td>
                  <td class="num">{{ t.terminals }}</td>
                  <td class="num">{{ t.roots }}</td>
                  <td class="num">{{ t.lumen }}</td>
                </tr>
              </tbody>
            </table>
          </template>
          <p v-else class="soft section-missing">Not recorded.</p>
        </section>

        <section class="card" data-section="Run">
          <h3>Run</h3>
          <template v-if="record.run">
            <dl class="facts">
              <template v-for="f in runFacts(record.run, record.runtimes)" :key="f.label">
                <dt>{{ f.label }}</dt>
                <dd>{{ f.value }}</dd>
              </template>
            </dl>
            <p class="command" aria-label="command line">
              <template v-for="(arg, k) in commandArgs(record.run)" :key="k"
                ><span class="arg">{{ arg }}</span
                >{{ ' ' }}</template
              >
            </p>
          </template>
          <p v-else class="soft section-missing">Not recorded.</p>
        </section>

        <section class="card" data-section="Runtimes">
          <h3>Runtimes</h3>
          <p v-if="record.runtimes === null" class="soft section-missing">
            Not recorded: the run has not ended.
          </p>
          <p v-else-if="!record.runtimes" class="soft section-missing">Not recorded.</p>
          <template v-else>
            <table class="phases">
              <tbody>
                <tr v-for="p in phaseRows(record.runtimes)" :key="p.name" :data-phase="p.name">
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
              <template v-for="f in memoryFacts(record.runtimes)" :key="f.label">
                <dt>{{ f.label }}</dt>
                <dd>{{ f.value }}</dd>
              </template>
            </dl>
          </template>
        </section>

        <section class="card" data-section="Engine">
          <h3>Engine</h3>
          <dl v-if="record.engine" class="facts">
            <template v-for="f in engineFacts(record.engine)" :key="f.label">
              <dt>{{ f.label }}</dt>
              <dd :title="f.title">{{ f.value }}</dd>
            </template>
          </dl>
          <p v-else class="soft section-missing">Not recorded.</p>
        </section>

        <section class="card" data-section="Infrastructure">
          <h3>Infrastructure</h3>
          <dl v-if="record.infrastructure" class="facts">
            <template v-for="(f, k) in infrastructureFacts(record.infrastructure)" :key="k">
              <dt>{{ f.label }}</dt>
              <dd>{{ f.value }}</dd>
            </template>
          </dl>
          <p v-else class="soft section-missing">Not recorded.</p>
        </section>

        <section class="card wide" data-section="Settings">
          <h3>Settings</h3>
          <p class="soft">
            The study as the run loaded it, its defaults filled in.
            <a
              :href="chosenRecord?.inputUrl(RESOLVED) ?? '#'"
              :download="fileOf(RESOLVED)"
              @click.prevent="download(RESOLVED)"
              >Download {{ fileOf(RESOLVED) }}</a
            >
            <span v-if="failures[RESOLVED]" class="failure" role="alert">{{
              failures[RESOLVED]
            }}</span>
          </p>
          <details v-if="record.settings" class="json">
            <summary>The settings (JSON)</summary>
            <pre tabindex="0" aria-label="the settings, JSON">{{ settings }}</pre>
          </details>
          <p v-else class="soft section-missing">Not recorded.</p>
        </section>
      </div>
    </template>
  </dialog>
</template>

<style scoped>
.record-dialog {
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
.record-dialog[open] {
  display: flex;
  flex-direction: column;
}
.record-dialog::backdrop {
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
  box-sizing: border-box;
  flex: none;
  margin-left: auto;
  width: 26px;
  height: 26px;
  padding: 0;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-card);
  color: var(--_fg);
  font-family: inherit;
  font-size: 16px;
  line-height: 1;
  cursor: pointer;
}
.about-head .close:hover {
  background: var(--_bg-soft);
}
.about-head .close:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: 1px;
}
.about-head select {
  height: 26px;
  border: 1px solid var(--_line);
  border-radius: 6px;
  background: var(--_bg-card);
  color: var(--_fg);
  font: inherit;
}
.about-body {
  display: grid;
  /* a card as wide as the dialog where it is narrower than one (a phone) */
  grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr));
  gap: 12px;
  align-items: start;
  padding: 14px 16px 16px;
  overflow: auto;
}
.card {
  container-type: inline-size;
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
.grid-table .num {
  text-align: right;
}
.grid-table .file {
  white-space: normal;
  overflow-wrap: anywhere;
}
.hash {
  color: var(--_fg-soft);
  font-family: var(--_font-mono);
  font-size: 11px;
}
/* a narrow card keeps the files' names readable: their hashes go (a wider one shows them) */
@container (max-width: 480px) {
  .inputs .hash {
    display: none;
  }
}
.grid-table .action {
  text-align: right;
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
/* why a download failed, beside its link */
.failure {
  display: block;
  max-width: 28em;
  margin-left: auto;
  color: var(--_error);
  font-size: 11px;
  white-space: normal;
}
p > .failure {
  margin: 4px 0 0;
}
.section-missing {
  margin: 0;
}
.about-body:focus-visible {
  outline: 2px solid var(--_accent);
  outline-offset: -2px;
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
