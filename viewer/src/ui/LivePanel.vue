<!--
  The live panel: the parameters of the lobule, its mesh and the simulation (its duration and
  cores), Run and Stop, the progress, the mode of the run (its cores, or why it has one), its wall
  time in the cells, in the transport and in all, where it is, and its totals. Everything which
  changes while the frames come in keeps its place: nothing follows a changing number on its line
  (the units are in the labels), the lines keep their height, and the totals' terms are there
  before the first frame brings their values.
-->
<script setup lang="ts">
import { computed, reactive, ref, useTemplateRef, watch } from 'vue'
import { modeText, PENDING_TOTALS, RUNNING, type LiveState, type RunRequest } from '../live/run'
import { MINUTES, PARAM_GROUPS, type LobuleParams, type ParamSpec } from '../live/study'
import { formatNumber } from './format'

const props = defineProps<{ state: LiveState }>()
const emit = defineEmits<{ run: [request: RunRequest]; stop: []; plan: [cores: number] }>()

const specs: ParamSpec[] = [...PARAM_GROUPS.flatMap((g) => g.params), MINUTES]
/** The text of each input, as typed. */
const values = reactive<Record<string, string>>(
  Object.fromEntries(specs.map((p) => [p.id, String(p.value)])),
)
const cores = ref(String(props.state.cores))
// the cores of the control once the isolation settled (one without it)
watch(
  () => props.state.cores,
  (n) => {
    cores.value = String(n)
  },
)

const settled = computed(() => props.state.phase !== 'settling')
const running = computed(() => RUNNING.includes(props.state.phase))
const form = useTemplateRef<HTMLFormElement>('form')

function submit(): void {
  if (!settled.value || running.value || !form.value) return
  for (const input of form.value.querySelectorAll('input')) {
    if (!input.checkValidity() || input.value === '') {
      input.reportValidity()
      input.focus()
      return
    }
  }
  const number = (id: string) => Number(values[id])
  const lobule = Object.fromEntries(
    PARAM_GROUPS.flatMap((g) => g.params).map((p) => [p.id, number(p.id)]),
  ) as unknown as LobuleParams
  emit('run', { lobule, minutes: number(MINUTES.id), cores: Number(cores.value) })
}

/** While a count is typed, the mode stays that of the last valid one. */
function onCores(event: Event): void {
  const input = event.target as HTMLInputElement
  if (input.value !== '' && input.checkValidity()) emit('plan', Number(input.value))
}

const progress = computed(() => props.state.progress)
const fraction = computed(() =>
  progress.value && progress.value.total > 0 ? progress.value.done / progress.value.total : 0,
)
/** Loading and meshing: how long is not known. */
const indeterminate = computed(
  () => props.state.phase === 'loading' || props.state.phase === 'meshing',
)
/** A failed run's status keeps no second line: its message follows. */
const statusClass = computed(() => ['run-status', { failed: props.state.error !== '' }])
const seconds = (v: number | undefined) => (v === undefined ? '-' : formatNumber(v))
</script>

<template>
  <form ref="form" class="live-panel" novalidate aria-label="Live run" @submit.prevent="submit">
    <div class="groups">
      <fieldset v-for="group in PARAM_GROUPS" :key="group.legend" class="group">
        <legend class="heading">{{ group.legend }}</legend>
        <div class="fields">
          <label v-for="p in group.params" :key="p.id" class="field">
            <span class="label">{{ p.label }}</span>
            <input
              :id="p.id"
              v-model="values[p.id]"
              class="input"
              type="number"
              :min="p.min"
              :max="p.max"
              :step="p.step"
              required
              :disabled="running"
            />
          </label>
        </div>
      </fieldset>
      <fieldset class="group">
        <legend class="heading">Simulation</legend>
        <div class="fields">
          <label class="field">
            <span class="label">{{ MINUTES.label }}</span>
            <input
              :id="MINUTES.id"
              v-model="values[MINUTES.id]"
              class="input"
              type="number"
              :min="MINUTES.min"
              :max="MINUTES.max"
              :step="MINUTES.step"
              required
              :disabled="running"
            />
          </label>
          <label class="field">
            <span class="label">Cores</span>
            <input
              id="cores"
              v-model="cores"
              class="input"
              type="number"
              min="1"
              :max="state.maxCores"
              step="1"
              required
              :disabled="running || !settled || !state.isolated"
              @input="onCores"
            />
          </label>
        </div>
        <p class="hint">
          Perfusion, transport of S and P and the SPT cell model in every element. Each ring of
          neighbouring lobules multiplies the mesh about seven times. The cell models run on the
          cores chosen, the transport on one.
        </p>
      </fieldset>
    </div>
    <div class="run">
      <div class="actions">
        <button id="run" type="submit" class="button primary" :disabled="!settled || running">
          Run
        </button>
        <button id="stop" type="button" class="button" :disabled="!running" @click="emit('stop')">
          Stop
        </button>
      </div>
      <div
        class="progress"
        :class="{ indeterminate }"
        role="progressbar"
        aria-label="Progress of the run"
        aria-valuemin="0"
        :aria-valuemax="progress?.total ?? 0"
        :aria-valuenow="indeterminate ? undefined : (progress?.done ?? 0)"
      >
        <span class="bar" :style="{ width: indeterminate ? '' : `${String(fraction * 100)}%` }" />
      </div>
      <dl class="fact fact-mode">
        <dt class="label">Mode</dt>
        <dd id="mode" :class="{ pending: !settled }">{{ modeText(state.mode) }}</dd>
      </dl>
      <dl id="phases" class="timing" :class="{ pending: !state.timing }">
        <div class="fact">
          <dt class="label">Cells (s)</dt>
          <dd id="time-cells">{{ seconds(state.timing?.cells) }}</dd>
        </div>
        <div class="fact">
          <dt class="label">Transport (s)</dt>
          <dd id="time-transport">{{ seconds(state.timing?.transport) }}</dd>
        </div>
        <div class="fact">
          <dt class="label">Total (s)</dt>
          <dd id="time-total">{{ seconds(state.timing?.total) }}</dd>
        </div>
      </dl>
      <p id="status" :class="statusClass" role="status">{{ state.status }}</p>
      <section class="totals" :class="{ pending: !state.totals }" aria-labelledby="totals-heading">
        <h2 id="totals-heading" class="heading">Totals</h2>
        <dl id="totals" class="totals-list">
          <div v-for="total in state.totals ?? PENDING_TOTALS" :key="total.term" class="fact">
            <dt class="label">{{ total.term }}</dt>
            <dd :title="total.value">{{ total.value }}</dd>
          </div>
        </dl>
      </section>
      <p v-if="state.error" id="error" class="run-error" role="alert">{{ state.error }}</p>
    </div>
  </form>
</template>

<style scoped>
.live-panel {
  display: flex;
  flex-direction: column;
  gap: 18px;
  box-sizing: border-box;
  min-width: 0;
  padding: 14px 16px 18px;
}

/* the groups side by side where there is room (the panel above the viewer), else stacked */
.groups {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(232px, 1fr));
  gap: 16px 24px;
}

.group {
  min-width: 0;
  margin: 0;
  padding: 0;
  border: 0;
}

.group legend {
  margin-bottom: 8px;
  padding: 0;
}

.fields {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px 10px;
}

.field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.field .input {
  width: 100%;
  font-variant-numeric: tabular-nums;
}

/* as a disabled button: the surfaces of the dark scheme do not tell a disabled field apart */
.input:disabled {
  opacity: 0.55;
}

.input:user-invalid {
  border-color: var(--_error);
}

.hint {
  margin: 8px 0 0;
  color: var(--_fg-soft);
  font-size: var(--_font-size-small);
  line-height: 1.4;
}

.run {
  display: flex;
  flex-direction: column;
  gap: 12px;
  max-width: 520px;
}

.actions {
  display: flex;
  gap: 8px;
}

.actions .button {
  flex: 1 1 0;
  font-weight: 600;
}

.button.primary {
  border-color: var(--_accent);
  background: var(--_accent);
  color: var(--_bg);
}

.button.primary:hover:not(:disabled) {
  border-color: var(--_accent);
  background: color-mix(in srgb, var(--_accent) 86%, var(--_fg));
}

.progress {
  position: relative;
  height: 4px;
  overflow: hidden;
  border-radius: 2px;
  background: var(--_line);
}

.bar {
  position: absolute;
  inset: 0 auto 0 0;
  border-radius: 2px;
  background: var(--_accent);
  transition: width 0.2s ease-out;
}

.indeterminate .bar {
  width: 30%;
  animation: sweep 1.2s ease-in-out infinite;
}

@keyframes sweep {
  from {
    left: -30%;
  }

  to {
    left: 100%;
  }
}

@media (prefers-reduced-motion: reduce) {
  .bar {
    transition: none;
  }

  .indeterminate .bar {
    width: 100%;
    animation: none;
    opacity: 0.4;
  }
}

dl {
  margin: 0;
}

.fact {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.fact dd {
  margin: 0;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

/* a mode with its reason may take a second line ("1 core: the kernel workers did not start"); it
   changes when a run starts, never while its frames come in */
.fact-mode dd {
  white-space: normal;
}

.timing {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
}

.pending dd {
  color: var(--_fg-soft);
}

dd.pending {
  visibility: hidden;
}

/* where the run is: two lines kept, so that a longer sentence moves nothing; a failed run says
   no more, its message follows */
.run-status {
  min-height: calc(2 * 1.45em);
  margin: 0;
  color: var(--_fg-soft);
}

.run-status.failed {
  min-height: 0;
}

.totals {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.totals-list {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.totals-list dd {
  overflow: hidden;
  text-overflow: ellipsis;
}

.run-error {
  margin: 0;
  padding: 8px 10px;
  border: 1px solid color-mix(in srgb, var(--_error) 40%, var(--_line));
  border-radius: 6px;
  background: color-mix(in srgb, var(--_error) 8%, var(--_bg-card));
  color: var(--_error);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
</style>
