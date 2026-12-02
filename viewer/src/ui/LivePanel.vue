<!--
  The live panel: the scene (the 2D lobule or a 3D slab), the parameters of the lobule, its mesh
  and the simulation (its duration and cores), Run and Stop, the progress, the mode of the run (its
  cores, or why it has one), its wall time in the cells, in the transport and in all, where it is,
  and its totals. Everything which changes while the frames come in keeps its place: nothing
  follows a changing number on its line (the units are in the labels), the lines keep their
  height, and the totals' terms are there before the first frame brings their values. The slab's
  parameters are fixed: its inputs show them, disabled, and the 2D lobule's come back as they
  were typed.
-->
<script setup lang="ts">
import { computed, reactive, ref, useTemplateRef, watch } from 'vue'
import { modeText, PENDING_TOTALS, RUNNING, type LiveState, type RunRequest } from '../live/run'
import {
  isSlab,
  MINUTES,
  PARAM_GROUPS,
  SCENES,
  SLAB_PARAMS,
  SLABS,
  SMALL_MEMORY_GIB,
  type LobuleParams,
  type ParamSpec,
  type SceneId,
} from '../live/study'
import { formatNumber, grouped } from './format'

const props = defineProps<{ state: LiveState; scene: SceneId }>()
const emit = defineEmits<{
  run: [request: RunRequest]
  stop: []
  plan: [cores: number]
  scene: [scene: SceneId]
}>()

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

const slab = computed(() => isSlab(props.scene))
/** What an input of the lobule shows: the slab's fixed value, else the text typed. */
function shown(id: keyof LobuleParams): string {
  return slab.value ? String(SLAB_PARAMS[id]) : (values[id] ?? '')
}
/** The slab's part of the hint: its height, its mesh and the memory its run takes. */
function slabHint(scene: SceneId): string {
  if (!isSlab(scene))
    return '. Each ring of neighbouring lobules multiplies the mesh about seven times.'
  const { scene: s, tetrahedra, memoryGiB } = SLABS[scene]
  return (
    ` of one lobule ${String(s.mesh.axial.height_um)} µm high: ${grouped(tetrahedra)} ` +
    `tetrahedra, about ${String(memoryGiB)} GiB of memory` +
    (memoryGiB > SMALL_MEMORY_GIB ? ', more than some browsers give a page.' : '.')
  )
}
/** What the run computes, on the scene chosen, and on which cores. */
const studyHint = computed(
  () =>
    'Perfusion, transport of S and P and the SPT cell model in every element' +
    slabHint(props.scene) +
    ' The cell models run on the cores chosen, the transport on one.',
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
  const request = { lobule, minutes: number(MINUTES.id), cores: Number(cores.value) }
  emit('run', { scene: props.scene, ...request })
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
      <fieldset v-for="(group, k) in PARAM_GROUPS" :key="group.legend" class="group">
        <legend v-if="k > 0" class="heading">{{ group.legend }}</legend>
        <!-- the lobule's group: its legend with the scene, the 2D lobule or the 3D slab -->
        <legend v-else class="heading legend-scene">
          {{ group.legend }}
          <span class="scenes" role="radiogroup" aria-label="Scene">
            <label
              v-for="s in SCENES"
              :key="s.id"
              class="button small scene"
              :class="{ checked: s.id === scene, disabled: running }"
            >
              <input
                :id="`scene-${s.id}`"
                class="scene-input"
                type="radio"
                name="scene"
                :value="s.id"
                :checked="s.id === scene"
                :disabled="running"
                @change="emit('scene', s.id)"
              />
              {{ s.label }}
            </label>
          </span>
        </legend>
        <div class="fields">
          <label v-for="p in group.params" :key="p.id" class="field">
            <span class="label">{{ p.label }}</span>
            <input
              :id="p.id"
              :value="shown(p.id as keyof LobuleParams)"
              class="input"
              type="number"
              :min="p.min"
              :max="p.max"
              :step="p.step"
              required
              :disabled="running || slab"
              @input="values[p.id] = ($event.target as HTMLInputElement).value"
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
        <p id="study-hint" class="hint">{{ studyHint }}</p>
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

/* the lobule's legend: its name, and the scene on the right */
.legend-scene {
  display: flex;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
  width: 100%;
}

/* the scenes as one segmented control of radio buttons: the chosen one in the accent, as the
   axes of the slice bar */
.scenes {
  display: flex;
  flex: none;
}

.scene {
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-weight: 400;
  white-space: nowrap;
}

.scene + .scene {
  margin-left: -1px;
}

.scene:first-child {
  border-top-right-radius: 0;
  border-bottom-right-radius: 0;
}

.scene:last-child {
  border-top-left-radius: 0;
  border-bottom-left-radius: 0;
}

.scene.checked {
  z-index: 1;
  border-color: var(--_accent);
  background: color-mix(in srgb, var(--_accent) 12%, var(--_bg-card));
  color: var(--_accent);
  font-weight: 600;
}

.scene:has(.scene-input:focus-visible) {
  z-index: 2;
  outline: 2px solid var(--_accent);
  outline-offset: 1px;
}

.scene.disabled {
  cursor: default;
  opacity: 0.5;
}

/* the radio itself is the label's: hidden, still focusable and announced */
.scene-input {
  position: absolute;
  width: 1px;
  height: 1px;
  margin: 0;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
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
