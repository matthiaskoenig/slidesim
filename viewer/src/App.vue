<!--
  The viewer: `<slidesim-viewer result="<url>" slide="<url>">` (element.ts), and the app's page
  (main.ts, with `?result=` and `?slide=`). It opens the result/1 store at `result` and shows it;
  without one, or when it cannot be opened, it asks for a store's URL.
-->
<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import type { ResultSource } from './source/types'
import { openZarrResult } from './source/zarr'
import ResultViewer from './ui/ResultViewer.vue'
import type { ViewerStatus } from './ui/types'

const props = defineProps<{
  /** The URL of a result/1 store (`result.zarr`), relative to the page. */
  result?: string
  /** The URL of the slide pyramid (OME-Zarr) under a result of a slide scene. */
  slide?: string
  /** `light` or `dark`: the scheme by name; otherwise the page's. */
  theme?: string
}>()

const emit = defineEmits<{
  /** A store was opened from the viewer's own form: its URL. */
  open: [url: string]
}>()

const url = ref(props.result ?? '')
watch(
  () => props.result,
  (next) => (url.value = next ?? ''),
)

type Phase = 'empty' | 'opening' | 'ready' | 'error'
const phase = ref<Phase>('empty')
const source = shallowRef<ResultSource>()
const error = ref('')
const status = ref<ViewerStatus>({ drawn: '', drawnRange: '', busy: false })
let opening = 0

watch(
  url,
  async (next) => {
    const mine = ++opening
    source.value = undefined
    error.value = ''
    status.value = { drawn: '', drawnRange: '', busy: false }
    if (!next) {
      phase.value = 'empty'
      return
    }
    phase.value = 'opening'
    try {
      const opened = await openZarrResult(next)
      if (mine !== opening) return
      source.value = opened
      phase.value = 'ready'
    } catch (e) {
      if (mine !== opening) return
      fail(e instanceof Error ? e.message : String(e))
    }
  },
  { immediate: true },
)

function fail(message: string): void {
  error.value = message
  phase.value = 'error'
  source.value = undefined
}

const typed = ref(props.result ?? '')
function submit(): void {
  const next = typed.value.trim()
  if (!next) return
  url.value = next
  emit('open', next)
}

const busy = computed(() => (status.value.busy || phase.value === 'opening' ? 'true' : 'false'))
</script>

<template>
  <div
    class="viewer"
    :data-state="phase"
    :data-drawn="status.drawn"
    :data-drawn-range="status.drawnRange"
    :data-busy="busy"
  >
    <ResultViewer
      v-if="source"
      :key="url"
      :source="source"
      @status="(s) => (status = s)"
      @error="fail"
    />
    <div v-else class="empty">
      <h1>slidesim viewer</h1>
      <p v-if="phase === 'opening'" class="soft">Opening {{ url }}…</p>
      <p v-else-if="phase === 'error'" class="message" role="alert">{{ error }}</p>
      <p v-else class="soft">Open a result of slidesim run: the URL of its result.zarr.</p>
      <form v-if="phase !== 'opening'" class="open" @submit.prevent="submit">
        <input
          v-model="typed"
          class="input"
          type="url"
          placeholder="https://…/result.zarr"
          aria-label="Result URL"
        />
        <button type="submit" class="button">Open</button>
      </form>
    </div>
  </div>
</template>

<style src="./theme.css"></style>
<style src="./ui/controls.css"></style>

<style scoped>
.viewer {
  box-sizing: border-box;
  height: 100%;
  min-height: 520px;
  background: var(--_bg);
  color: var(--_fg);
  font-family: var(--_font);
  font-size: var(--_font-size);
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}

.empty {
  display: flex;
  flex-direction: column;
  gap: 10px;
  box-sizing: border-box;
  max-width: 560px;
  margin: 0 auto;
  padding: 48px 16px;
}

.empty h1 {
  margin: 0;
  font-size: 18px;
  font-weight: 600;
}

.empty p {
  margin: 0;
  overflow-wrap: anywhere;
}

.soft {
  color: var(--_fg-soft);
}

.message {
  color: var(--_error);
}

.open {
  display: flex;
  gap: 8px;
}

.open .input {
  flex: 1 1 auto;
  min-width: 0;
}

@container (max-width: 719px) {
  .viewer {
    height: auto;
    min-height: 0;
  }
}
</style>
