// What a viewer keeps for its session, while one store after another opens or one live run
// after another starts: looping, the edges, and the colormap and range mode of each variable. The
// element's root provides it (App.vue); a viewer without one keeps its own.
import { inject, reactive, type InjectionKey } from 'vue'
import type { ColormapName } from '../gpu/colormap'
import type { RangeMode } from './range'

/**
 * The colormap and range mode of a variable. Not the values of a fixed range: they are those of
 * one store; a variable fixed in one starts fixed in the next at the range of its first frame.
 */
export interface Scale {
  colormap: ColormapName
  rangeMode: RangeMode
}

export interface Session {
  loop: boolean
  edges: boolean
  /** By variable key (`field:S`). */
  scales: Record<string, Scale>
}

export const SESSION: InjectionKey<Session> = Symbol('slidesim viewer session')

/** A session as it starts: looping, edges on, no variable's scale chosen yet. */
export function createSession(): Session {
  return reactive({ loop: true, edges: true, scales: {} })
}

/** The session provided above, else a new one. */
export function useSession(): Session {
  return inject(SESSION, createSession, true)
}
