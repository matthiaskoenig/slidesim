// How a panel of the voxel viewer goes through a frame (engine.ts `frame`): drawn, held, or left.

/**
 * A volume at rest that shows bricks of its view draws again for what arrived (more bricks, its
 * tubes) at most this often while bricks still arrive, and at once when the last has: its ray
 * march is the frame's costliest part, and a ray through a fine grid as transparent as a coarse
 * one (`defaultExtinction`) takes all its samples. Drawn every frame, it held the uploads and the
 * decoding back (a new time's every brick at 100 um about 0.3 s later).
 */
export const REFINE_MS = 100

/** What of a panel `planPanel` reads and keeps: when it drew, whether bricks, a refinement held. */
export interface PanelPlan {
  drawnAt: number
  drewBricks: boolean
  refine: boolean
}

/**
 * What panel `p` does in a frame: draws, holds a refinement (`REFINE_MS`), or nothing. It draws
 * where its view changed (not `unchanged`), where the frame is dirty (something it shows arrived)
 * or a refinement of its own is held; a volume that shows bricks holds what arrives for it while
 * more arrive (`arriving`) until `REFINE_MS` after it drew, and while the GPU has not done the
 * frames before (`busy`): a refinement queued behind a costly one (four volumes at rest at 100 um
 * take 30 to 50 ms) holds back the frames of a view that starts to move. A held refinement is the
 * panel's own (`p.refine`): the frame stays clean for the others. Keeps `p` (`drawnAt`, `refine`).
 */
export function planPanel(
  p: PanelPlan,
  frame: {
    unchanged: boolean
    volume: boolean
    dirty: boolean
    arriving: boolean
    now: number
    /**
     * The GPU has not done the frames before (the engine's frames in flight, counted down as
     * each frame's `onSubmittedWorkDone` settles: a refinement waits on those promises).
     */
    busy?: boolean
  },
): 'draw' | 'hold' | 'skip' {
  const { unchanged, volume, dirty, arriving, now, busy = false } = frame
  if (unchanged && !dirty && !p.refine) return 'skip'
  // a refinement only: the first bricks of a view are drawn at once
  const refinement = unchanged && volume && p.drewBricks
  if (refinement && (busy || (arriving && now - p.drawnAt < REFINE_MS))) {
    p.refine = true
    return 'hold'
  }
  p.refine = false
  p.drawnAt = now
  return 'draw'
}
