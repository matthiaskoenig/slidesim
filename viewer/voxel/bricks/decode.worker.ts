// A worker of the decode pool: opens the viewer's stores itself with the metadata the page read
// (none read again: only the metadata of an array it reads a chunk of), reads the bricks it is
// asked for (the chunk's bytes, zstd, float32) and hands each back without a copy, so the main
// thread never decodes. The page gives the bricks' buffers back once it has uploaded them
// (`recycle`), and the worker reads the next bricks into them: the page makes no garbage of 1 MiB
// a brick, which made its collector run every few frames while playing.
import { imageOf, type VoxelMeta } from '../store/meta'
import { openVoxelStore, type VoxelStore } from '../store/open'

export type WorkerRequest =
  | { type: 'open'; store: number; source: string | FileSystemDirectoryHandle; meta: VoxelMeta }
  | {
      type: 'load'
      id: number
      store: number
      image: string
      level: number
      time: number
      brick: [number, number, number]
    }
  | { type: 'abort'; id: number }
  | { type: 'recycle'; brick: Float32Array }

export type WorkerReply =
  | { id: number; data: Float32Array }
  | { id: number; absent: true }
  | { id: number; error: string; aborted?: boolean }

/** The buffers given back a worker keeps: the bricks it has in flight at most, and a few more. */
export const RECYCLED_KEPT = 8

const stores = new Map<number, Promise<VoxelStore>>()
const loads = new Map<number, AbortController>()
const free: Float32Array[] = []

const post = (reply: WorkerReply, transfer: Transferable[] = []): void => {
  ;(self as unknown as Worker).postMessage(reply, transfer)
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const request = event.data
  if (request.type === 'open') {
    stores.set(request.store, openVoxelStore(request.source, { meta: request.meta }))
    return
  }
  if (request.type === 'abort') {
    loads.get(request.id)?.abort()
    return
  }
  if (request.type === 'recycle') {
    if (free.length < RECYCLED_KEPT) free.push(request.brick)
    return
  }
  const controller = new AbortController()
  loads.set(request.id, controller)
  const into = free.pop()
  let handed = false
  try {
    const opening = stores.get(request.store)
    if (!opening) throw new Error(`no store ${String(request.store)} in the worker`)
    const store = await opening
    const image = imageOf(store.meta, request.image)
    const time = image?.kind === 'property' ? null : request.time
    const data = await store.chunk(
      request.image,
      request.level,
      time,
      request.brick,
      controller.signal,
      into,
    )
    if (data === 'absent') post({ id: request.id, absent: true })
    else {
      post({ id: request.id, data }, [data.buffer])
      handed = data === into
    }
  } catch (error) {
    post({ id: request.id, error: String(error), aborted: controller.signal.aborted })
  } finally {
    loads.delete(request.id)
    // a buffer not handed on (an absent chunk, a failure) is used again
    if (into && !handed && free.length < RECYCLED_KEPT) free.push(into)
  }
}
