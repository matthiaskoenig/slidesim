// A worker of the decode pool: opens the viewer's stores itself (their metadata once per worker),
// reads the bricks it is asked for (the chunk's bytes, zstd, float32) and hands each back without a
// copy, so the main thread never decodes.
import { imageOf } from '../store/meta'
import { openVoxelStore, type VoxelStore } from '../store/open'

export type WorkerRequest =
  | { type: 'open'; store: number; source: string | FileSystemDirectoryHandle }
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

export type WorkerReply =
  | { id: number; data: Float32Array }
  | { id: number; absent: true }
  | { id: number; error: string; aborted?: boolean }

const stores = new Map<number, Promise<VoxelStore>>()
const loads = new Map<number, AbortController>()

const post = (reply: WorkerReply, transfer: Transferable[] = []): void => {
  ;(self as unknown as Worker).postMessage(reply, transfer)
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const request = event.data
  if (request.type === 'open') {
    stores.set(request.store, openVoxelStore(request.source))
    return
  }
  if (request.type === 'abort') {
    loads.get(request.id)?.abort()
    return
  }
  const controller = new AbortController()
  loads.set(request.id, controller)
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
    )
    if (data === 'absent') post({ id: request.id, absent: true })
    else post({ id: request.id, data }, [data.buffer])
  } catch (error) {
    post({ id: request.id, error: String(error), aborted: controller.signal.aborted })
  } finally {
    loads.delete(request.id)
  }
}
