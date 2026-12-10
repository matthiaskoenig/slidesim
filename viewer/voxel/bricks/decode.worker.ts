// A worker of the decode pool: the decoder of decoder.ts on the worker's messages.
import { decoder, type WorkerReply } from './decoder'

const { handle } = decoder((reply: WorkerReply, transfer: Transferable[] = []) => {
  ;(self as unknown as Worker).postMessage(reply, transfer)
})

self.onmessage = (event: MessageEvent<Parameters<typeof handle>[0]>) => {
  void handle(event.data)
}
