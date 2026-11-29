// A static HTTP server of a directory for the tests, on a free port of 127.0.0.1: the source
// reads the stores over HTTP, as the viewer does. GET and HEAD, 404 for what is not a file. Every
// response allows any origin (CORS), as the viewer's pages read the stores from another one, and
// closes its connection: a kept-alive connection which the server times out while the client
// reuses it fails the client's next request (ECONNRESET), which a loaded machine makes likely.
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import { readFile, stat } from 'node:fs/promises'
import { resolve, sep } from 'node:path'

export interface Served {
  /** The URL of the directory, with a trailing slash. */
  url: string
  close(): Promise<void>
}

export interface ServeOptions {
  /**
   * Awaited before each response, with the path asked for, after the file is read: to hold a
   * request in flight with the file as it was when it arrived.
   */
  before?: (path: string) => Promise<void>
  /** The port (default: a free one). */
  port?: number
}

export async function serve(root: string, options: ServeOptions = {}): Promise<Served> {
  const base = resolve(root)
  const server = createServer((request, response) => {
    response.setHeader('Access-Control-Allow-Origin', '*')
    response.setHeader('Connection', 'close')
    void (async () => {
      const path = decodeURIComponent(new URL(request.url ?? '/', 'http://x').pathname)
      const file = resolve(base, `.${path}`)
      const inside = file === base || file.startsWith(base + sep)
      const isFile = inside && (await stat(file).catch(() => null))?.isFile() === true
      if (!isFile || (request.method !== 'GET' && request.method !== 'HEAD')) {
        response.writeHead(isFile ? 405 : 404).end()
        return
      }
      const body = await readFile(file)
      await options.before?.(path)
      response.writeHead(200, {
        'Content-Length': body.length,
        'Content-Type': path.endsWith('.json') ? 'application/json' : 'application/octet-stream',
      })
      response.end(request.method === 'HEAD' ? undefined : body)
    })().catch((error: unknown) => {
      response.writeHead(500).end(String(error))
    })
  })
  await new Promise<void>((done, fail) => {
    server.once('error', fail)
    server.listen(options.port ?? 0, '127.0.0.1', done)
  })
  const { port } = server.address() as AddressInfo
  return {
    url: `http://127.0.0.1:${String(port)}/`,
    close: () =>
      new Promise<void>((done, fail) => {
        server.closeAllConnections()
        server.close((error) => {
          if (error) fail(error)
          else done()
        })
      }),
  }
}
