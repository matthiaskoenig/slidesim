// A static HTTP server of a directory on 127.0.0.1 (byte ranges too, as a sharded store is read):
// the tests read their stores and slides over HTTP with it, as the viewer does, and serve the live
// page's bundle with it as GitHub Pages would (without the headers of cross-origin isolation);
// `node scripts/serve.ts <directory> <port>` serves a local store or slide to the viewer
// (docs/viewer.md) until stopped. GET and HEAD, a directory as its index.html, 404 for what is not
// a file, the content type by the extension. Every response allows any origin (CORS), as the
// viewer's pages read the stores from another one, and a preflight (OPTIONS) allows the headers it
// asks for: a suffix range (`bytes=-n`), as the voxel viewer reads a shard's index, is no simple
// header, so a browser asks before it sends one. Each response closes its connection: a
// kept-alive connection which the server times out while the client reuses it fails the client's
// next request (ECONNRESET), which a loaded machine makes likely.
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import { open, readFile, stat } from 'node:fs/promises'
import { extname, join, resolve, sep } from 'node:path'
import { pathToFileURL } from 'node:url'
import { promisify } from 'node:util'
import { gzip as gzipCallback } from 'node:zlib'

/** gzip off the event loop: a synchronous one held every connection waiting while it ran. */
const gzip = promisify(gzipCallback)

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
  /** A status to answer with instead of the file (an empty body), by the path; else the file. */
  status?: (path: string) => number | undefined
  /** The port (default: a free one). */
  port?: number
  /**
   * Answer as GitHub Pages answers a browser: a whole file (and a HEAD) gzipped where the request
   * accepts gzip (`Content-Encoding: gzip`, the gzipped length), a range of the file's own bytes
   * (a browser asks a range with `Accept-Encoding: identity`). It answers before `before` and
   * `status`, which it ignores.
   */
  gzip?: boolean
}

/** The content types by extension; anything else is `application/octet-stream`. */
const TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.map': 'application/json',
  '.wasm': 'application/wasm',
  '.xml': 'application/xml',
  '.svg': 'image/svg+xml',
}

/** The file of `path` below `base` (a directory's index.html), `undefined` for none. */
async function fileOf(base: string, path: string): Promise<string | undefined> {
  const file = resolve(base, `.${path}`)
  if (file !== base && !file.startsWith(base + sep)) return undefined
  const found = await stat(file).catch(() => null)
  if (found?.isFile()) return file
  if (!found?.isDirectory()) return undefined
  const index = join(file, 'index.html')
  return (await stat(index).catch(() => null))?.isFile() ? index : undefined
}

export async function serve(root: string, options: ServeOptions = {}): Promise<Served> {
  const base = resolve(root)
  const server = createServer((request, response) => {
    response.setHeader('Access-Control-Allow-Origin', '*')
    response.setHeader('Connection', 'close')
    if (request.method === 'OPTIONS') {
      response
        .writeHead(204, {
          'Access-Control-Allow-Methods': 'GET, HEAD',
          'Access-Control-Allow-Headers': request.headers['access-control-request-headers'] ?? '',
          'Access-Control-Max-Age': '600',
        })
        .end()
      return
    }
    void (async () => {
      const path = decodeURIComponent(new URL(request.url ?? '/', 'http://x').pathname)
      const file = await fileOf(base, path)
      if (!file || (request.method !== 'GET' && request.method !== 'HEAD')) {
        response.writeHead(file ? 405 : 404).end()
        return
      }
      const accepts = /\bgzip\b/.test(request.headers['accept-encoding'] ?? '')
      if (options.gzip && accepts && !request.headers.range) {
        const zipped = await gzip(await readFile(file))
        const type = TYPES[extname(file)] ?? 'application/octet-stream'
        response.writeHead(200, {
          'Content-Length': zipped.length,
          'Content-Type': type,
          'Content-Encoding': 'gzip',
          'Access-Control-Expose-Headers': 'Content-Encoding',
        })
        response.end(request.method === 'HEAD' ? undefined : zipped)
        return
      }
      // a range reads its bytes alone: a shard of a store is many megabytes, a chunk a few
      const range = /^bytes=(\d*)-(\d*)$/.exec(request.headers.range ?? '')
      if (range && (range[1] !== '' || range[2] !== '') && !options.before && !options.status) {
        const n = (await stat(file)).size
        const start = range[1] === '' ? Math.max(0, n - Number(range[2])) : Number(range[1])
        const end = range[1] === '' || range[2] === '' ? n - 1 : Math.min(n - 1, Number(range[2]))
        if (start > end || start >= n) {
          response.writeHead(416, { 'Content-Range': `bytes */${String(n)}` }).end()
          return
        }
        const handle = await open(file, 'r')
        const part = Buffer.alloc(end - start + 1)
        try {
          await handle.read(part, 0, part.length, start)
        } finally {
          await handle.close()
        }
        response.writeHead(206, {
          'Content-Length': part.length,
          'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream',
          'Content-Range': `bytes ${String(start)}-${String(end)}/${String(n)}`,
          'Access-Control-Expose-Headers': 'Content-Range',
        })
        response.end(request.method === 'HEAD' ? undefined : part)
        return
      }
      const body = await readFile(file)
      await options.before?.(path)
      const status = options.status?.(path)
      if (status !== undefined) {
        response.writeHead(status).end()
        return
      }
      const type = TYPES[extname(file)] ?? 'application/octet-stream'
      // a range (`bytes=a-b` or `bytes=-n`), as a sharded store's chunks are read
      const asked = /^bytes=(\d*)-(\d*)$/.exec(request.headers.range ?? '')
      if (asked && (asked[1] !== '' || asked[2] !== '')) {
        const n = body.length
        const start = asked[1] === '' ? Math.max(0, n - Number(asked[2])) : Number(asked[1])
        const end = asked[1] === '' || asked[2] === '' ? n - 1 : Math.min(n - 1, Number(asked[2]))
        if (start > end || start >= n) {
          response.writeHead(416, { 'Content-Range': `bytes */${String(n)}` }).end()
          return
        }
        const part = body.subarray(start, end + 1)
        response.writeHead(206, {
          'Content-Length': part.length,
          'Content-Type': type,
          'Content-Range': `bytes ${String(start)}-${String(end)}/${String(n)}`,
          'Access-Control-Expose-Headers': 'Content-Range',
        })
        response.end(request.method === 'HEAD' ? undefined : part)
        return
      }
      response.writeHead(200, { 'Content-Length': body.length, 'Content-Type': type })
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

// run as a script: serve a directory until stopped
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [dir, port] = process.argv.slice(2)
  if (!dir || !port || !/^\d+$/.test(port)) {
    console.error('usage: node scripts/serve.ts <directory> <port>')
    process.exit(2)
  }
  const served = await serve(resolve(dir), { port: Number(port) })
  console.log(`serving ${resolve(dir)} at ${served.url} (Ctrl-C stops it)`)
}
