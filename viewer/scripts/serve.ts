// A static HTTP server of a directory with CORS, for a look at a local store or slide in the
// viewer (docs/viewer.md): `node scripts/serve.ts <directory> <port>`. The server of the tests
// (test/http.ts), on 127.0.0.1 only; it serves until stopped (Ctrl-C).
import { resolve } from 'node:path'
import { serve } from '../test/http.ts'

const [dir, port] = process.argv.slice(2)
if (!dir || !port || !/^\d+$/.test(port)) {
  console.error('usage: node scripts/serve.ts <directory> <port>')
  process.exit(2)
}
const served = await serve(resolve(dir), { port: Number(port) })
console.log(`serving ${resolve(dir)} at ${served.url}`)
