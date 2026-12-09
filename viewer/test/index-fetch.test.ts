// The stores' fetch (src/source/index-fetch.ts): a shard's index asked by a suffix range becomes
// the explicit range at the file's end (no CORS preflight on a host of another origin), unless the
// HEAD shows an encoding (GitHub Pages: its length is the gzipped one) or no length.
import { describe, expect, test } from 'vitest'
import { indexFetch } from '../src/source/index-fetch'

/** A host whose HEAD answers `headers`; it records the requests it gets. */
function host(headers: Record<string, string>, ok = true) {
  const asked: { method: string; range: string | null }[] = []
  const fetch = (request: Request): Promise<Response> => {
    asked.push({ method: request.method, range: request.headers.get('range') })
    if (request.method === 'HEAD')
      return Promise.resolve(new Response(null, { status: ok ? 200 : 404, headers }))
    return Promise.resolve(new Response('x', { status: 206 }))
  }
  return { asked, fetch }
}

describe('index fetch', () => {
  test('a_suffix_becomes_the_explicit_range_at_the_end_of_the_file', async () => {
    const h = host({ 'content-length': '10163' })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
    expect(h.asked).toEqual([
      { method: 'HEAD', range: null },
      { method: 'GET', range: 'bytes=10095-10162' },
    ])
  })

  test('a_host_that_gzips_keeps_the_suffix', async () => {
    const h = host({ 'content-length': '9188', 'content-encoding': 'gzip' })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
    expect(h.asked.at(-1)).toEqual({ method: 'GET', range: 'bytes=-68' })
  })

  test('a_head_without_a_length_or_refused_keeps_the_suffix', async () => {
    for (const h of [host({}), host({ 'content-length': '10' }, false)]) {
      await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
      expect(h.asked.at(-1)).toEqual({ method: 'GET', range: 'bytes=-68' })
    }
  })

  test('other_requests_pass_as_they_are', async () => {
    const h = host({ 'content-length': '10' })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=0-9' } }))
    await indexFetch(h.fetch)(new Request('http://x/z'))
    expect(h.asked).toEqual([
      { method: 'GET', range: 'bytes=0-9' },
      { method: 'GET', range: null },
    ])
  })

  test('a_file_shorter_than_the_suffix_is_read_from_its_start', async () => {
    const h = host({ 'content-length': '40' })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
    expect(h.asked.at(-1)).toEqual({ method: 'GET', range: 'bytes=0-39' })
  })
})
