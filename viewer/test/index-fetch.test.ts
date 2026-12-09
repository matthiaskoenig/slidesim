// The stores' fetch (src/source/index-fetch.ts): a shard's index asked by a suffix range becomes
// the explicit range at the file's end (no CORS preflight on a host of another origin), unless the
// HEAD shows an encoding (GitHub Pages: its length is the gzipped one) or no length.
import { describe, expect, test } from 'vitest'
import { indexFetch } from '../src/source/index-fetch'

/** A host whose HEAD answers `headers` (or throws); it records the requests it gets. */
function host(
  headers: Record<string, string>,
  status = 200,
  options: { throws?: boolean; total?: number } = {},
) {
  const asked: { method: string; range: string | null; auth: string | null }[] = []
  const fetch = (request: Request): Promise<Response> => {
    asked.push({
      method: request.method,
      range: request.headers.get('range'),
      auth: request.headers.get('authorization'),
    })
    if (request.method === 'HEAD') {
      if (options.throws) return Promise.reject(new TypeError('Failed to fetch'))
      return Promise.resolve(new Response(null, { status, headers }))
    }
    const range = request.headers.get('range') ?? ''
    const total = options.total
    const shown: Record<string, string> =
      total !== undefined && !range.startsWith('bytes=-')
        ? { 'content-range': `${range.replace('=', ' ')}/${String(total)}` }
        : {}
    return Promise.resolve(new Response('x', { status: 206, headers: shown }))
  }
  return { asked, fetch }
}

describe('index fetch', () => {
  test('a_suffix_becomes_the_explicit_range_at_the_end_of_the_file', async () => {
    const h = host({ 'content-length': '10163' })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
    expect(h.asked).toEqual([
      { method: 'HEAD', range: null, auth: null },
      { method: 'GET', range: 'bytes=10095-10162', auth: null },
    ])
  })

  test('a_host_that_gzips_keeps_the_suffix', async () => {
    const h = host({ 'content-length': '9188', 'content-encoding': 'gzip' })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
    expect(h.asked.at(-1)).toEqual({ method: 'GET', range: 'bytes=-68', auth: null })
  })

  test('a_head_without_a_length_or_refused_keeps_the_suffix', async () => {
    for (const h of [
      host({}),
      host({ 'content-length': '10' }, 404),
      host({ 'content-length': '10' }, 405),
      host({ 'content-length': '10' }, 200, { throws: true }),
    ]) {
      await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
      expect(h.asked.at(-1)).toEqual({ method: 'GET', range: 'bytes=-68', auth: null })
    }
  })

  test('other_requests_pass_as_they_are', async () => {
    const h = host({ 'content-length': '10' })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=0-9' } }))
    await indexFetch(h.fetch)(new Request('http://x/z'))
    expect(h.asked).toEqual([
      { method: 'GET', range: 'bytes=0-9', auth: null },
      { method: 'GET', range: null, auth: null },
    ])
  })

  test('a_file_shorter_than_the_suffix_is_read_from_its_start', async () => {
    const h = host({ 'content-length': '40' })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
    expect(h.asked.at(-1)).toEqual({ method: 'GET', range: 'bytes=0-39', auth: null })
  })

  test('the_head_is_asked_as_the_get_is_and_once_per_file', async () => {
    const h = host({ 'content-length': '1000' })
    const f = indexFetch(h.fetch)
    const init = { headers: { Range: 'bytes=-10', Authorization: 'Bearer t' } }
    await f(new Request('http://x/s', init))
    await f(new Request('http://x/s', init))
    expect(h.asked.map((a) => [a.method, a.auth])).toEqual([
      ['HEAD', 'Bearer t'],
      ['GET', 'Bearer t'],
      ['GET', 'Bearer t'],
    ])
  })

  test('a_shown_total_unlike_the_head_s_length_asks_the_suffix_after_all', async () => {
    // a host that gzips without showing it: the HEAD's length is the gzipped one, the range's
    // total the file's
    const h = host({ 'content-length': '9188' }, 200, { total: 10163 })
    await indexFetch(h.fetch)(new Request('http://x/s', { headers: { Range: 'bytes=-68' } }))
    expect(h.asked.map((a) => a.range)).toEqual([null, 'bytes=9120-9187', 'bytes=-68'])
  })
})
