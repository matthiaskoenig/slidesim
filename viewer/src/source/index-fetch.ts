// The fetch of the stores' readers (zarrita's FetchStore asks a shard's index by a suffix range,
// `bytes=-n`): a suffix range is not one of the CORS-safelisted ranges, so a browser asks a host
// of another origin first (a preflight) and many hosts refuse it; and a HEAD's length, which
// would let the range be explicit, is the gzipped length on a host that gzips (GitHub Pages
// answers a HEAD so). This fetch asks the HEAD first (once per file: the length is kept) and turns
// the suffix into the explicit range at its end, which needs no preflight, unless the HEAD shows
// an encoding (Pages, whose site is of the page's own origin, where a suffix needs no preflight
// either), no length, or fails; then it asks the suffix as is. Where the answer's Content-Range
// can be read and names another length than the HEAD's (a host that gzips without showing it),
// the suffix is asked after all.

/** A fetch as zarrita's FetchStore calls it. */
export type RequestFetch = (request: Request) => Promise<Response>

export function indexFetch(given?: RequestFetch | typeof fetch): RequestFetch {
  const inner: RequestFetch = given ? (request) => given(request) : (request) => fetch(request)
  /** Each file's length by its HEAD, or none where the HEAD gave none to use. */
  const lengths = new Map<string, number | undefined>()
  const lengthOf = async (request: Request): Promise<number | undefined> => {
    if (lengths.has(request.url)) return lengths.get(request.url)
    // the HEAD as the GET is asked (its credentials, mode, headers), without the range
    const headers = new Headers(request.headers)
    headers.delete('range')
    let length: number | undefined
    try {
      const head = await inner(new Request(request, { method: 'HEAD', headers }))
      const given = head.headers.get('content-length')
      const n = Number(given)
      const encoded = (head.headers.get('content-encoding') ?? 'identity') !== 'identity'
      length = head.ok && !encoded && given !== null && Number.isInteger(n) && n > 0 ? n : undefined
    } catch {
      length = undefined
    }
    lengths.set(request.url, length)
    return length
  }
  return async (request) => {
    const suffix = /^bytes=-(\d+)$/.exec(request.headers.get('range') ?? '')
    if (!suffix) return inner(request)
    const length = await lengthOf(request)
    if (length === undefined) return inner(request)
    const start = Math.max(0, length - Number(suffix[1]))
    const headers = new Headers(request.headers)
    headers.set('range', `bytes=${String(start)}-${String(length - 1)}`)
    const response = await inner(new Request(request, { headers }))
    // a total the host shows that is not the HEAD's: its length was not the file's
    const total = /\/(\d+)$/.exec(response.headers.get('content-range') ?? '')
    if (total && Number(total[1]) !== length) {
      void response.body?.cancel()
      lengths.set(request.url, undefined)
      return inner(request)
    }
    return response
  }
}
