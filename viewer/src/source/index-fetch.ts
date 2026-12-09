// The fetch of the stores' readers (zarrita's FetchStore asks a shard's index by a suffix range,
// `bytes=-n`): a suffix range is not one of the CORS-safelisted ranges, so a browser asks a host
// of another origin first (a preflight) and many hosts refuse it; and a HEAD's length, which
// would let the range be explicit, is the gzipped length on a host that gzips (GitHub Pages
// answers a HEAD so). This fetch asks the HEAD first and turns the suffix into the explicit range
// at its end, which needs no preflight, unless the HEAD shows an encoding (Pages, whose site is of
// the page's own origin, where a suffix needs no preflight either) or no length; then it asks the
// suffix as is.

/** A fetch as zarrita's FetchStore calls it. */
export type RequestFetch = (request: Request) => Promise<Response>

export function indexFetch(given?: RequestFetch | typeof fetch): RequestFetch {
  const inner: RequestFetch = given ? (request) => given(request) : (request) => fetch(request)
  return async (request) => {
    const suffix = /^bytes=-(\d+)$/.exec(request.headers.get('range') ?? '')
    if (!suffix) return inner(request)
    const head = await inner(new Request(request.url, { method: 'HEAD', signal: request.signal }))
    const lengthHeader = head.headers.get('content-length')
    const length = Number(lengthHeader)
    const encoded = (head.headers.get('content-encoding') ?? 'identity') !== 'identity'
    if (!head.ok || encoded || lengthHeader === null || !Number.isInteger(length) || length <= 0) {
      return inner(request)
    }
    const start = Math.max(0, length - Number(suffix[1]))
    const headers = new Headers(request.headers)
    headers.set('range', `bytes=${String(start)}-${String(length - 1)}`)
    return inner(new Request(request, { headers }))
  }
}
