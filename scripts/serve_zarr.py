"""Serve a directory read-only on 127.0.0.1 for Neuroglancer, with CORS and HTTP range requests.

Neuroglancer reads the sharded Zarr v3 arrays of a store (result.zarr) with range requests: the
shard index at the end of each shard file (a suffix range, `bytes=-N`), then the chunks inside
it. Python's http.server answers no ranges, and common static servers refuse suffix ranges, so
this one answers them, and the CORS preflight the page sends for them. Nothing leaves the machine.

Usage: python3 scripts/serve_zarr.py DIR [PORT]   (PORT default 8765; Ctrl-C stops it)
"""

import os
import re
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class Handler(SimpleHTTPRequestHandler):
    """Static files with CORS, single byte ranges (suffix ones too) and no directory listing."""

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header(
            "Access-Control-Expose-Headers",
            "Content-Length, Content-Range, Accept-Ranges",
        )
        self.send_header("Accept-Ranges", "bytes")
        # A run written again into the same directory must not be read from the cache.
        self.send_header("Cache-Control", "no-store")
        # Chrome's preflight before a public page (Neuroglancer's) reads from 127.0.0.1.
        if self.headers.get("Access-Control-Request-Private-Network"):
            self.send_header("Access-Control-Allow-Private-Network", "true")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def log_message(self, format, *args):
        if os.environ.get("SERVE_LOG"):
            super().log_message(format, *args)

    def send_head(self):
        # The length of the range copyfile sends; None for a whole file.
        self._remaining = None
        path = self.translate_path(self.path)
        header = self.headers.get("Range")
        if header is None or not os.path.isfile(path):
            return super().send_head()
        m = RANGE.match(header.strip())
        first, last = m.groups() if m else ("", "")
        # A range this server cannot read, or an invalid one (`bytes=5-3`), is ignored: the
        # whole file, 200 (RFC 9110).
        if (first == "" and last == "") or (first and last and int(last) < int(first)):
            return super().send_head()
        size = os.path.getsize(path)
        if first == "":
            length = min(int(last), size)
            start, end = size - length, size - 1
        else:
            start = int(first)
            end = min(int(last), size - 1) if last else size - 1
        if start >= size or start > end:
            # Past the end, or an empty suffix (`bytes=-0`): not satisfiable.
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        # The handler closes the file once it has copied the range (copyfile).
        f = open(path, "rb")  # noqa: SIM115
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        while remaining > 0:
            buf = source.read(min(1 << 20, remaining))
            if not buf:
                break
            outputfile.write(buf)
            remaining -= len(buf)
        self._remaining = None


def main() -> int:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    root = os.path.abspath(sys.argv[1])
    port = int(sys.argv[2]) if len(sys.argv) == 3 else 8765
    try:
        server = ThreadingHTTPServer(
            ("127.0.0.1", port), partial(Handler, directory=root)
        )
    except OSError as e:
        sys.exit(f"cannot listen on 127.0.0.1:{port}: {e.strerror}; give another port")
    print(f"serving {root} at http://127.0.0.1:{port}/ (Ctrl-C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
