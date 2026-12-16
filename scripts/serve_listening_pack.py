"""Serve a listening pack over HTTP, including single byte-range requests."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
import os
from pathlib import Path
import re
import stat
from urllib.parse import unquote


REPORTS = Path(__file__).resolve().parents[1] / "outputs" / "reports"
MEDIA_TYPES = {".flac": "audio/flac", ".mp4": "video/mp4"}


def byte_range(header, size):
    """Return inclusive bounds for a single closed, open-ended, or suffix range."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip(), re.ASCII | re.IGNORECASE)
    if not match or not size:
        raise ValueError("Invalid range")
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), size - 1) if last else size - 1
    elif last:
        start, end = max(0, size - int(last)), size - 1
    else:
        raise ValueError("Empty range")
    if start > end:
        raise ValueError("Unsatisfiable range")
    return start, end


class PackHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, directory, **kwargs):
        self.directory = directory
        super().__init__(*args, **kwargs)

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # Browsers cancel in-flight media requests when seeking.

    def do_HEAD(self):
        self.serve_file(send_body=False)

    def do_GET(self):
        self.serve_file(send_body=True)

    def serve_file(self, send_body):
        path = unquote(self.path.partition("?")[0])
        if not path.startswith("/") or ".." in path.split("/") or "\\" in path or "\x00" in path:
            self.send_error(403)
            return
        try:
            file = (self.directory / path.lstrip("/")).resolve()
            if file.is_dir():
                file = (file / "index.html").resolve()
            if not file.is_relative_to(self.directory):
                self.send_error(403)
                return
            if not file.is_file():
                self.send_error(404)
                return
            stream = file.open("rb")
        except PermissionError:
            self.send_error(403)
            return
        except (OSError, RuntimeError):
            self.send_error(404)
            return

        with stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                self.send_error(404)
                return
            size = info.st_size
            start, end = 0, size - 1
            requested = self.headers.get("Range")
            if requested is not None:
                try:
                    start, end = byte_range(requested, size)
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            length = end - start + 1
            self.send_response(206 if requested is not None else 200)
            mime = MEDIA_TYPES.get(file.suffix.lower()) or mimetypes.guess_type(file)[0]
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if requested is not None:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if send_body:
                stream.seek(start)
                remaining = length
                while remaining:
                    chunk = stream.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)


def create_server(directory, host="0.0.0.0", port=8765):
    root = Path(directory).resolve()
    if not root.is_dir():
        raise ValueError(f"Missing listening pack: {root}")
    return ThreadingHTTPServer((host, port), partial(PackHandler, directory=root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-id", default="live")
    parser.add_argument("--dir", type=Path, help="Serve this directory instead of the audio ID's pack")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    directory = args.dir or REPORTS / args.audio_id / "listening_pack"
    with create_server(directory, args.host, args.port) as server:
        host, port = server.server_address
        print(f"Serving {directory.resolve()} at http://{host}:{port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
