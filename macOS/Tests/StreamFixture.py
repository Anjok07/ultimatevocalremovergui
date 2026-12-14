"""Feed a 128 kbps MP3 to StreamSmoke at listening speed, without a Content-Length."""
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Radio(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "audio/mpeg")
        self.end_headers()
        start = time.monotonic()
        with open(sys.argv[3], "rb") as source:
            while block := source.read(1600):
                self.wfile.write(block)
                time.sleep(max(0, start + source.tell() / 16000 - time.monotonic()))


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Radio) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/radio"
        sys.exit(subprocess.call([sys.argv[1], sys.argv[2], url]))
