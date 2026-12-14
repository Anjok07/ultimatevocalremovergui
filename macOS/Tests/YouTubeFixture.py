"""Use real yt-dlp and FFmpeg with local audio in place of a YouTube network request."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading


if __name__ == "__main__":
    downloader = shutil.which("yt-dlp")
    if not downloader:
        raise SystemExit("Install yt-dlp or put it on PATH")
    with tempfile.TemporaryDirectory() as folder:
        media = Path(folder) / "media"
        media.mkdir()
        hls = "--hls" in sys.argv[4:]
        song = "song.m3u8" if hls else "song.webm"
        codec = ["-c:a", "aac", "-f", "hls", "-hls_list_size", "0"] if hls else ["-c:a", "libopus"]
        subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[3], "-vn", *codec, media / song], check=True)
        handler = partial(SimpleHTTPRequestHandler, directory=media)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            wrapper = Path(folder) / "yt-dlp"
            wrapper.write_text(f"""#!{sys.executable}
import os, sys
assert sys.argv[-1] == "https://www.youtube.com/watch?v=abc_123-XyZ"
os.chdir("/")  # A Finder launch must work without a writable current directory.
os.execv(os.environ["REAL_DOWNLOADER"], ["yt-dlp", *sys.argv[1:-1], "http://127.0.0.1:{server.server_port}/{song}"])
""")
            wrapper.chmod(0o700)
            sys.exit(subprocess.call([sys.argv[1], sys.argv[2], "https://music.youtube.com/watch?v=abc_123-XyZ&list=ignored", folder],
                                     env=dict(os.environ, REAL_DOWNLOADER=downloader)))
