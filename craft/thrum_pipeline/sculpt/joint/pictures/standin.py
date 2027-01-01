"""A machine that is not there: answers like the picture program on a rented card, but draws nothing. A still is its first source, stretched to the size that was asked for, or plain skin colour
where there is none. A film is its first picture, standing still, with the sound track that was sent along. So everything around the drawing can be tried without a card: run.py --dry.
"""

from __future__ import annotations

import io
import json
import re
import subprocess as sp
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

SMALL = 256  # width of a film: it is only read by a face finder


class Answers(BaseHTTPRequestHandler):
    keep: Path
    done: dict[str, dict]
    number: Iterator[int]

    def log_message(self, *_) -> None:
        pass

    def say(self, what: dict | bytes) -> None:
        body = what if isinstance(what, bytes) else json.dumps(what).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        at = urlparse(self.path)
        if at.path == "/view":
            self.say((self.keep / Path(parse_qs(at.query)["filename"][0]).name).read_bytes())
        elif at.path.startswith("/history/"):
            name = at.path.rsplit("/", 1)[1]
            self.say({name: self.done[name]} if name in self.done else {})
        else:
            self.say({"queue_running": [], "queue_pending": []} if at.path == "/queue" else {})

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/upload/image":
            mark = b"--" + self.headers["Content-Type"].split("boundary=")[1].encode()
            part = next(p for p in body.split(mark) if b'name="image"' in p)
            head, _, data = part.partition(b"\r\n\r\n")
            name = Path(re.search(rb'filename="([^"]+)"', head)[1].decode()).name
            half = self.keep / f"half{next(self.number)}"  # four lanes may send the same picture at once
            half.write_bytes(data[:-2])
            half.replace(self.keep / name)
            return self.say({"name": name})
        g = json.loads(body)["prompt"]
        name = f"job{next(self.number):04d}"
        film = any(n["class_type"] == "SaveVideo" for n in g.values())
        file = self.film(g, name) if film else self.still(g, name)
        clock = lambda what, t: [what, {"timestamp": t}]
        self.done[name] = {"status": {"status_str": "success", "messages": [clock("execution_start", 0), clock("execution_success", 1000)]}, "outputs": {"30" if film else "27": {"images": [{"filename": file, "subfolder": "", "type": "output"}]}}, "prompt": [0, name, g]}
        self.say({"prompt_id": name})

    def first(self, g: dict) -> Image.Image:
        """The start picture, or plain skin colour."""
        w, h = g["20"]["inputs"]["width"], g["20"]["inputs"]["height"]
        im = Image.open(self.keep / g["10"]["inputs"]["image"]).convert("RGB") if "10" in g else Image.new("RGB", (64, 64), (214, 178, 160))
        return im.resize((w, h), Image.BICUBIC)

    def still(self, g: dict, name: str) -> str:
        b = io.BytesIO()
        self.first(g).save(b, format="PNG", compress_level=1)
        (self.keep / f"{name}.png").write_bytes(b.getvalue())
        return f"{name}.png"

    def film(self, g: dict, name: str) -> str:
        im = self.first(g)
        im.resize((SMALL, round(SMALL * im.height / im.width / 2) * 2)).save(self.keep / f"{name}_first.png")
        track = next((self.keep / n["inputs"]["audio"] for n in g.values() if n["class_type"] == "LoadAudio"), None)
        heard = ["-i", str(track)] if track else ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono"]
        n = g["20"]["inputs"]["length"]
        sp.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "24", "-i", str(self.keep / f"{name}_first.png"), *heard, "-frames:v", str(n), "-t", f"{n / 24:.3f}", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(self.keep / f"{name}.mp4")], check=True)
        return f"{name}.mp4"


@contextmanager
def machine():
    """Its address, as long as it stands."""
    with tempfile.TemporaryDirectory() as keep:
        at = ThreadingHTTPServer(("127.0.0.1", 0), type("Here", (Answers,), {"keep": Path(keep), "done": {}, "number": count()}))
        threading.Thread(target=at.serve_forever, args=(.02,), daemon=True).start()
        try:
            yield f"http://127.0.0.1:{at.server_port}"
        finally:
            at.shutdown()
            at.server_close()
