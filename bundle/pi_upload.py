#!/usr/bin/env python3
"""[RP5] Receive a photo from a phone over Wi-Fi. Python standard library only.

    python bundle/pi_upload.py            # then open the printed address in the phone's browser
    python bundle/pi_upload.py --port 8000 --dir photos

The phone and the Pi must be on the same Wi-Fi. The page shrinks the photo to a JPEG (longest side 1280 px)
in the browser before sending it, so HEIC photos from an iPhone also arrive as JPEG.
Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BYTES = 20 * 1024 * 1024

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Send a photo to the Pi</title>
<style>
body { font-family: sans-serif; margin: 0; padding: 20px; background: #f4f6f9; color: #111; }
h1 { font-size: 22px; }
label.pick { display: block; padding: 18px; margin: 16px 0; background: #1F497D; color: #fff; text-align: center;
  border-radius: 8px; font-size: 18px; }
input[type=file] { display: none; }
img { max-width: 100%; border-radius: 8px; }
#msg { margin: 14px 0; font-size: 16px; white-space: pre-wrap; word-break: break-all; }
.ok { color: #0a6b2d; } .err { color: #c00000; }
</style></head><body>
<h1>Send a photo to the Raspberry Pi</h1>
<label class="pick">Choose or take a photo<input id="f" type="file" accept="image/*"></label>
<div id="msg">No photo sent yet.</div>
<img id="prev" alt="">
<script>
const msg = document.getElementById('msg'), prev = document.getElementById('prev');
document.getElementById('f').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  msg.className = ''; msg.textContent = 'Preparing...';
  try {
    const url = URL.createObjectURL(file);
    const im = new Image();
    await new Promise((res, rej) => { im.onload = res; im.onerror = () => rej(new Error('cannot read this image')); im.src = url; });
    const k = Math.min(1, 1280 / Math.max(im.naturalWidth, im.naturalHeight));
    const c = document.createElement('canvas');
    c.width = Math.round(im.naturalWidth * k); c.height = Math.round(im.naturalHeight * k);
    c.getContext('2d').drawImage(im, 0, 0, c.width, c.height);
    URL.revokeObjectURL(url);
    const blob = await new Promise((res) => c.toBlob(res, 'image/jpeg', 0.92));
    msg.textContent = 'Sending ' + Math.round(blob.size / 1024) + ' KB...';
    const r = await fetch('upload', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob });
    const text = await r.text();
    if (!r.ok) throw new Error(text);
    prev.src = URL.createObjectURL(blob);
    msg.className = 'ok';
    msg.textContent = 'Sent. Saved on the Pi as:\\n' + text + '\\n\\nOn the Pi, run:\\nbash bundle/pi_photo.sh ' + text + ' "what is in the photo"';
  } catch (err) {
    msg.className = 'err'; msg.textContent = 'Failed: ' + err.message;
  }
  e.target.value = '';
});
</script></body></html>
"""


def local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; this only picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def make_handler(out_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "text/plain; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?")[0] in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found")

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?")[0] != "/upload":
                self._send(404, b"not found")
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BYTES:
                self._send(413, b"photo is empty or larger than 20 MB")
                return
            data = self.rfile.read(n)
            if not data.startswith(b"\xff\xd8"):
                self._send(400, b"not a JPEG image")
                return
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"phone_{time.strftime('%m%d_%H%M%S')}.jpg"
            path.write_bytes(data)
            print(f"received {len(data) / 1024:.0f} KB -> {path}", flush=True)
            self._send(200, str(path).encode("utf-8"))

        def log_message(self, fmt, *args) -> None:  # keep the console quiet
            pass

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--dir", default="photos", help="folder for received photos")
    args = p.parse_args()
    out_dir = Path(args.dir)
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(out_dir))
    except OSError as e:
        raise SystemExit(f"cannot use port {args.port} ({e.strerror}). Try: python bundle/pi_upload.py --port {args.port + 1}")
    print(f"Open this address in the phone's browser (same Wi-Fi as the Pi):  http://{local_ip()}:{args.port}")
    print(f"Photos are saved in: {out_dir}/   Stop with Ctrl+C.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
