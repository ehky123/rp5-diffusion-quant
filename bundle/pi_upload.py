#!/usr/bin/env python3
"""[RP5] Receive photos and short videos from a phone over Wi-Fi, and show the results. Standard library only.

    python bundle/pi_upload.py            # then open the printed address in the phone's browser
    python bundle/pi_upload.py --port 8000 --dir photos

The phone and the Pi must be on the same Wi-Fi.
- Photo: the page shrinks it to a JPEG (longest side 1280 px) in the phone browser, so HEIC photos also arrive as JPEG.
  Saved as photos/phone_<time>.jpg
- Video: the phone browser takes frames from the first seconds of the clip (default 4 per second, 3 seconds) and
  sends them as JPEGs, so the Pi needs no video decoder. Saved as photos/video_<time>/frame_000.jpg ...
  If the phone browser cannot read the video, the page sends the video file itself (photos/video_<time>.<ext>);
  12_video_style.py then needs ffmpeg on the Pi (sudo apt install ffmpeg).
- Results: http://<pi>:<port>/results shows the newest pictures and animations in out/.
Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import re
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

MAX_IMAGE = 20 * 1024 * 1024
MAX_VIDEO = 300 * 1024 * 1024
VIDEO_EXT = {"mp4", "mov", "m4v", "webm", "3gp", "mkv"}
SHOW_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
CLIP_RE = re.compile(r"^\d{4}_\d{6}$")
REL_RE = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$")

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Send to the Pi</title>
<style>
body { font-family: sans-serif; margin: 0; padding: 20px; background: #f4f6f9; color: #111; }
h1 { font-size: 22px; }
label.pick { display: block; padding: 18px; margin: 14px 0; background: #1F497D; color: #fff; text-align: center;
  border-radius: 8px; font-size: 18px; }
label.pick.video { background: #2E6B4F; }
input[type=file] { display: none; }
a.res { display: block; padding: 14px; margin: 14px 0; border: 2px solid #1F497D; color: #1F497D; text-align: center;
  border-radius: 8px; font-size: 17px; text-decoration: none; }
img, video { max-width: 100%; border-radius: 8px; }
#msg { margin: 14px 0; font-size: 16px; white-space: pre-wrap; word-break: break-all; }
.ok { color: #0a6b2d; } .err { color: #c00000; }
.strip { display: flex; gap: 4px; overflow-x: auto; }
.strip img { width: 72px; height: 72px; object-fit: cover; border-radius: 4px; }
</style></head><body>
<h1>Send a photo or a video to the Raspberry Pi</h1>
<label class="pick">Choose or take a photo<input id="f" type="file" accept="image/*"></label>
<label class="pick video">Choose or record a short video<input id="v" type="file" accept="video/*"></label>
<a class="res" href="results">See results on the Pi</a>
<div id="msg">Nothing sent yet.</div>
<div id="strip" class="strip"></div>
<img id="prev" alt="">
<video id="vprev" muted playsinline loop controls hidden></video>
<script>
const FPS = 4, MAX_SEC = 3, MAX_SIDE = 640;
const msg = document.getElementById('msg'), prev = document.getElementById('prev'), strip = document.getElementById('strip');
const vprev = document.getElementById('vprev');
function showClip(file) {  // play the sent clip below the message, as the photo preview does
  try { vprev.src = URL.createObjectURL(file); vprev.hidden = false; const p = vprev.play(); if (p && p.catch) p.catch(() => {}); } catch (e) { /* preview only */ }
}
function say(text, cls) { msg.className = cls || ''; msg.textContent = text; }
function pad(n, k) { return String(n).padStart(k, '0'); }
function stamp() { const d = new Date(); return pad(d.getMonth() + 1, 2) + pad(d.getDate(), 2) + '_' + pad(d.getHours(), 2) + pad(d.getMinutes(), 2) + pad(d.getSeconds(), 2); }
async function post(url, body, type) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': type }, body });
  const text = await r.text();
  if (!r.ok) throw new Error(text);
  return text;
}

document.getElementById('f').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  strip.innerHTML = ''; vprev.hidden = true;
  say('Preparing...');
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
    say('Sending ' + Math.round(blob.size / 1024) + ' KB...');
    const path = await post('upload', blob, 'image/jpeg');
    prev.src = URL.createObjectURL(blob);
    say('Sent. Saved on the Pi as:\n' + path + '\n\nOn the Pi, run:\nbash bundle/pi_photo.sh ' + path + ' "what is in the photo"', 'ok');
  } catch (err) { say('Failed: ' + err.message, 'err'); }
  e.target.value = '';
});

function waitEvent(el, name, ms) {
  return new Promise((res, rej) => {
    const t = setTimeout(() => { el.removeEventListener(name, h); rej(new Error('timed out waiting for ' + name)); }, ms);
    const h = () => { clearTimeout(t); el.removeEventListener(name, h); res(); };
    el.addEventListener(name, h);
  });
}

async function extractFrames(file) {
  const url = URL.createObjectURL(file);
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.setAttribute('playsinline', ''); v.preload = 'auto'; v.src = url;
  try {
    await waitEvent(v, 'loadeddata', 15000);
    try { await v.play(); v.pause(); } catch (e) { /* some browsers refuse; seeking still works */ }
    const dur = Math.min(v.duration || 0, MAX_SEC);
    if (!isFinite(dur) || dur <= 0) throw new Error('the video has no length');
    const n = Math.max(1, Math.floor(dur * FPS));
    const k = Math.min(1, MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
    const c = document.createElement('canvas');
    c.width = Math.round(v.videoWidth * k); c.height = Math.round(v.videoHeight * k);
    const ctx = c.getContext('2d', { willReadFrequently: true });
    const blobs = []; let bright = 0;
    for (let i = 0; i < n; i++) {
      const t = Math.min(0.001 + i / FPS, Math.max(0, v.duration - 0.05));
      v.currentTime = t;
      await waitEvent(v, 'seeked', 5000);
      await new Promise((r) => setTimeout(r, 60));
      ctx.drawImage(v, 0, 0, c.width, c.height);
      const px = ctx.getImageData(0, 0, c.width, c.height).data;
      let s = 0; for (let j = 0; j < px.length; j += 400) s += px[j] + px[j + 1] + px[j + 2];
      if (s / (px.length / 400) > 15) bright++;
      blobs.push(await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.9)));
      say('Reading the video: frame ' + (i + 1) + ' / ' + n);
    }
    if (bright === 0) throw new Error('all frames came out black');
    return blobs;
  } finally { URL.revokeObjectURL(url); }
}

document.getElementById('v').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  strip.innerHTML = ''; prev.removeAttribute('src'); vprev.hidden = true;
  const clip = stamp();
  let blobs = null;
  try { blobs = await extractFrames(file); }
  catch (err) { say('The phone could not read frames (' + err.message + '). Sending the video file instead...'); }
  try {
    if (blobs) {
      for (let i = 0; i < blobs.length; i++) {
        say('Sending frame ' + (i + 1) + ' / ' + blobs.length + '...');
        await post('frame?clip=' + clip + '&i=' + i, blobs[i], 'image/jpeg');
        const im = document.createElement('img'); im.src = URL.createObjectURL(blobs[i]); strip.appendChild(im);
      }
      const dir = 'photos/video_' + clip;
      say('Sent ' + blobs.length + ' frames (' + FPS + ' per second). Saved on the Pi in:\n' + dir +
          '\n\nOn the Pi, run:\nbash bundle/pi_video.sh ' + dir + ' "what is in the video" anime', 'ok');
      showClip(file);
    } else {
      const ext = ((file.name.split('.').pop() || 'mp4').toLowerCase()).replace(/[^a-z0-9]/g, '');
      say('Sending the video file (' + Math.round(file.size / 1048576) + ' MB)...');
      const path = await post('video?clip=' + clip + '&ext=' + ext, file, 'application/octet-stream');
      say('Sent. Saved on the Pi as:\n' + path + '\n\nOn the Pi (needs ffmpeg), run:\nbash bundle/pi_video.sh ' + path + ' "what is in the video" anime', 'ok');
      showClip(file);
    }
  } catch (err) { say('Failed: ' + err.message, 'err'); }
  e.target.value = '';
});
</script></body></html>
"""

RESULTS_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Results on the Pi</title>
<style>
body { font-family: sans-serif; margin: 0; padding: 20px; background: #f4f6f9; color: #111; }
h1 { font-size: 22px; } a { color: #1F497D; }
figure { margin: 0 0 22px; } img { max-width: 100%; border-radius: 8px; }
figcaption { font-size: 14px; color: #555; margin-top: 4px; word-break: break-all; }
</style></head><body>
<h1>Results on the Pi</h1>
<p><a href="./">Back</a> &middot; <a href="results">Refresh</a></p>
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


def newest_results(out_dir: Path, limit: int = 24) -> list[Path]:
    if not out_dir.is_dir():
        return []
    files = [p for p in list(out_dir.glob("*")) + list(out_dir.glob("*/*"))
             if p.is_file() and p.suffix.lower() in SHOW_EXT and not p.name.startswith("frame_")
             and not p.name.endswith(".input.png")]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)[:limit]


def make_handler(photo_dir: Path, out_dir: Path):
    out_root = out_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "text/plain; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _length(self, limit: int) -> int | None:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > limit:
                self._send(413, f"empty or larger than {limit // (1024 * 1024)} MB".encode())
                return None
            return n

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/results":
                parts = [RESULTS_HEAD]
                files = newest_results(out_dir)
                if not files:
                    parts.append(f"<p>No results yet in {out_dir}/.</p>")
                for p in files:
                    rel = p.relative_to(out_dir).as_posix()
                    when = time.strftime("%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))
                    parts.append(f'<figure><img src="out/{quote(rel)}" alt="{rel}" loading="lazy">'
                                 f"<figcaption>{rel} &middot; {when}</figcaption></figure>")
                parts.append("</body></html>")
                self._send(200, "".join(parts).encode("utf-8"), "text/html; charset=utf-8")
            elif u.path.startswith("/out/"):
                rel = u.path[len("/out/"):]
                path = (out_dir / rel).resolve()
                if (not REL_RE.match(rel) or ".." in rel or not path.is_file() or path.suffix.lower() not in SHOW_EXT
                        or out_root not in path.parents):
                    self._send(404, b"not found")
                    return
                ctype = {".png": "image/png", ".gif": "image/gif", ".webp": "image/webp"}.get(path.suffix.lower(), "image/jpeg")
                self._send(200, path.read_bytes(), ctype)
            else:
                self._send(404, b"not found")

        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/upload":
                n = self._length(MAX_IMAGE)
                if n is None:
                    return
                data = self.rfile.read(n)
                if not data.startswith(b"\xff\xd8"):
                    self._send(400, b"not a JPEG image")
                    return
                photo_dir.mkdir(parents=True, exist_ok=True)
                path = photo_dir / f"phone_{time.strftime('%m%d_%H%M%S')}.jpg"
                path.write_bytes(data)
                print(f"photo received {len(data) / 1024:.0f} KB -> {path}", flush=True)
                self._send(200, str(path).encode("utf-8"))
            elif u.path == "/frame":
                clip, idx = q.get("clip", ""), q.get("i", "")
                if not CLIP_RE.match(clip) or not idx.isdigit() or int(idx) >= 1000:
                    self._send(400, b"bad clip name or frame number")
                    return
                n = self._length(MAX_IMAGE)
                if n is None:
                    return
                data = self.rfile.read(n)
                if not data.startswith(b"\xff\xd8"):
                    self._send(400, b"not a JPEG image")
                    return
                d = photo_dir / f"video_{clip}"
                d.mkdir(parents=True, exist_ok=True)
                path = d / f"frame_{int(idx):03d}.jpg"
                path.write_bytes(data)
                if int(idx) == 0:
                    print(f"video frames arriving -> {d}/", flush=True)
                self._send(200, str(path).encode("utf-8"))
            elif u.path == "/video":
                clip, ext = q.get("clip", ""), q.get("ext", "").lower()
                if not CLIP_RE.match(clip) or ext not in VIDEO_EXT:
                    self._send(400, f"bad clip name or video type (allowed: {', '.join(sorted(VIDEO_EXT))})".encode())
                    return
                n = self._length(MAX_VIDEO)
                if n is None:
                    return
                photo_dir.mkdir(parents=True, exist_ok=True)
                path = photo_dir / f"video_{clip}.{ext}"
                left = n
                with open(path, "wb") as fh:
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        fh.write(chunk)
                        left -= len(chunk)
                if left:
                    path.unlink(missing_ok=True)
                    self._send(400, b"upload was cut off")
                    return
                print(f"video file received {n / 1048576:.1f} MB -> {path}", flush=True)
                self._send(200, str(path).encode("utf-8"))
            else:
                self._send(404, b"not found")

        def log_message(self, fmt, *args) -> None:  # keep the console quiet
            pass

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--dir", default="photos", help="folder for received photos and videos")
    p.add_argument("--out", default="out", help="folder whose pictures the results page shows")
    args = p.parse_args()
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(Path(args.dir), Path(args.out)))
    except OSError as e:
        raise SystemExit(f"cannot use port {args.port} ({e.strerror}). Try: python bundle/pi_upload.py --port {args.port + 1}")
    print(f"Open this address in the phone's browser (same Wi-Fi as the Pi):  http://{local_ip()}:{args.port}")
    print(f"Photos and videos are saved in: {args.dir}/   Results page: http://{local_ip()}:{args.port}/results")
    print("Stop with Ctrl+C.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
