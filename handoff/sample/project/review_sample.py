"""Measured checks for the sample (and, with other arguments, the full film).

  python3 review_sample.py --video ../taki-sample.mp4 --in 0 --frames-total 472 --out ../review

Writes to --out: probe.txt (streams, duration, frame count, decode errors, audio offsets), motion.txt,
sheet-<shot>.jpg (6 fps contact sheets per shot), compare-78.jpg (a held frame next to the JPG),
subs-<n>.jpg (the frame in the middle of each subtitle cue).
Needs ffmpeg/ffprobe, numpy, Pillow.
"""
import argparse
import json
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FPS = 24
SHOTS = [("S01", 0.0, 7.08), ("S02", 7.08, 13.60), ("S03", 13.60, 15.98), ("S04", 15.98, 19.667)]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def pcm(path, start, dur, sr=48000):
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path,
                          "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(out, np.float32)


def offset(a, b, sr=48000):
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    F = np.fft.rfft(a, 2 * n) * np.conj(np.fft.rfft(b, 2 * n))
    c = np.fft.irfft(F)
    k = int(np.argmax(c))
    if k > n:
        k -= 2 * n
    corr = c.max() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return k / sr * 1000.0, corr


def frame_at(video, t, path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", path])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--in", dest="t_in", type=float, default=0.0)
    ap.add_argument("--frames-total", type=int, default=472)
    ap.add_argument("--out", required=True)
    ap.add_argument("--card", default="78")
    ap.add_argument("--card-time", type=float, default=19.40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = []
    pr = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-count_frames", "-of", "json",
                         a.video]).stdout)
    for s in pr["streams"]:
        if s["codec_type"] == "video":
            lines.append(f"video: {s['codec_name']} {s['width']}x{s['height']} {s['r_frame_rate']} fps, "
                         f"{s.get('nb_read_frames')} frames, pix_fmt {s['pix_fmt']}")
        else:
            lines.append(f"audio: {s['codec_name']} {s['sample_rate']} Hz {s['channels']} ch, "
                         f"duration {float(s['duration']):.3f}s")
    lines.append(f"container duration: {float(pr['format']['duration']):.3f}s "
                 f"(expected {a.frames_total / FPS:.3f}s = {a.frames_total} frames)")
    err = run(["ffmpeg", "-v", "error", "-i", a.video, "-f", "null", "-"]).stderr.strip()
    lines.append("decode to the end: " + ("no errors" if not err else err[:400]))
    wav = os.path.join(REPO, "taki", "sound", "venus-80s.wav")
    dur = a.frames_total / FPS
    for t in (1.0, dur / 2, dur - 1.6):
        ms, corr = offset(pcm(a.video, t, 1.0), pcm(wav, a.t_in + t, 1.0))
        lines.append(f"audio vs WAV at {a.t_in + t:6.2f}s: offset {ms:+.2f} ms, correlation {corr:.3f}")
    # motion per half second: mean change over two frames (one stop-motion step), subtitle band cropped.
    # A run near zero is a still; keep those only where a held pause is meant.
    w, h = 192, 108
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", a.video, "-vf", f"scale={w}:{h},format=gray",
                          "-f", "rawvideo", "-"], capture_output=True).stdout
    F = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)[:, :int(h * 0.82)]
    d = np.abs(F[2:] - F[:-2]).mean(axis=(1, 2))
    mo = []
    for i in range(0, len(d), 12):
        m = float(d[i:i + 12].mean())
        mo.append(f"{a.t_in + i / FPS:7.2f}s  {m:6.2f}  " + "#" * int(m * 4))
    open(os.path.join(a.out, "motion.txt"), "w").write("\n".join(mo) + "\n")
    lines.append(f"motion: lowest half-second {min(float(d[i:i + 12].mean()) for i in range(0, len(d), 12)):.2f} "
                 f"(see motion.txt)")
    # contact sheets per shot
    for name, t0, t1 in SHOTS:
        if t0 >= dur:
            continue
        p = os.path.join(a.out, f"sheet-{name}.jpg")
        n = max(1, int((min(t1, dur) - t0) * 6))
        rows = (n + 5) // 6
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-to", f"{min(t1, dur):.3f}", "-i", a.video,
                        "-vf", f"fps=6,scale=320:-1,tile=6x{rows}", "-frames:v", "1", p])
    # held frame vs the original JPG
    fr = os.path.join(a.out, "_card.png")
    frame_at(a.video, a.card_time, fr)
    im = Image.open(fr).convert("RGB")
    jp = Image.open(os.path.join(REPO, "taki", "photos", f"{a.card}.jpg")).convert("RGB")
    H = 1080
    jp = jp.resize((int(jp.width * H / jp.height), H))
    c = Image.new("RGB", (im.width + jp.width + 20, H), (30, 30, 30))
    c.paste(im, (0, 0))
    c.paste(jp, (im.width + 20, 0))
    d = ImageDraw.Draw(c)
    d.text((20, 20), f"sample {a.card_time:.2f}s (frame {int(a.card_time * FPS)})", fill=(255, 255, 0))
    d.text((im.width + 40, 20), f"taki/photos/{a.card}.jpg", fill=(255, 255, 0))
    c.save(os.path.join(a.out, f"compare-{a.card}.jpg"), quality=90)
    os.remove(fr)
    # subtitle mid frames
    import re
    srt = open(os.path.join(HERE, "subs", "taki-sample.srt"), encoding="utf-8").read()
    for i, m in enumerate(re.finditer(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)\n(.+?)(?:\n\n|$)", srt, re.S)):
        g = [int(x) for x in m.groups()[:8]]
        s0 = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        s1 = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        frame_at(a.video, (s0 + s1) / 2, os.path.join(a.out, f"subs-{i + 1}.jpg"))
        lines.append(f"subtitle {i + 1}: {s0:.3f}-{s1:.3f}s  {m.group(9).strip()!r}")
    open(os.path.join(a.out, "probe.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
