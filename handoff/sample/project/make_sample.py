"""Frames + the song + the Chinese subtitles -> an MP4 (the whole film, or the 59-80 s sample)

  python3 make_sample.py --frames <dir of fNNNN.png> --out ../../taki-mv.mp4 --in 0 --frames-total 1920
  python3 make_sample.py --frames <dir> --out ../taki-sample.mp4 --in 59.0 --frames-total 504 --first 1416

* Stop-motion holds: a frame that was not rendered (scene.py --twos) repeats the last rendered one.
* Audio: the same window of taki/sound/venus-80s.wav, sample-accurate, 48 kHz.
* Subtitles: cues of taki/sound/venus-zh.srt that overlap the window, shifted by -in, burned in with
  libass in fonts/NekoRinSubs-Regular.ttf (an OFL subset of LXGW WenKai, renamed as the OFL asks).
Needs ffmpeg built with libass and libx264 on PATH (or --ffmpeg).
"""
import argparse
import os
import re
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FPS = 24


def parse_srt(path):
    txt = open(path, encoding="utf-8").read().replace("\r\n", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", txt.strip()):
        lines = block.strip().split("\n")
        m = re.match(r"(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)", lines[1])
        a = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 1000
        b = int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8]) / 1000
        cues.append((a, b, lines[2:]))
    return cues


def ts_ass(x):
    cs = int(round(x * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ts_srt(x):
    ms = int(round(x * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_subs(cues, t_in, t_out, ass_path, srt_path, w=1920, h=1080):
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyric,NekoRin Subs,58,&H00F2F4F6,&H00F2F4F6,&H66101010,&H88000000,0,0,0,0,100,100,2,0,1,2.2,1.6,2,120,120,64,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev, srt = [], []
    n = 0
    for a, b, lines in cues:
        if b <= t_in or a >= t_out:
            continue
        a2, b2 = max(a, t_in) - t_in, min(b, t_out) - t_in
        ev.append(f"Dialogue: 0,{ts_ass(a2)},{ts_ass(b2)},Lyric,,0,0,0,," + "\\N".join(lines))
        n += 1
        srt.append(f"{n}\n{ts_srt(a2)} --> {ts_srt(b2)}\n" + "\n".join(lines) + "\n")
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(ev) + "\n")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "taki-sample.mp4"))
    ap.add_argument("--in", dest="t_in", type=float, default=59.0)
    ap.add_argument("--frames-total", type=int, default=504)
    ap.add_argument("--first", type=int, default=0, help="number of the frame file that starts the window")
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    ap.add_argument("--crf", type=int, default=17)
    a = ap.parse_args()
    n = a.frames_total
    t_out = a.t_in + n / FPS
    tmp = tempfile.mkdtemp(prefix="taki_sample_")
    # 1. a contiguous sequence: held frames point at the last rendered pose
    last = None
    for f in range(n):
        p = os.path.join(a.frames, f"f{f + a.first:04d}.png")
        if os.path.exists(p):
            last = p
        if last is None:
            raise SystemExit(f"frame {f} missing and nothing before it")
        os.symlink(os.path.abspath(last), os.path.join(tmp, f"s{f:04d}.png"))
    # 2. subtitles for the window
    subs_dir = os.path.join(HERE, "subs")
    os.makedirs(subs_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.out))[0]
    ass = os.path.join(subs_dir, f"{base}.ass")
    srt = os.path.join(subs_dir, f"{base}.srt")
    k = write_subs(parse_srt(os.path.join(REPO, "taki", "sound", "venus-zh.srt")), a.t_in, t_out, ass, srt)
    print(f"[sample] {k} subtitle cues in {a.t_in:.3f}-{t_out:.3f}s")
    # 3. encode: picture + the same window of the WAV + burned subtitles
    wav = os.path.join(REPO, "taki", "sound", "venus-80s.wav")
    fonts = os.path.join(HERE, "fonts")
    ass_esc = ass.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    vf = f"subtitles=filename='{ass_esc}':fontsdir='{fonts}'"
    cmd = [a.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
           "-framerate", str(FPS), "-i", os.path.join(tmp, "s%04d.png"),
           "-ss", f"{a.t_in:.6f}", "-t", f"{n / FPS:.6f}", "-i", wav,
           "-map", "0:v", "-map", "1:a",
           "-vf", vf, "-r", str(FPS), "-fps_mode", "cfr",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-tune", "film",
           "-af", f"afade=t=in:st=0:d=0.04,afade=t=out:st={n / FPS - 0.25:.3f}:d=0.25",
           "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
           "-frames:v", str(n), "-movflags", "+faststart", os.path.abspath(a.out)]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp)
    print(f"[sample] wrote {os.path.abspath(a.out)}  ({n} frames, {n / FPS:.3f}s, {FPS} fps)")


if __name__ == "__main__":
    main()
