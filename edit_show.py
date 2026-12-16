"""
The TV edit: captions, replay tags, the judges' scoreboard and sound.    env_sim/Scripts/python edit_show.py shows/dive.json videos/high_diving.mp4

All sound is made here out of filtered noise and a few sine waves (crowd, splash, boing, clack). Nothing recorded, nothing from the simulation.
show file: {"title": ..., "subtitle": ..., "segments": [{"video":, "caption":, "sub":, "score": true/false, "note": ...}], "end": [lines]}
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

W, H, FPS, SR = 1280, 720, 30, 44100
F = lambda n, b=True: ImageFont.truetype("C:/Windows/Fonts/" + ("ariblk.ttf" if b == 2 else "arialbd.ttf" if b else "arial.ttf"), n)
NAVY, GOLD, RED, WHITE = (9, 22, 52), (240, 190, 40), (200, 30, 35), (250, 250, 250)
rng = np.random.default_rng(0)


def ease(x): return float(np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)))


def card(title, lines, t, big=74):
    im = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(im)
    for i in range(5):                                       # five stubby fingers instead of rings
        h = 60 + [10, 34, 44, 30, -8][i] + 10 * np.sin(6 * t + i)
        x = W / 2 - 130 + 56 * i
        d.rounded_rectangle([x, 190 - h, x + 40, 190], 20, fill=[(233, 110, 60), (240, 190, 40), (60, 160, 220), (70, 180, 90), (210, 50, 60)][i])
        for e in (11, 27):
            d.ellipse([x + e - 6, 200 - h + 6, x + e + 6, 218 - h + 6], fill=WHITE); d.ellipse([x + e - 2, 207 - h + 6, x + e + 4, 215 - h + 6], fill=(0, 0, 0))
    f = F(big, 2)
    while d.textlength(title, f) > W - 100:
        big -= 4; f = F(big, 2)
    d.text((W / 2, 290), title, font=f, fill=GOLD, anchor="mm")
    for i, l in enumerate(lines):
        d.text((W / 2, 380 + 46 * i), l, font=F(28, 0), fill=WHITE, anchor="mm")
    return im


def lower_third(im, cap, sub, a):
    if a <= 0:
        return im
    o = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(o)
    w = max(d.textlength(cap, F(34)), d.textlength(sub or "", F(22, 0))) + 60
    x = -w + (w + 40) * a
    d.rectangle([x, H - 136, x + w, H - 50], fill=(*NAVY, 225)); d.rectangle([x, H - 136, x + 9, H - 50], fill=GOLD)
    d.text((x + 30, H - 127), cap, font=F(34), fill=WHITE); d.text((x + 30, H - 84), sub or "", font=F(22, 0), fill=(200, 212, 235))
    return Image.alpha_composite(im.convert("RGBA"), o).convert("RGB")


def scoreboard(im, sc, t):
    o = Image.new("RGBA", (W, H), (5, 10, 25, int(150 * ease(t * 3)))); d = ImageDraw.Draw(o)
    last = {}
    for x in sc["panel"]:
        last[x["judge"]] = x
    for i, (n, x) in enumerate(last.items()):
        a = ease((t - 0.25 - 0.45 * i) * 4)
        if a <= 0:
            continue
        y = 96 + 140 * i + 30 * (1 - a)
        d.rounded_rectangle([90, y, W - 90, y + 124], 12, fill=(*NAVY, int(240 * a)))
        d.rounded_rectangle([106, y + 14, 226, y + 110], 10, fill=(*WHITE, int(255 * a)))
        d.text((166, y + 62), f"{x['score']:.1f}", font=F(46, 2), fill=(*NAVY, int(255 * a)), anchor="mm")
        d.text((250, y + 12), n, font=F(24), fill=(*GOLD, int(255 * a)))
        for j, l in enumerate(textwrap.wrap(x["comment"], 82)[:3]):
            d.text((250, y + 40 + 27 * j), l, font=F(23, 0), fill=(*WHITE, int(255 * a)))
    if t > 1.8:
        s = f"{sc['mean']:.2f}  x  difficulty {sc['difficulty']:.1f}  =  {sc['total']:g}" + ("   (after an argument)" if sc["rounds"] > 1 else "")
        d.rounded_rectangle([90, 528, W - 90, 598], 12, fill=(*GOLD, 255)); d.text((W / 2, 563), s, font=F(32, 2), fill=NAVY, anchor="mm")
    return Image.alpha_composite(im.convert("RGBA"), o).convert("RGB")


def band(n, lo, hi): return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.normal(0, 1, n))


class Sound:
    def __init__(self): self.x = np.zeros(SR * 5)
    def add(self, t, s, g=1.0):
        i = int(t * SR)
        if i + len(s) > len(self.x):
            self.x = np.concatenate([self.x, np.zeros(i + len(s) - len(self.x) + SR * 5)])
        if i >= 0: self.x[i:i + len(s)] += g * s
    def splash(self, t, mess, slow):
        n = int(SR * (0.9 + 0.6 * mess) * (1.6 if slow else 1)); e = np.linspace(0, 1, n)
        self.add(t, band(n, 250 if slow else 500, 2500 if slow else 6000) * np.exp(-5 * e) * np.minimum(e * 60, 1), 0.25 + 0.5 * mess)
        self.add(t, np.sin(2 * np.pi * np.cumsum(np.linspace(140, 45, n // 3)) / SR) * np.exp(-6 * np.linspace(0, 1, n // 3)), 0.35)
    def cheer(self, t, secs=2.6, g=0.5):
        n = int(SR * secs); e = np.linspace(0, 1, n); env = np.minimum(e * 8, 1) * (1 - e) ** 1.2
        self.add(t, (band(n, 500, 1400) + 0.7 * band(n, 1500, 3500)) * env, g)
        for _ in range(60):                                  # tiny claps
            k = 500; self.add(t + rng.uniform(0.1, secs * 0.8), band(k, 1200, 5000) * np.exp(-np.linspace(0, 9, k)), g * 0.5)
    def groan(self, t):
        n = int(SR * 1.3); e = np.linspace(0, 1, n); f = np.linspace(230, 130, n)
        self.add(t, sum(np.sin(2 * np.pi * np.cumsum(f * r) / SR + i) for i, r in enumerate((1, 1.02, 0.75, 1.27))) * np.sin(np.pi * e) ** 0.7, 0.07)
    def boing(self, t, slow=False):
        n = int(SR * 0.45); e = np.linspace(0, 1, n); k = 0.5 if slow else 1
        self.add(t, np.sin(2 * np.pi * np.cumsum(k * (110 + 70 * e + 14 * np.sin(60 * e))) / SR) * np.exp(-5 * e), 0.35)
    def clack(self, t):
        n = 3000; self.add(t, band(n, 900, 4000) * np.exp(-np.linspace(0, 12, n)), 0.7)
    def thud(self, t):
        n = 9000; self.add(t, np.sin(2 * np.pi * np.cumsum(np.linspace(110, 40, n)) / SR) * np.exp(-np.linspace(0, 7, n)), 0.8); self.clack(t)
    def whistle(self, t):
        n = int(SR * 0.35); e = np.arange(n) / SR
        self.add(t, np.sin(2 * np.pi * 2300 * e + 5 * np.sin(2 * np.pi * 34 * e)) * np.minimum(1, (0.35 - e) * 20) * np.minimum(1, e * 60), 0.09)


def events(meta):
    """things that make a noise: (time in the clip, what)"""
    ev = meta["event"]
    if ev == "dive":
        return [(meta["entry_t"], "splash"), (meta["entry_t"] + 0.35, "cheer" if meta["landed"] else "groan")]
    if ev == "trampoline":
        return [(b["t"], "boing") for b in meta["bounces"]] + ([(meta["cheer_t"], "cheer")] if meta["finished_routine"] else [(meta["fell_at_s"] or 99, "groan")])
    if ev == "lift":
        return [(meta["finished_t"], "cheer")] if meta["lifted"] else [(meta["finished_t"], "thud"), (meta["finished_t"] + 0.2, "groan")]
    return [(c, "clack") for c in meta.get("clacks", [])] + [(meta["cheer_t"], "cheer")]


def main(show, out):
    S = json.loads(Path(show).read_text(encoding="utf-8"))
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    raw, wav = out.with_suffix(".tmp.mp4"), out.with_suffix(".tmp.wav")
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(raw)], stdin=subprocess.PIPE)
    snd, n = Sound(), 0

    def put(im):
        nonlocal n
        ff.stdin.write(np.asarray(im, dtype=np.uint8).tobytes()); n += 1

    snd.whistle(0.5)
    for i in range(int(3.0 * FPS)):
        put(card(S["title"], S.get("subtitle", []), i / FPS))
    for seg in S["segments"]:
        v = Path(seg["video"])
        info = json.loads(v.with_suffix(".json").read_text())
        ev, last, i0, im = events(info["meta"]), None, n, None
        fr = info["frames"]
        for i, f in enumerate(imageio.get_reader(v)):
            if i >= len(fr):
                break
            im = Image.fromarray(f)
            if im.size != (W, H):
                im = im.resize((W, H), Image.LANCZOS)
            t, sp = fr[i]["t"], fr[i]["speed"]
            if last is not None and 0 < t - last < 0.2:
                for te, what in ev:
                    if last < te <= t:
                        now = n / FPS
                        if what == "splash": snd.splash(now, info.get("splash", 0.3), sp < 0.9)
                        elif what == "boing": snd.boing(now, sp < 0.9)
                        elif what in ("cheer", "groan") and sp < 0.9: pass
                        else: getattr(snd, what)(now)
            last = t
            s = i / FPS
            im2 = lower_third(im, seg["caption"], seg.get("sub"), ease(s * 3) * ease((4.0 - s) * 3))
            if sp < 0.9:
                d = ImageDraw.Draw(im2); d.rectangle([W - 236, 34, W - 34, 78], fill=RED); d.text((W - 135, 56), f"REPLAY  {sp:g}x", font=F(24), fill=WHITE, anchor="mm")
            if seg.get("tag"):
                d = ImageDraw.Draw(im2); w = d.textlength(seg["tag"], F(22)); d.rectangle([34, 34, 58 + w, 74], fill=RED); d.text((46, 42), seg["tag"], font=F(22), fill=WHITE)
            put(im2)
        if seg.get("score"):
            sc = json.loads(v.with_suffix(".score.json").read_text(encoding="utf-8"))
            snd.cheer(n / FPS + 1.8, 2.2, 0.25 + 0.03 * sc["mean"])
            for i in range(int(8.0 * FPS)):
                put(scoreboard(im, sc, i / FPS))
    if S.get("end"):
        for i in range(int(4.5 * FPS)):
            put(card(S["end"][0], S["end"][1:], i / FPS, 54))
    ff.stdin.close(); ff.wait()
    x = np.zeros(int(n / FPS * SR)); k = min(len(x), len(snd.x)); x[:k] = snd.x[:k]
    x += 0.018 * band(len(x), 250, 1100) * (1 + 0.4 * np.sin(np.arange(len(x)) / SR * 0.9))        # the murmur of three hundred fingers
    x = np.tanh(x * 0.9) * 0.8
    wavfile.write(wav, SR, (x * 32000).astype(np.int16))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(raw), "-i", str(wav), "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out)], check=True)
    raw.unlink(); wav.unlink()
    print(out, f"{n / FPS:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:3])
