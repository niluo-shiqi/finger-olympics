"""
Film hurdles, trampoline and weightlifting.   env_blender/Scripts/python film_arena.py clips/lift_x.npz videos/lift/x.mp4 [--still 1.0:side]
"""
import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import bpy
import numpy as np

from film_dive import smooth
from film_set import Studio, encode, sample

COLORS = [(0.95, 0.28, 0.08), (0.05, 0.55, 0.85), (0.95, 0.75, 0.05), (0.15, 0.7, 0.25)]


def arena(S, title, floor, x=(-1.5, 1.5), y_wall=2.4, crowd_y=0.95, look=(0, 0, 0)):
    S.box("floor", (60, 40, 0.1), (0, 0, -0.052), S.mat("ground", floor, 0.55))
    S.box("wall", (60, 0.1, 9), (0, y_wall, 4.2), S.mat("wall", (0.035, 0.10, 0.24), 0.8))
    cx = (x[0] + x[1]) / 2
    S.box("banner", (2.2, 0.02, 0.28), (cx, y_wall - 0.08, 1.32), S.mat("banner", (0.9, 0.75, 0.12), 0.6))
    S.text(title, (cx, y_wall - 0.1, 1.32), 0.17, S.mat("ink", (0.02, 0.05, 0.2), 0.5))
    S.box("ad", (x[1] - x[0] + 0.2, 0.015, 0.09), (cx, crowd_y - 0.12, 0.045), S.mat("ad", (0.75, 0.05, 0.06), 0.4))
    for i in range(int((x[1] - x[0]) / 1.1) + 1):
        S.text(["FINGER OLYMPICS", "NO WRISTS ALLOWED", "FIVE STARS, FOUR FINGERS"][i % 3], (x[0] + 0.5 + i * 1.1, crowd_y - 0.13, 0.045), 0.045, S.mat("white", (0.95, 0.95, 0.95), 0.5), extrude=0.0005)
    S.stands(x[0] - 0.3, x[1] + 0.3, crowd_y, 0.06, 8, int((x[1] - x[0] + 0.6) / 0.115), look, scale=0.023, step=(0.1, 0.08))
    S.lamp((cx - 1.2, -1.6, 2.6), (cx, 0, 0), 75, 1.0, (1, 0.96, 0.9))
    S.lamp((cx + 1.8, -0.8, 2.2), (cx, 0, 0), 40, 0.7, (0.85, 0.92, 1))
    S.lamp((cx, 0.6, 3.2), (cx, 1.5, 0.3), 70, 2.5)
    S.lamp((cx + 0.8, 1.2, 1.9), (cx, 0, 0.1), 22, 0.4)


def lift_set(S, D, meta, frames, dt):
    arena(S, "FINGER OLYMPICS", (0.16, 0.13, 0.11))
    S.box("stage", (0.9, 0.8, 0.012), (0, 0, -0.006), S.mat("wood", (0.42, 0.24, 0.11), 0.4, coat=0.3), 0.002)
    for s in (-1, 1):
        S.box("pad", (0.45, 0.16, 0.003), (0, -0.035 + 0.17 * s, 0.0005), S.mat("pad", (0.03, 0.03, 0.035), 0.8))
    kg = meta["kg"]
    bar = bpy.data.objects.new("barbell", None); S.s.collection.objects.link(bar)
    steel = S.mat("steel", (0.75, 0.75, 0.77), 0.22, 1.0)
    def on(o):
        o.parent = bar; return o
    on(S.cyl("bar", 0.0045, 0.42, (0, 0, 0), steel, "Y", 24))
    r = 0.04                                                  # same size as in the simulation; heavier = more plates
    n = max(1, min(4, math.ceil(kg / 1.25)))
    for s in (-1, 1):
        for i in range(n):
            w = 0.036 / n
            c = [(0.75, 0.04, 0.05), (0.05, 0.15, 0.6), (0.85, 0.6, 0.05), (0.05, 0.4, 0.12)][i]
            on(S.cyl("plate", r * (1 - 0.1 * i), w * 0.9, (0, s * (0.145 + w * (i + 0.5)), 0), S.mat(f"plate{i}", c, 0.4, coat=0.4), "Y", 48))
            on(S.cyl("hub", 0.012, 0.003, (0, s * (0.145 + w * n + 0.001), 0), steel, "Y", 24))
        t = S.text(f"{kg:.1f}", (0, s * (0.145 + 0.036 + 0.002), 0.02), 0.014, S.mat("white", (0.95, 0.95, 0.95), 0.5), (math.pi / 2, 0, 0 if s < 0 else math.pi), 0.0004)
        on(t)
    P = np.stack([sample(D["bar"], f[0], dt) for f in frames])
    S.track(bar, frames, P[:, :3], P[:, 3:])
    red = S.mat("saddle", (0.7, 0.05, 0.05), 0.5)
    palm = np.stack([sample(D["palm"], f[0], dt) for f in frames])
    sad = bpy.data.objects.new("saddle", None); S.s.collection.objects.link(sad)
    S.track(sad, frames, palm[:, :3], palm[:, 3:])
    for x in (-0.0095, 0.0095):
        for y in (-0.05, 0.05):
            S.box("peg", (0.006, 0.016, 0.016), (-0.034 + x, -0.035 + y, 0.0185), red, 0.001).parent = sad
    cams = dict(front=lambda t, c: ((0.95, -0.55, 0.16), (0, -0.03, 0.095), 60, 4.0),
                side=lambda t, c: ((-0.25 + 0.03 * t, -1.0, 0.13), (-0.02, -0.03, 0.09), 62, 4.0),
                low=lambda t, c: ((0.46, -0.46, 0.045), (0, -0.035, 0.095), 34, 4.0))
    return cams


def tramp_set(S, D, meta, frames, dt):
    arena(S, "FINGER OLYMPICS", (0.10, 0.22, 0.17), crowd_y=1.05)
    S.s.collection.objects  # the frame: a padded square on legs. The floor is drawn 35 cm below the bed
    R = 0.40
    blue = S.mat("padding", (0.03, 0.12, 0.5), 0.6)
    steel = S.mat("steel", (0.75, 0.75, 0.77), 0.22, 1.0)
    for s in (-1, 1):
        S.box("rail", (2 * R + 0.24, 0.09, 0.022), (0, s * (R + 0.075), 0.002), blue, 0.008)
        S.box("rail", (0.09, 2 * R + 0.24, 0.022), (s * (R + 0.075), 0, 0.002), blue, 0.008)
        for q in (-1, 1):
            S.cyl("leg", 0.008, 0.35, (s * (R + 0.08), q * (R + 0.08), -0.18), steel)
    n = 60
    g = np.linspace(-R - 0.02, R + 0.02, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    I = np.arange(n * n).reshape(n, n)
    F = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
    V = np.stack([X, Y, 0 * X], -1).reshape(-1, 3)
    m = S.mat("sheet", (0.016, 0.016, 0.02), 0.75)
    ob = S.mesh("bed", V, F, m, True, 180)
    for s in (-1, 1):                                          # markings
        pass
    ob.cycles.use_motion_blur = False
    cols = S.mat("cross", (0.75, 0.05, 0.06), 0.6)
    cross = S.mesh("cross", V, [f for f in F if (np.abs(V[f][:, 0]).max() < 0.012 and np.abs(V[f][:, 1]).max() < 0.1) or (np.abs(V[f][:, 1]).max() < 0.012 and np.abs(V[f][:, 0]).max() < 0.1)], cols, True, 180)
    bed, hands = D["bed"], D["hands"][:, 0]

    def update(t):
        z = float(sample(bed[:, None], t, dt)[0])
        c = sample(hands, t, dt)[:, :3].mean(0)[:2].clip(-R * 0.8, R * 0.8)
        edge = np.clip(1 - np.maximum(np.abs(X), np.abs(Y)) / (R + 0.02), 0, 1)
        d = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2)
        k = np.where(d < 0.12, 1.0, np.clip(1 - (d - 0.12) / (R - 0.05), 0, 1) ** 1.3)          # FAKE: stretched like a sheet. The real one is a flat plate
        V[:, 2] = (z * k * np.clip(edge * 5, 0, 1)).ravel()
        for o, dz in ((ob, 0), (cross, 0.0006)):
            W = V.copy(); W[:, 2] += dz
            o.data.vertices.foreach_set("co", W.astype(np.float32).ravel()); o.data.update()
    S.update = update
    # push the whole arena floor down
    for o in S.s.collection.objects:
        if o.name.split(".")[0] in ("floor", "ad", "t") or o.name.startswith("step"):
            if o.name.startswith("t") and o.location.z > 1:
                continue
            o.location.z -= 0.35
    for f in S.fans:
        f["pos"][2] -= 0.35
    cams = dict(side=lambda t, c: ((0.3, -1.9, 0.28), (0.0, -0.02, 0.17), 56, 4.5),
                high=lambda t, c: ((1.15, -1.0, 0.62), (0, -0.02, 0.16), 45, 4.5),
                follow=lambda t, c: ((0.5, -1.15, c[2] + 0.05), (c[0], c[1], c[2]), 58, 3.5))
    return cams


def hurdles_set(S, D, meta, frames, dt):
    xs, tall = meta["hurdles"], meta["tall"]
    lanes = D["hands"].shape[1]
    W = 0.30
    arena(S, "FINGER OLYMPICS", (0.07, 0.2, 0.08), x=(-0.4, 3.9), crowd_y=W * (lanes - 1) + 0.55, y_wall=W * (lanes - 1) + 2.1, look=(1.5, 0, 0))
    S.lamp((3.2, -1.4, 2.4), (2.6, 0, 0), 60, 1.0)
    S.lamp((0.2, -1.4, 2.4), (0.4, 0, 0), 50, 1.0)
    y0 = -W / 2
    S.box("track", (5.2, W * lanes, 0.004), (1.6, y0 + W * lanes / 2, -0.002), S.mat("track", (0.48, 0.10, 0.05), 0.85))
    white = S.mat("white", (0.95, 0.95, 0.95), 0.5)
    for i in range(lanes + 1):
        S.box("line", (5.2, 0.006, 0.0012), (1.6, y0 + W * i, 0.0002), white)
    S.box("start", (0.008, W * lanes, 0.0012), (0.06, y0 + W * lanes / 2, 0.0002), white)
    for i in range(int(W * lanes / 0.03)):
        for j in range(3):
            S.box("chk", (0.03, 0.03, 0.0012), (meta["finish"] + 0.03 * j, y0 + 0.015 + 0.03 * i, 0.0003), S.mat("black", (0.01, 0.01, 0.01), 0.5) if (i + j) % 2 else white)
    steel = S.mat("hsteel", (0.1, 0.2, 0.7), 0.35, coat=0.3)
    for l in range(lanes):
        S.text(str(l + 1), (-0.22, W * l, 0.0012), 0.12, white, (0, 0, -math.pi / 2), 0.0002)
        for h, x in enumerate(xs):
            z = -(0.05 - tall)
            e = bpy.data.objects.new("hurdle", None); S.s.collection.objects.link(e)
            S.box("bar", (0.004, 0.25, 0.012), (0, 0, 0.044), white, 0.0008).parent = e
            S.box("stripe", (0.0046, 0.05, 0.0122), (0, 0, 0.044), S.mat("stripe", (0.75, 0.05, 0.06), 0.4)).parent = e
            for s in (-1, 1):
                S.box("post", (0.004, 0.006, 0.042), (0, 0.12 * s, 0.021), steel).parent = e
            a = np.array([float(sample(D["hurdles"][:, l, h][:, None], f[0], dt)[0]) for f in frames])
            S.track(e, frames, np.tile([x, W * l, 0.001 + z], (len(frames), 1)), np.stack([np.cos(a / 2), 0 * a, np.sin(a / 2), 0 * a], -1))
    mid = W * (lanes - 1) / 2
    lead = lambda c: c[0]
    cams = dict(side=lambda t, c: ((c[0] + 0.25, -1.25, 0.28), (c[0] + 0.05, mid * 0.6, 0.08), 42 if lanes > 1 else 50, 5.6),
                front=lambda t, c: ((c[0] + 0.95, -0.45 if lanes > 1 else -0.35, 0.22), (c[0], mid, 0.08), 42, 5.0),
                low=lambda t, c: ((c[0] + 0.3, -0.5, 0.05), (c[0] + 0.02, 0, 0.07), 38, 4.0),
                finish=lambda t, c: ((meta["finish"] + 0.75, -0.8, 0.3), (meta["finish"] - 0.1, mid, 0.06), 42, 6.0))
    return cams


SETS = dict(lift=lift_set, trampoline=tramp_set, hurdles=hurdles_set)


def main(a):
    D = dict(np.load(a.clip))
    meta, dt = json.loads(str(D["meta"])), float(D["dt"])
    H = D["hands"]
    Tend = (len(H) - 1) * dt
    S = Studio((a.w, a.w * 9 // 16), a.samples, a.fps)
    S.update = lambda t: None
    frames = []
    if a.still:
        S.s.render.use_motion_blur = False
        frames = [(float(x.split(":")[0]), x.split(":")[1], 1.0) for x in a.still]
    for sh in a.shots or []:                                   # from:to:speed:camera
        s0, s1, sp, cam = sh.split(":")
        s0, s1, sp = float(s0), min(float(s1), Tend), float(sp)
        frames += [(s0 + i * sp / a.fps, cam, sp) for i in range(int((s1 - s0) / sp * a.fps))]
    cams = SETS[meta["event"]](S, D, meta, frames, dt)
    for l in range(H.shape[1]):
        parts = S.hand(tip=COLORS[l % 4], name=f"h{l}")
        for p in range(len(parts)):
            P = np.stack([sample(H[:, l], f[0], dt)[p] for f in frames])
            S.track(parts[p], frames, P[:, :3], P[:, 3:])
    c = H[..., :3].mean(2)
    c = smooth(c[:, meta.get("follow", 0)], 60)
    tmp = Path(tempfile.mkdtemp(prefix="film_"))
    happy = meta.get("cheer_t", 1e9)
    for f, (t, cam, sp) in enumerate(frames):
        S.update(t); S.cheer(t, 1.6 if t > happy else 0.25)
        pos, tgt, lens, fs = cams[cam](t, c[min(int(t / dt), len(c) - 1)])
        S.aim(pos, tgt, lens, fs)
        S.s.frame_set(f)
        S.shoot(tmp / f"{f:05d}.jpg")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    if a.still:
        for f in range(len(frames)):
            shutil.copy(tmp / f"{f:05d}.jpg", f"{out}_{f}.jpg")
    else:
        encode(tmp, out, a.fps)
        out.with_suffix(".json").write_text(json.dumps(dict(meta=meta, fps=a.fps, frames=[dict(t=t, cam=c, speed=s) for t, c, s in frames])))
    shutil.rmtree(tmp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip"); p.add_argument("out")
    p.add_argument("--w", type=int, default=1280)
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--shots", nargs="*")
    p.add_argument("--still", nargs="*")
    main(p.parse_args())
