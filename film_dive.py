"""
Film a dive.   env_blender/Scripts/python film_dive.py clips/dive_forward_1_1-4.npz videos/dive/forward.mp4 [--still 1.0]

FAKED: the water. Ripples are a small wave equation nudged by whatever parts of the hand cross the surface.
The splash is a fountain of droplets whose size depends on how flat the hand hits (so clean entries really do look cleaner).
"""
import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import bpy
import numpy as np

from film_set import Studio, encode, sample

H = 1.5
PX, PY, DEPTH = (-0.38, 1.9), (-1.0, 1.0), 0.75            # the pool


def build_pool(S):
    tile = S.tiles("pooltile", (0.05, 0.42, 0.62), (0.75, 0.9, 0.95), 1.0)
    deck = S.tiles("deck", (0.72, 0.68, 0.6), (0.5, 0.47, 0.42), 1.0, 0.4)
    cx, cy = sum(PX) / 2, sum(PY) / 2
    lx, ly = PX[1] - PX[0], PY[1] - PY[0]
    S.box("pool", (lx, ly, DEPTH), (cx, cy, -DEPTH / 2), tile, uv=0.16, inward=True)
    for x in (-0.6, -0.2, 0.2, 0.6):                          # lane lines on the floor
        S.box("lane", (lx * 0.85, 0.03, 0.002), (cx, x, -DEPTH + 0.002), S.mat("lane", (0.01, 0.03, 0.12), 0.3))
    z = 0.035
    for sx, sy, px, py in ((1.6, 8, PX[0] - 0.8, 0), (3, 8, PX[1] + 1.5, 0), (lx, 3, cx, PY[0] - 1.5), (lx, 3, cx, PY[1] + 1.5)):
        S.box("deck", (sx, sy, 0.3), (px, py, z - 0.15), deck, uv=0.2)
    white, red = S.mat("tower", (0.85, 0.86, 0.88), 0.35), S.mat("trim", (0.75, 0.05, 0.06), 0.35, coat=0.5)
    S.box("platform", (0.6, 0.32, 0.03), (-0.30, 0, H - 0.0155), white, 0.004)
    S.box("mat", (0.58, 0.28, 0.001), (-0.30, 0, H), S.mat("grip", (0.1, 0.22, 0.45), 0.9))
    S.box("trim", (0.004, 0.32, 0.03), (0.001, 0, H - 0.0155), red)
    S.box("column", (0.16, 0.2, H), (-0.53, 0, H / 2 - 0.03), white, 0.008)
    for i in range(22):                                       # a ladder nobody has fingers long enough for
        S.cyl("rung", 0.004, 0.14, (-0.64, 0, 0.1 + i * 0.065), S.mat("steel", (0.7, 0.7, 0.72), 0.25, 1.0), "Y", 10)
    for s in (-1, 1):
        S.cyl("rail", 0.005, H + 0.12, (-0.64, 0.07 * s, H / 2 + 0.06), S.mat("steel"), "Z", 12)
        S.cyl("hrail", 0.004, 0.36, (-0.42, 0.15 * s, H + 0.11), S.mat("steel"), "X", 12)
        for x in (-0.6, -0.42, -0.24):
            S.cyl("post", 0.004, 0.11, (x, 0.15 * s, H + 0.055), S.mat("steel"), "Z", 12)
    S.box("wall", (9, 0.1, 5), (0.8, 2.75, 2.2), S.mat("wall", (0.035, 0.10, 0.24), 0.8))
    S.box("banner", (2.6, 0.02, 0.34), (0.7, 2.66, 1.62), S.mat("banner", (0.9, 0.75, 0.12), 0.6))
    S.text("FINGER OLYMPICS", (0.7, 2.64, 1.62), 0.22, S.mat("ink", (0.02, 0.05, 0.2), 0.5))
    for i, (x, s) in enumerate(((-1.35, "TINY"), (2.75, "BRAVE"))):
        S.box("b", (0.95, 0.02, 0.24), (x, 2.66, 1.62), S.mat(f"b{i}", [(0.75, 0.1, 0.12), (0.1, 0.5, 0.35)][i], 0.6))
        S.text(s, (x, 2.64, 1.62), 0.16, S.mat("white", (0.95, 0.95, 0.95), 0.5))
    S.stands(-1.7, 3.1, 1.45, 0.2, 9, 34, (0.5, -1, 0), scale=0.026, step=(0.115, 0.09))
    S.lamp((0.3, -2.2, 3.6), (0.4, 0.2, 0.8), 90, 1.6, (1, 0.97, 0.92))
    S.lamp((-1.8, -1.2, 2.6), (0, 0, 1.2), 35, 0.8, (0.85, 0.92, 1))
    S.lamp((1.5, 0.5, 4.0), (1, 1.9, 0.6), 110, 2.5)
    S.lamp((2.8, 0.9, 2.4), (0, 0, 1.2), 30, 0.6)
    S.lamp((0.8, 0, 2.9), (0.8, 0, 0), 40, 1.5)


class Water:
    N = (184, 160)

    def __init__(self, S):
        nx, ny = self.N
        self.x = np.linspace(*PX, nx); self.y = np.linspace(*PY, ny)
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        V = np.stack([X, Y, 0 * X], -1).reshape(-1, 3)
        I = np.arange(nx * ny).reshape(nx, ny)
        F = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
        m = bpy.data.materials.new("water")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out, mix, lp = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeLightPath")
        g, tr = nt.nodes.new("ShaderNodeBsdfGlass"), nt.nodes.new("ShaderNodeBsdfTransparent")
        g.inputs["IOR"].default_value, g.inputs["Roughness"].default_value = 1.33, 0.0
        g.inputs["Color"].default_value = (0.86, 0.97, 1, 1)
        tr.inputs["Color"].default_value = (0.75, 0.93, 1, 1)
        nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs[0])     # let light through, or the pool would be pitch dark
        nt.links.new(g.outputs[0], mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs[0])
        self.ob = S.mesh("water", V, F, m, True, 180)
        self.ob.cycles.use_motion_blur = False
        self.V, self.h, self.v, self.X, self.Y = V, 0 * X, 0 * X, X, Y
        rng = np.random.default_rng(3)
        self.amb = [(rng.uniform(8, 26) * np.array([math.cos(a), math.sin(a)]), rng.uniform(0, 6)) for a in rng.uniform(0, 6.28, 9)]

    def step(self, dt, parts, vels):
        n = 4
        for _ in range(n):
            h = self.h
            p = np.pad(h, 1, mode="edge")
            lap = p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * h
            self.v += dt / n * (0.55 ** 2 / (self.x[1] - self.x[0]) ** 2 * lap - 1.1 * self.v + 1.5 * lap / (dt / n) * 0.02)
            self.h = h + dt / n * self.v
        for (x, y, z), w in zip(parts, vels):
            if abs(z) < 0.035:
                r2 = ((self.X - x) ** 2 + (self.Y - y) ** 2) / 0.03 ** 2
                self.v += np.clip(w, -2.5, 2.5) * 0.10 * np.exp(-r2) * (dt / 0.004) * (1 - abs(z) / 0.035)
        self.h = np.clip(self.h, -0.12, 0.12)

    def show(self, t):
        a = sum(0.0007 * np.sin(k[0] * self.X + k[1] * self.Y + ph + 2.2 * math.sqrt(np.linalg.norm(k)) * t) for k, ph in self.amb)
        self.V[:, 2] = (self.h + a).ravel()
        self.ob.data.vertices.foreach_set("co", self.V.astype(np.float32).ravel())
        self.ob.data.update()


class Splash:
    def __init__(self, S, meta, pos0, vel0, seed=0):
        rng = np.random.default_rng(seed)
        tilt = min(90, abs(meta["tilt_deg"]) if meta["tilt_deg"] < 90 else 180 - meta["tilt_deg"])
        mess = 0.12 + 0.88 * (tilt / 90) ** 0.8 + 0.12 * (1 - meta["straight"])
        self.mess = mess = min(1.2, mess)
        n = int(350 + 3600 * mess)
        self.t0 = rng.gamma(2.0, 0.018 + 0.03 * mess, n)
        a, r = rng.uniform(0, 6.283, n), rng.uniform(0.015, 0.03 + 0.09 * mess, n)
        out = rng.normal(0.35 + 0.8 * mess, 0.25, n)
        up = np.abs(rng.normal(0, 1, n)) * (0.9 + 1.5 * mess) + 0.5
        along = np.minimum(self.t0, 0.15)                         # the hole in the water moves along with the hand
        self.p0 = np.stack([pos0[0] + r * np.cos(a) + along * vel0[0], pos0[1] + r * np.sin(a) + along * vel0[1], 0 * a], -1)
        self.v0 = np.stack([out * np.cos(a) + 0.15 * vel0[0], out * np.sin(a), up], -1)
        self.size = np.clip(rng.lognormal(-6.15, 0.5, n), 0.0008, 0.007)
        ico = bpy.data.meshes.new("i")
        import bmesh
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1); bm.to_mesh(ico)
        self.iv = np.array([v.co for v in ico.vertices]); f = np.array([p.vertices for p in ico.polygons])
        F = (f[None] + np.arange(n)[:, None, None] * len(self.iv)).reshape(-1, 3)
        m = S.mat("drops", (0.9, 0.97, 1.0), 0.03)
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Transmission Weight"].default_value, b.inputs["IOR"].default_value = 0.8, 1.33
        self.ob = S.mesh("drops", np.zeros((n * len(self.iv), 3)), F, m, True, 180)
        self.ob.cycles.use_motion_blur = False

    def show(self, t):
        s = np.maximum(t - self.t0, 0)[:, None]
        p = self.p0 + self.v0 * s * np.exp(-0.5 * s) + np.array([0, 0, -4.905]) * s ** 2
        v = self.v0 + np.array([0, 0, -9.81]) * s
        on = (t > self.t0) & (p[:, 2] > -0.01)
        k = (self.size * on)[:, None, None]
        d = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)
        st = 1 + 0.35 * np.linalg.norm(v, axis=-1)[:, None, None]
        iv = np.repeat(self.iv[None], len(p), 0)
        al = (iv * d[:, None]).sum(-1, keepdims=True)
        V = p[:, None] + k * (iv + (st - 1) * al * d[:, None])      # drops stretch along their flight
        self.ob.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
        self.ob.data.update()


def smooth(x, w):
    k = np.hanning(2 * w + 1); k /= k.sum()
    return np.stack([np.convolve(np.pad(x[:, i], w, mode="edge"), k, "valid") for i in range(x.shape[1])], -1)


def main(a):
    D = np.load(a.clip)
    meta, tr, dt = json.loads(str(D["meta"])), D["hands"][:, 0], float(D["dt"])
    S = Studio((a.w, a.w * 9 // 16), a.samples, a.fps)
    build_pool(S)
    parts = S.hand(tip=(0.95, 0.28, 0.08))
    T0, Tend = meta["entry_t"], (len(tr) - 1) * dt
    c = tr[..., :3].mean(1)
    i0 = int(T0 / dt)
    entry = tr[i0 + 2, :, :3][np.argsort(tr[i0 + 2, :, 2])[:3]].mean(0)
    vel = (c[i0] - c[i0 - 5]) / (5 * dt)
    water, spl = Water(S), Splash(S, meta, entry, vel)
    cs = smooth(c, 14)
    start = max(0.0, T0 - 1.75)
    # shots: (from, to, speed, camera)
    shots = [(start, min(T0 + 1.0, Tend), 1.0, "wide"), (max(start, T0 - 1.0), T0 + 0.10, 0.28, "close"), (T0 - 0.12, T0 + 0.55, 0.25, "pool"), (T0 + 1.3, Tend, 1.0, "thumb")]
    if a.shots:
        shots = [s for s in shots if s[3] in a.shots.split(",")]
    frames = []
    for s0, s1, sp, cam in shots:
        n = int((s1 - s0) / sp * a.fps)
        frames += [(s0 + i * sp / a.fps, cam, sp, i) for i in range(n)]
    if a.still:
        S.s.render.use_motion_blur = False
        frames = [(T0 + t, cam, 1, 0) for t, cam in [(float(x.split(":")[0].replace("m", "-")), x.split(":")[1]) for x in a.still]]
    for p in range(len(parts)):
        P = np.stack([sample(tr, f[0], dt)[p] for f in frames])
        S.track(parts[p], frames, P[:, :3], P[:, 3:])
    tmp = Path(tempfile.mkdtemp(prefix="dive_"))
    sim_t, last = None, None
    info = []
    for f, (t, cam, sp, i) in enumerate(frames):
        if sim_t is None or t < sim_t or t > sim_t + 0.5:          # new shot: rerun the water from just before the entry
            water.h[:] = 0; water.v[:] = 0
            sim_t = min(t, T0 - 0.1)
        while sim_t < t:
            j = min(int(sim_t / dt), len(tr) - 2)
            if sim_t > T0 - 0.05:
                water.step(dt, tr[j, :, :3], (tr[j + 1, :, 2] - tr[j, :, 2]) / dt)
            sim_t += dt
        water.show(t); spl.show(t - T0); S.cheer(t, 0.25 if t < T0 else 1.6)
        h = cs[min(int(t / dt), len(cs) - 1)]
        if cam == "wide":
            S.aim((1.0, -2.9, 0.75 + 0.35 * max(h[2], 0)), (0.22 + 0.35 * h[0], 0, 0.22 + 0.66 * max(h[2], 0)), 56, 4.0, focus=2.95)
        elif cam == "close":
            S.aim((h[0] + 0.45, -1.25, h[2] + 0.08), (h[0], h[1], h[2]), 62, 3.2)
        elif cam == "pool":
            S.aim((entry[0] + 0.6, -0.95, 0.13), (entry[0] + 0.04, entry[1], 0.08), 48, 5.6)
        else:
            S.aim((h[0] + 0.45, h[1] - 0.8, 0.33), (h[0], h[1], 0.03), 50, 4.0)
        S.s.frame_set(f)
        S.shoot(tmp / f"{f:05d}.jpg")
        info.append(dict(t=t, cam=cam, speed=sp))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.still:
        for f in range(len(frames)):
            shutil.copy(tmp / f"{f:05d}.jpg", f"{out}_{f}.jpg")
    else:
        encode(tmp, out, a.fps)
        out.with_suffix(".json").write_text(json.dumps(dict(meta=meta, fps=a.fps, frames=info, splash=spl.mess)))
    shutil.rmtree(tmp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip"); p.add_argument("out")
    p.add_argument("--w", type=int, default=1280)
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--shots")
    p.add_argument("--still", nargs="*", help="e.g. m0.8:wide 0.1:pool   (seconds relative to entry, m = minus : camera)")
    main(p.parse_args())
