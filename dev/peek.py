"""Fast look at what a brain does: a strip of pictures.   dev/peek.py <event> <checkpoint> <out.png> [seconds] [frames] [world] [start]"""
import sys; sys.path.insert(0, ".")
import mujoco, numpy as np
from PIL import Image, ImageDraw
from record import rollout
from train import event
ev, ck, out = sys.argv[1:4]
secs, n, w, t0 = [float(x) for x in (sys.argv[4:] + ["3", "16", "0", "0"][len(sys.argv) - 4:])]
n, w = int(n), int(w)
env, tape, res = rollout(ev, ck, 64, secs, film=w + 1)
m = event(ev).model(); d = mujoco.MjData(m)
m.vis.headlight.ambient[:] = .45; m.vis.headlight.diffuse[:] = .6
if hasattr(env, "tall"):
    b = m.body("hurdle0").id; m.body_pos[b:b + 5, 2] -= .05 - env.tall[w].item(); print("hurdle height", env.tall[w].item())
r = mujoco.Renderer(m, 300, 400); c = mujoco.MjvCamera(); ims = []
for i in np.linspace(int(t0 / .004), len(tape) - 1, n).astype(int):
    d.qpos[:] = tape[i, w]; mujoco.mj_forward(m, d)
    c.lookat[:] = [d.qpos[0], 0, max(.1, d.qpos[2] * (.6 if ev == "trampoline" else 1))]; c.azimuth, c.elevation, c.distance = 110, -12, .75
    r.update_scene(d, c); im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((5, 5), f"{i * .004:.2f}s", fill="yellow"); ims.append(np.array(im))
k = 4 if n % 4 == 0 else n
Image.fromarray(np.vstack([np.hstack(ims[j:j + k]) for j in range(0, n, k)])).save(out)
