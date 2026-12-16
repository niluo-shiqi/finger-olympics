"""
HIGH DIVING. A 1.5 m platform, which to a hand is what 10 m is to a person (about 6 body lengths).

The hand is told which dive to do: which way it faces, which way it spins, and how far.
It must leave the platform by itself, do the rotation and enter the water fingers first, straight and calm.

"Fingers first" means a forward dive is 1/4 turn + whole somersaults, a backward one 3/4 turn + whole somersaults.
The water isn't simulated here. An attempt ends (and gets scored) the moment the first part of the hand reaches z = 0.
Splash, buoyancy and drag are added afterwards, for the video only.
"""
import math

import mujoco
import torch

from env import HandEnv, solid, yawq
from hand import ARROW, JOINTS, STAND_H

H = 1.5                      # platform height (m)
DEG = math.pi / 180
# name: (faces the pool?, rotation in degrees: + = forwards, - = backwards)
DIVES = {
    "forward 1 1/4":  (1, 450),
    "forward 2 1/4":  (1, 810),
    "reverse 3/4":    (1, -270),       # faces the pool but spins backwards, towards the platform. Scary
    "reverse 1 3/4":  (1, -630),
    "back 3/4":       (0, -270),
    "back 1 3/4":     (0, -630),
    "inward 1 1/4":   (0, 450),        # back to the pool, spins forwards
    "inward 2 1/4":   (0, 810),
}
NAMES = list(DIVES)


class Event(HandEnv):
    episode_s = 3.0
    h_bonus = 12.0

    def equipment(self, spec):
        box = mujoco.mjtGeom.mjGEOM_BOX
        solid(spec.worldbody, "platform", box, size=[0.30, 0.16, 0.015], pos=[-0.30, 0, H - 0.015])

    def setup(self):
        self.FACE = self.f([DIVES[k][0] for k in NAMES])
        self.TURN = self.f([DIVES[k][1] * DEG for k in NAMES])
        n, d = self.n, self.device
        z = lambda: torch.zeros(n, device=d)
        self.dive, self.phi, self.best, self.flew, self.top, self.scraped = z().long(), z(), z(), z().bool(), z(), z()
        self.arrow = self.f([ARROW[j] for j in JOINTS])
        self.pool = torch.tensor([0, 1, 2, 3, 3, 3, 4, 5, 6, 7], device=d)      # extra practice for the one it couldn't do
        self.result = {}

    def place(self, mask, k):
        self.dive[mask] = self.pool[torch.randint(len(self.pool), (k,), device=self.device)]
        face = self.FACE[self.dive[mask]]
        yaw = (1 - face) * math.pi + self.u(k, -0.06, 0.06)
        q = self.qpos[mask]
        # toes (or heel) close to the edge. The hand's fingertips are 1.6 cm in front of the palm origin, the thumb 8.5 cm behind
        q[:, 0] = torch.where(face > 0, -0.045, -0.115) + self.u(k, -0.01, 0.01)
        q[:, 1] = torch.where(face > 0, 0.035, -0.035) + self.u(k, -0.01, 0.01)
        q[:, 2] = H + STAND_H + 0.002
        q[:, 3:7] = yawq(yaw)
        self.qpos[mask] = q
        for x in (self.phi, self.best, self.top, self.scraped):
            x[mask] = 0.0
        self.flew[mask] = False

    def senses(self):
        turn = self.TURN[self.dive]
        left = turn - self.phi
        x = self.axis(0)
        return [torch.stack([self.pos[:, 0] * 3, self.pos[:, 1] * 3, self.pos[:, 2] - H, turn / 8, left / 4, torch.sin(left), torch.cos(left),
                             torch.sign(turn), self.FACE[self.dive], self.flew.float(), self.steps * self.dt], -1), x, self.sxpos[:, self.tips, 2] - H]

    def score(self):
        turn = self.TURN[self.dive]
        self.phi = self.phi + self.spin[:, 1] * self.dt                     # somersault angle so far
        low = self.lowest()
        on = self.tip_touch().sum(-1) + self.body_touch().sum(-1) > 0
        off = (low < H - 0.02) | (~on & (low > H + 0.01))
        self.flew = self.flew | (off & ~on & (self.pos[:, 0] > 0))
        scrape = self.body_touch().sum(-1)                                  # only fingertips belong on the platform
        self.scraped += scrape * self.dt
        rise = (self.pos[:, 2] - (H + STAND_H)).clamp(0, 0.4)
        new_top = torch.maximum(self.top, rise)
        # progress towards the commanded rotation. Overshooting loses it again
        prog = 1 - (turn - self.phi).abs() / turn.abs()
        r = 14 * (prog - self.best) * turn.abs() / 8 + self.h_bonus * (new_top - self.top) / 0.1
        self.best, self.top = prog, new_top
        side = self.spin[:, 0] ** 2 + self.spin[:, 2] ** 2
        r = r - 0.004 * side.clamp(max=200) - 0.5 * scrape - 0.04 - 0.3 * (self.steps * self.dt > 1.2) * ~self.flew
        wet = low < 0.0
        down = -self.axis(0)[:, 2]                                          # 1 = fingers point straight down
        tilt = torch.acos(down.clamp(-1, 1))
        rot_ok = torch.exp(-((turn - self.phi) / 0.6) ** 2)
        straight = torch.exp(-((self.q - self.arrow) ** 2).mean(-1) / 0.12)
        calm = torch.exp(-(self.spin ** 2).sum(-1) / 60)
        clean = torch.exp(-(tilt / 0.35) ** 2)
        safe = torch.exp(-4 * self.scraped)
        entry = rot_ok * (6 + 10 * clean + 16 * clean * straight + 8 * clean * calm) * (0.4 + 0.6 * safe)
        r = r + wet * (entry - 2)
        ok = wet & ((turn - self.phi).abs() < 0.5) & (tilt < 0.44) & (self.scraped < 0.03)
        self.result = dict(done=wet, ok=ok, tilt=tilt, phi=self.phi.clone(), spin=self.spin.norm(dim=-1), straight=straight, top=self.top.clone(), scraped=self.scraped.clone(), dive=self.dive.clone())
        dead = wet | (self.steps >= self.max_steps)
        for i, k in enumerate(NAMES):
            self.count(k, ok, dead & (self.dive == i))
        self.count("tilt_deg", tilt / DEG, wet)
        self.count("jump_cm", self.top * 100, wet)
        self.count("turn_frac", self.phi / turn, dead)
        return r, torch.zeros_like(wet), wet, dict(scrape=scrape.mean())
