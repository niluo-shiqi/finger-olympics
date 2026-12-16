"""
WEIGHTLIFTING (the squat). The hand starts crouched under a barbell that lies in a small saddle strapped to its back.
Stand up, keep the bar level, hold it for 1.5 seconds.

The barbell is a real loose object: it can roll, tip and fall off. Every world gets its own weight, from 200 g to 25 kg
(the hand weighs 750 g), so afterwards we can ask: what's its personal best?
"""
import math

import mujoco
import torch

from env import HandEnv, solid
from hand import HAND, JOINTS, WORLD

START_H, GOAL_H, HOLD = 0.115, 0.150, 1.5          # palm height: crouched, standing (m); seconds
BAR_X, BAR_Y = -0.034, -0.035                      # where the saddle sits on the palm
SADDLE_Z = 0.0115 + 0.0045
CROUCH = dict(if_mcp=0.11, if_rot=0.0, if_pip=1.31, if_dip=0.66,
              mf_mcp=0.11, mf_rot=0.0, mf_pip=1.31, mf_dip=0.66,
              rf_mcp=0.11, rf_rot=0.0, rf_pip=1.31, rf_dip=0.66,
              th_cmc=2.09, th_axl=0.54, th_mcp=-0.22, th_ipl=-1.34)          # from dev/find_crouch*.py


class Event(HandEnv):
    episode_s = 4.5
    nconmax, njmax = 32, 150
    wmin, wmax = 0.2, 25.0

    def equipment(self, spec):
        G = mujoco.mjtGeom
        f = solid(spec.worldbody, "floor", G.mjGEOM_PLANE, size=[0, 0, 0.1], rgba=(0.45, 0.3, 0.2, 1))
        f.conaffinity = HAND | 4
        for i, (x, y) in enumerate([(x, y) for x in (-0.0095, 0.0095) for y in (-0.05, 0.05)]):     # the saddle: four little pegs
            p = spec.body("palm").add_geom(name=f"peg{i}", type=G.mjGEOM_BOX, size=[0.003, 0.008, 0.008], pos=[BAR_X + x, BAR_Y + y, 0.0115 + 0.007], mass=0.0005, rgba=[0.8, 0.1, 0.1, 1])
            p.contype, p.conaffinity, p.friction = 0, WORLD, [0.5, 0.005, 0.0001]
        b = spec.worldbody.add_body(name="barbell", pos=[0, 0, 0.5])
        b.add_freejoint(name="barbell")
        solid(b, "bar", G.mjGEOM_CAPSULE, 0.5, (0.8, 0.8, 0.82, 1), fromto=[0, -0.20, 0, 0, 0.20, 0], size=[0.0045, 0, 0], mass=0.1)
        for s in (-1, 1):
            g = solid(b, f"plate{'lr'[s > 0]}", G.mjGEOM_CYLINDER, 0.8, (0.8, 0.1, 0.1, 1), fromto=[0, 0.150 * s, 0, 0, 0.175 * s, 0], size=[0.04, 0, 0], mass=0.45)
            g.contype, g.conaffinity = 4, 0

    def weights(self):
        return torch.linspace(self.wmin, self.wmax, self.n, device=self.device)[torch.randperm(self.n, device=self.device)]

    def setup(self):
        self.kg = self.weights()
        self.load_bar()
        n, d = self.n, self.device
        self.held, self.besth = torch.zeros(n, device=d), torch.zeros(n, device=d)
        j = self.m.joint("barbell").id
        self.bq, self.bv = int(self.m.jnt_qposadr[j]), int(self.m.jnt_dofadr[j])
        self.crouch = self.f([CROUCH[k] for k in JOINTS])

    def load_bar(self):
        """a different barbell for every world: MuJoCo Warp lets model numbers differ per world"""
        b, kg = self.m.body("barbell").id, self.kg.cpu().numpy()
        dof = int(self.m.jnt_dofadr[self.m.joint("barbell").id])
        w = lambda x: kg.reshape((-1,) + (1,) * (x.ndim - 1))
        for k in ("body_mass", "body_subtreemass", "body_inertia"):
            self.vary(k, slice(b, b + 1), lambda x: x * w(x))
        self.vary("body_invweight0", slice(b, b + 1), lambda x: x / w(x))
        self.vary("dof_invweight0", slice(dof, dof + 6), lambda x: x / w(x))
        self.rerecord()

    def place(self, mask, k):
        q = self.qpos[mask]
        q[:, self.qa] = self.crouch + self.u((k, 16), -0.03, 0.03)
        q[:, 0:2] = 0.0
        q[:, 2] = START_H + 0.002
        q[:, 3], q[:, 4:7] = 1.0, 0.0
        b = self.bq
        q[:, b], q[:, b + 1], q[:, b + 2] = BAR_X, BAR_Y + self.u(k, -0.004, 0.004), START_H + 0.002 + SADDLE_Z + 0.0005
        q[:, b + 3], q[:, b + 4:b + 7] = 1.0, 0.0
        self.qpos[mask] = q
        self.held[mask] = self.besth[mask] = 0.0

    def senses(self):
        from env import qinv, qrot
        b = self.bq
        e = torch.zeros(self.n, 3, device=self.device); e[:, 1] = 1
        bar = qrot(self.qpos[:, b + 3:b + 7], e)
        rel = qrot(qinv(self.quat), self.qpos[:, b:b + 3] - self.pos) - self.f([BAR_X, BAR_Y, SADDLE_Z])
        return [rel * 20, qrot(qinv(self.quat), bar), self.qvel[:, self.bv:self.bv + 6] * 0.3,
                torch.stack([self.kg / 4, (self.pos[:, 2] - GOAL_H) * 20, self.held], -1), self.pos[:, :2] * 10]

    def score(self):
        from env import qrot
        b = self.bq
        e = torch.zeros(self.n, 3, device=self.device); e[:, 1] = 1
        bar = qrot(self.qpos[:, b + 3:b + 7], e)
        h, up = self.pos[:, 2], self.axis(2)[:, 2]
        bz = self.qpos[:, b + 2]
        rel = self.qpos[:, b:b + 3] - self.pos
        lost = (rel[:, :2] - self.f([BAR_X, BAR_Y])).norm(dim=-1) > 0.05
        high = (h > GOAL_H) & (bz > GOAL_H + 0.008) & (bar[:, 2].abs() < 0.2) & ~lost
        self.held = torch.where(high, self.held + self.dt, 0.0)
        newb = torch.maximum(self.besth, (h - START_H).clamp(0, 0.04))
        r = 100 * (newb - self.besth) / 0.04 * 0.15 + 1.5 * ((h - 0.08) / 0.07).clamp(0, 1) + 2.0 * high - 1.0 * bar[:, 2].abs() - 0.5 * (1 - up) \
            - 0.03 * self.spin.pow(2).sum(-1).clamp(max=30) - 2 * (self.pos[:, :2]).norm(dim=-1)
        self.besth = newb
        flat = (h < 0.045) | lost | (up < 0.5) | (self.body_touch().sum(-1) > 0)
        done = self.held >= HOLD
        r = r - 5 * flat + done * (150 + 3.6 * (self.max_steps - self.steps))     # finishing must pay more than standing around
        end = flat | done | (self.steps >= self.max_steps)
        self.result = dict(done=end, ok=done, flat=flat, kg=self.kg.clone(), h=h.clone(), held=self.held.clone(), lost=lost)
        for a, z in ((0, 5), (5, 8), (8, 10), (10, 12), (12, 14), (14, 17), (17, 20), (20, 25)):
            self.count(f"{a}-{z}kg", done, end & (self.kg >= a) & (self.kg < z))
        return r, flat, done, dict(height=h.mean())
