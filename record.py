"""
Play a trained brain and write down every movement, so Blender can film it later.

    rollout(event, checkpoint, ...)     many worlds at once -> results and joint angles
    save_clip(path, model, qpos, ...)   -> what every visible part of the hand does, 250 times a second
"""
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from hand import HERE
from train import event, load

TAPE_DT = 0.004


@torch.no_grad()
def rollout(name, ckpt, n=256, seconds=3.0, before=None, each=None, seed=1, film=None, noise=0.0, **over):
    """film: how many of the worlds to film (all by default). before(env): set up commands. each(env, step): called after every step."""
    env = event(name)(n, seed=seed)
    for k, v in over.items():
        setattr(env, k, v)
    ag = load(ckpt, env) if isinstance(ckpt, (str, Path)) else ckpt
    env.auto = False
    env.reset_idx(torch.ones(n, dtype=torch.bool, device=env.device))
    if before:
        before(env)
    env.obs = env.observe()
    env.tape_worlds = torch.arange(min(n, film or n), device=env.device)
    env.tape = [env.qpos[env.tape_worlds].cpu().numpy().copy()]
    res, ever = [], torch.zeros(n, device=env.device).bool()
    for s in range(int(seconds / env.dt)):
        a = ag(env.obs)
        if noise:
            a = a + noise * torch.randn_like(a)
        env.step(a)
        res.append({k: v.cpu().numpy().copy() for k, v in env.result.items()})
        if each:
            each(env, s)
    return env, np.stack(env.tape), res                       # tape: [time, world, nq]


def first_done(res, key="done"):
    """for every world: the step at which its attempt ended (-1: never), and the results at that moment"""
    D = np.stack([r[key] for r in res])
    when = np.where(D.any(0), D.argmax(0), -1)
    return when, {k: np.stack([r[k] for r in res])[when, np.arange(D.shape[1])] for k in res[0]}


def visible(m):
    return [g for g in range(m.ngeom) if m.geom_group[g] == 1 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]


def export_meshes(m, path=HERE / "assets" / "hand_meshes.npz"):
    """the hand's parts as MuJoCo sees them (it re-centres the meshes)"""
    out = {}
    for i, g in enumerate(visible(m)):
        k = m.geom_dataid[g]
        v, f = m.mesh_vertadr[k], m.mesh_faceadr[k]
        out[f"v{i}"] = m.mesh_vert[v:v + m.mesh_vertnum[k]]
        out[f"f{i}"] = m.mesh_face[f:f + m.mesh_facenum[k]]
    names = [m.mesh(m.geom_dataid[g]).name for g in visible(m)]
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, names=np.array(names), **out)


def poses(m, qpos):
    """[T, nq] -> [T, parts, 7] world position + quaternion of every visible part"""
    d, vis = mujoco.MjData(m), visible(m)
    out = np.zeros((len(qpos), len(vis), 7), np.float32)
    q = np.zeros(4)
    for t, x in enumerate(qpos):
        d.qpos[:] = x
        mujoco.mj_kinematics(m, d)
        for i, g in enumerate(vis):
            mujoco.mju_mat2Quat(q, d.geom_xmat[g])
            out[t, i, :3], out[t, i, 3:] = d.geom_xpos[g], q
    for t in range(1, len(out)):                               # q and -q are the same rotation: keep the sign steady
        out[t, :, 3:] *= np.where((out[t, :, 3:] * out[t - 1, :, 3:]).sum(-1, keepdims=True) < 0, -1, 1)
    return out


def save_clip(path, hands, meta, **props):
    """hands: [T, number of hands, parts, 7]"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, hands=hands.astype(np.float32), dt=TAPE_DT, meta=json.dumps(meta), **props)
    print("saved", path, hands.shape)


def water_ending(m, q0, v0, seconds=2.9):
    """FAKE WATER, video only: carry on from the moment of entry in plain MuJoCo, with made-up buoyancy and drag.
    The brain is switched off. The hand follows a small script: stay straight, then float up and give a thumbs-up."""
    from hand import ARROW, JOINTS
    thumbs_up = dict(if_mcp=1.9, if_rot=0, if_pip=1.7, if_dip=1.3, mf_mcp=1.9, mf_rot=0, mf_pip=1.7, mf_dip=1.3,
                     rf_mcp=1.9, rf_rot=0, rf_pip=1.7, rf_dip=1.3, th_cmc=0.0, th_axl=0.0, th_mcp=-0.2, th_ipl=-0.3)
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = q0, v0
    act = [m.actuator(j + "_act").id for j in JOINTS]
    start = np.array([q0[m.jnt_qposadr[m.joint(j).id]] for j in JOINTS])
    area = {b: 0.009 if m.body(b).name == "palm" else 0.0016 for b in range(1, 18)}
    out = []
    for s in range(int(seconds / m.opt.timestep)):
        t = s * m.opt.timestep
        goal = ARROW if t < 0.7 else thumbs_up
        tgt = np.array([goal[j] for j in JOINTS])
        d.ctrl[act] = start + (tgt - start) * min(1, t / 0.25) if t < 0.7 else np.array([ARROW[j] for j in JOINTS]) + (tgt - np.array([ARROW[j] for j in JOINTS])) * min(1, (t - 0.7) / 0.5)
        d.xfrc_applied[:] = 0
        for b, A in area.items():
            if m.body(b).name == "world":
                continue
            half = 0.03 if m.body(b).name == "palm" else 0.015
            wet = np.clip((half - d.xipos[b, 2]) / (2 * half), 0, 1)
            v = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
            sp = np.linalg.norm(v[3:])
            d.xfrc_applied[b, :3] = wet * (1.25 * m.body_mass[b] * 9.81 * np.array([0, 0, 1]) - 500 * 0.22 * A * sp * v[3:] - 2.2 * m.body_mass[b] * v[3:])
            d.xfrc_applied[b, 3:] = -wet * 4e-4 * (30 if b == 1 else 1) * v[:3] * (1 + np.linalg.norm(v[:3]) * 0.1)
            if b == 1 and t > 0.7:                             # and gently turn the thumb side up (also made up)
                d.xfrc_applied[b, 3:] += wet * 0.06 * np.cross(d.xmat[1].reshape(3, 3)[:, 1], [0, 0, 1])
        mujoco.mj_step(m, d)
        if s % 2 == 1:
            out.append(d.qpos.copy())
    return np.array(out)
