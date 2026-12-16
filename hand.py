"""
The athlete: a LEAP hand (MuJoCo Menagerie) cut loose from its wrist.

athlete() returns an MjSpec with one free-floating hand in an empty world. Every event adds its own equipment to that.

What's different from the Menagerie model:
  - the palm has a free joint. Nothing holds it up any more, and nothing cancels gravity.
  - motors follow the real servo (Dynamixel XC330-M288 at 5 V): 0.95 N m when stalled, fading to nothing at 8.5 rad/s.
    That fade is done with joint damping (torque lost = stall / top speed * speed), which is how a DC motor behaves.
  - simple collision shapes (capsules and boxes) instead of 60 little ones, so thousands of hands fit on the GPU.
  - fingers collide with each other, the palm and the world. A finger's own neighbouring links don't.
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
STALL, TOP_SPEED = 0.95, 8.5
ARMATURE = 0.0012            # spinning rotor seen through the gearbox (my guess, not a datasheet number)
TIP_GRIP = 1.0               # "chalked" fingertips. The bare LEAP tip is 0.5
HAND, WORLD = 1, 2           # collision bits
SOLREF, SOLIMP = [0.006, 1.0], [0.95, 0.99, 0.001, 0.5, 2]

FINGERS = {"if": "index", "mf": "middle", "rf": "ring", "th": "thumb"}
JOINTS = [f"{f}_{j}" for f in ("if", "mf", "rf") for j in ("mcp", "rot", "pip", "dip")] + ["th_cmc", "th_axl", "th_mcp", "th_ipl"]
TIP = {"if": [0, -0.048, 0.0145], "mf": [0, -0.048, 0.0145], "rf": [0, -0.048, 0.0145], "th": [0, -0.045, -0.0145]}

# standing like Thing from the Addams Family: three fingers in front, thumb behind, palm facing the floor
# (thumb angles from dev/find_stance.py: tip behind the palm's middle, level with the other three)
STAND = dict(if_mcp=0.7, if_rot=0.0, if_pip=0.9, if_dip=0.3, mf_mcp=0.7, mf_rot=0.0, mf_pip=0.9, mf_dip=0.3,
             rf_mcp=0.7, rf_rot=0.0, rf_pip=0.9, rf_dip=0.3, th_cmc=1.82, th_axl=-0.04, th_mcp=0.31, th_ipl=-0.7)
STAND_H = 0.147              # palm height in that pose
# arrow: everything straight, for entering the water
ARROW = dict(if_mcp=0.0, if_rot=0.0, if_pip=0.0, if_dip=0.0, mf_mcp=0.0, mf_rot=0.0, mf_pip=0.0, mf_dip=0.0,
             rf_mcp=0.0, rf_rot=0.0, rf_pip=0.0, rf_dip=0.0, th_cmc=0.3, th_axl=0.0, th_mcp=0.0, th_ipl=0.0)


def under(b):
    out = [b]
    for c in b.bodies:
        out += under(c)
    return out


def athlete(timestep=0.002, meshes=True):
    spec = mujoco.MjSpec.from_file(str(HERE / "leap_hand" / "right_hand.xml"))
    spec.modelname = "finger_olympics"
    spec.option.timestep = timestep
    spec.option.impratio = 10
    spec.option.iterations, spec.option.ls_iterations = 8, 16
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    palm = spec.body("palm")
    palm.add_freejoint(name="free")
    for b in under(palm):
        for g in list(b.geoms):
            if "tip" in g.classname.name:                 # keep the white tips, but only to look at
                g.contype = g.conaffinity = 0
                g.density, g.group = 0, 1
            elif g.classname.name != "visual":
                spec.delete(g)
        for j in b.joints:
            if j.type == mujoco.mjtJoint.mjJNT_HINGE:
                j.damping = [STALL / TOP_SPEED, 0, 0]
                j.armature = ARMATURE
                j.frictionloss = 0.005

    T = mujoco.mjtGeom

    def shape(body, name, type_, selfhit, friction=0.6, **k):
        g = spec.body(body).add_geom(name=name, type=type_, group=3, density=0, rgba=[0.2, 0.7, 0.9, 0.4], **k)
        g.contype, g.conaffinity = (HAND, HAND | WORLD) if selfhit else (0, WORLD)
        g.friction = [friction, 0.005, 0.0001]
        g.condim = 3
        g.solref, g.solimp = SOLREF, SOLIMP
        return g

    for a, (p, s) in PALM_BOXES.items():
        shape("palm", f"palm_{a}", T.mjGEOM_BOX, True, 0.4, pos=p, size=s)
    for f in ("if", "mf", "rf"):
        shape(f"{f}_bs", f"{f}_bs_c", T.mjGEOM_BOX, False, 0.4, pos=[-0.018, 0.034, 0.0147], size=[0.022, 0.018, 0.013])
        shape(f"{f}_md", f"{f}_md_c", T.mjGEOM_CAPSULE, True, 0.4, fromto=[0.004, -0.008, 0.0147, 0.006, -0.036, 0.0147], size=[0.0135, 0, 0])
        shape(f"{f}_ds", f"{f}_tip_c", T.mjGEOM_CAPSULE, True, TIP_GRIP, fromto=[0, -0.016, 0.0145, 0, -0.0385, 0.0145], size=[0.0105, 0, 0])
    shape("th_px", "th_px_c", T.mjGEOM_CAPSULE, True, 0.4, fromto=[0, 0.004, -0.0145, 0, 0.034, -0.0145], size=[0.0125, 0, 0])
    shape("th_ds", "th_tip_c", T.mjGEOM_CAPSULE, True, TIP_GRIP, fromto=[0, -0.006, -0.0145, 0, -0.035, -0.0145], size=[0.0115, 0, 0])
    for f in FINGERS:
        spec.body(f"{f}_ds").add_site(name=f"{f}_tip", pos=TIP[f], size=[0.003, 0, 0], group=4)
    spec.add_exclude(bodyname1="palm", bodyname2="th_px")
    for f in ("if", "mf", "rf"):
        spec.add_exclude(bodyname1="palm", bodyname2=f"{f}_md")

    for a in spec.actuators:
        a.forcelimited = True
        a.forcerange = [-STALL, STALL]
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = 4.0, -4.0, -0.01
    return spec


PALM_BOXES = {"main": ([-0.05, -0.035, -0.0115], [0.05, 0.06, 0.023])}


def pose(m, d, joints, pos=(0, 0, 0.2), quat=(1, 0, 0, 0)):
    d.qpos[:3], d.qpos[3:7] = pos, quat
    for k, v in joints.items():
        d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
        d.ctrl[m.actuator(k + "_act").id] = v


def touch(spec, name, geom, other_type, other):
    """a sensor that says how many contacts there are between one geom and something else"""
    s = spec.add_sensor(name=name, type=mujoco.mjtSensor.mjSENS_CONTACT)
    s.objtype, s.objname, s.reftype, s.refname = mujoco.mjtObj.mjOBJ_GEOM, geom, other_type, other
    s.intprm[0], s.intprm[1], s.intprm[2] = 1 << 0, 0, 1
    return s


if __name__ == "__main__":
    spec = mujoco.MjSpec.from_file(str(HERE / "leap_hand" / "right_hand.xml"))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print("mass", m.body_mass.sum())
    for g in range(m.ngeom):
        if m.geom(g).name.endswith("visual") or "tip" in m.geom(g).name or m.geom_bodyid[g] == 1:
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
            cc, hh = m.geom_pos[g] + R @ c, np.abs(R) @ h
            print(f"{m.body(m.geom_bodyid[g]).name:6s} {m.geom(g).name:22s} type {m.geom_type[g]} body-frame lo {np.round((cc-hh)*1000,1)} hi {np.round((cc+hh)*1000,1)}")
    for b in range(1, m.nbody):
        print(m.body(b).name, "world pos mm", np.round(d.xpos[b] * 1000, 1), "axis", [np.round(d.xaxis[j], 2).tolist() for j in range(m.njnt) if m.jnt_bodyid[j] == b])
