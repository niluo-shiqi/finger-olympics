"""
The film studio (Blender / Cycles). Runs in env_blender, knows nothing about physics: it just poses meshes and takes pictures.
Everything on set is built here from scratch, except the hand itself (see ASSETS.md).
"""
import json
import math
import subprocess
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = Path(__file__).parent


class Studio:
    def __init__(self, size=(1280, 720), samples=40, fps=30):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s = self.s = bpy.context.scene
        s.render.engine = "CYCLES"
        pr = bpy.context.preferences.addons["cycles"].preferences
        pr.compute_device_type = "OPTIX"
        pr.get_devices()
        for d in pr.devices:
            d.use = d.type == "OPTIX"
        s.cycles.device = "GPU"
        s.cycles.samples, s.cycles.use_denoising, s.cycles.denoiser = samples, True, "OPTIX"
        s.cycles.use_adaptive_sampling, s.cycles.adaptive_threshold = True, 0.03
        s.cycles.max_bounces, s.cycles.transparent_max_bounces, s.cycles.caustics_refractive, s.cycles.caustics_reflective = 8, 12, False, False
        s.render.use_persistent_data = True
        s.render.resolution_x, s.render.resolution_y, s.render.fps = *size, fps
        s.render.image_settings.file_format = "JPEG"
        s.render.image_settings.quality = 95
        s.view_settings.view_transform = "AgX"
        s.view_settings.look = "AgX - High Contrast"
        s.view_settings.exposure = -0.1
        s.render.use_motion_blur, s.render.motion_blur_shutter = True, 0.35
        self.fps, self.mats, self.fans, self.crowd_parts = fps, {}, [], []
        w = bpy.data.worlds.new("w")
        s.world = w
        w.use_nodes = True
        self.sky = w.node_tree.nodes["Background"]
        self.sky.inputs[0].default_value, self.sky.inputs[1].default_value = (0.55, 0.72, 0.95, 1), 0.5
        cam = bpy.data.cameras.new("cam")
        self.cam = bpy.data.objects.new("cam", cam)
        s.collection.objects.link(self.cam)
        s.camera = self.cam
        cam.dof.use_dof = True

    # ---- materials and shapes
    def mat(self, name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, emit=0.0, coat=0.0, sss=0.0):
        if name in self.mats:
            return self.mats[name]
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Subsurface Weight"].default_value = sss
        if sss:
            b.inputs["Subsurface Radius"].default_value = (0.01, 0.004, 0.002)
        if emit:
            b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (*color, 1), emit
        self.mats[name] = m
        return m

    def tiles(self, name, a, b, scale=20, rough=0.15):
        m = self.mat(name, a, rough)
        nt = m.node_tree
        br = nt.nodes.new("ShaderNodeTexBrick")
        br.offset, br.inputs["Scale"].default_value, br.inputs["Mortar Size"].default_value = 0.0, scale, 0.012
        br.inputs["Brick Width"].default_value = br.inputs["Row Height"].default_value = 0.5
        br.inputs["Color1"].default_value, br.inputs["Color2"].default_value, br.inputs["Mortar"].default_value = (*a, 1), (*[min(1, x * 1.12) for x in a], 1), (*b, 1)
        uv = nt.nodes.new("ShaderNodeUVMap")
        nt.links.new(uv.outputs[0], br.inputs["Vector"])
        nt.links.new(br.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        return m

    def mesh(self, name, verts, faces, mat=None, smooth=True, angle=35):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
        me.update()
        if smooth:
            me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
            me.set_sharp_from_angle(angle=math.radians(angle))
        o = bpy.data.objects.new(name, me)
        self.s.collection.objects.link(o)
        if mat:
            me.materials.append(mat)
        return o

    def box(self, name, size, pos, mat, bevel=0.0, uv=1.0, inward=False):
        """size: full lengths. uv = metres per texture unit"""
        x, y, z = [s / 2 for s in size]
        V = [(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        if inward:
            F = [f[::-1] for f in F[:-1]]                      # no lid
        o = self.mesh(name, V, F, mat, smooth=False)
        lay = o.data.uv_layers.new(name="UVMap")
        for p in o.data.polygons:
            ax = [i for i in range(3) if abs(p.normal[i]) < 0.5]
            for li in p.loop_indices:
                c = o.data.vertices[o.data.loops[li].vertex_index].co
                lay.data[li].uv = (c[ax[0]] / uv, c[ax[1]] / uv)
        o.location = pos
        if bevel:
            b = o.modifiers.new("b", "BEVEL")
            b.width, b.segments = bevel, 3
        return o

    def cyl(self, name, r, h, pos, mat, axis="Z", n=32):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=n, radius1=r, radius2=r, depth=h)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=math.radians(40))
        o = bpy.data.objects.new(name, me)
        self.s.collection.objects.link(o)
        me.materials.append(mat)
        o.location = pos
        o.rotation_euler = {"Z": (0, 0, 0), "X": (0, math.pi / 2, 0), "Y": (math.pi / 2, 0, 0)}[axis]
        return o

    def text(self, s, pos, size, mat, rot=(math.pi / 2, 0, 0), extrude=0.002, parent=None):
        c = bpy.data.curves.new("t", "FONT")
        c.body, c.size, c.align_x, c.align_y, c.extrude = s, size, "CENTER", "CENTER", extrude
        f = Path("C:/Windows/Fonts/ariblk.ttf")
        if f.exists():
            c.font = bpy.data.fonts.load(str(f), check_existing=True)
        o = bpy.data.objects.new("t", c)
        self.s.collection.objects.link(o)
        c.materials.append(mat)
        o.location, o.rotation_euler, o.parent = pos, rot, parent
        return o

    def lamp(self, pos, target, power, size=1.0, color=(1, 1, 1)):
        l = bpy.data.lights.new("l", "AREA")
        l.energy, l.size, l.color = power, size, color
        o = bpy.data.objects.new("l", l)
        self.s.collection.objects.link(o)
        o.location = pos
        o.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        return o

    def sun(self, direction, power, angle=3.0, color=(1, 0.96, 0.9)):
        l = bpy.data.lights.new("sun", "SUN")
        l.energy, l.angle, l.color = power, math.radians(angle), color
        o = bpy.data.objects.new("sun", l)
        self.s.collection.objects.link(o)
        o.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()

    # ---- the cast
    def hand(self, tip=(0.9, 0.2, 0.15), body=(0.035, 0.037, 0.042), number=None, name="h"):
        D = np.load(HERE / "assets" / "hand_meshes.npz")
        b = self.mat(f"body{body}", body, 0.38, 0.15, coat=0.25)
        motor = self.mat("motor", (0.012, 0.012, 0.014), 0.3)
        t = self.mat(f"tip{tip}", tip, 0.45, sss=0.15)
        parts = []
        for i, nm in enumerate(D["names"]):
            mt = t if "tip" in nm else b
            o = self.mesh(f"{name}_{i}_{nm}", D[f"v{i}"], D[f"f{i}"], mt)
            o.rotation_mode = "QUATERNION"
            parts.append(o)
        if number:
            palm = parts[0]
            v = D["v0"]
            hi = v.max(0)
            # find which way is 'back of the hand' from the first pose later: number sits on a little bib
            self.bib = (palm, number)
        return parts

    def track(self, obj, times, pos=None, quat=None):
        """keyframes: one per video frame, so motion blur works"""
        if quat is not None:
            obj.rotation_mode = "QUATERNION"
        for f, _ in enumerate(times):
            if pos is not None:
                obj.location = pos[f]
                obj.keyframe_insert("location", frame=f)
            if quat is not None:
                obj.rotation_quaternion = quat[f]
                obj.keyframe_insert("rotation_quaternion", frame=f)

    def finger_fan(self, pos, scale, color, rng, look=(0, 0, 0)):
        """one spectator: a finger with eyes. Only noted down here; crowd() turns them all into a few big meshes (much faster to film)"""
        d = Vector(look) - Vector(pos)
        yaw = math.atan2(d.y, d.x) + rng.uniform(-0.25, 0.25)
        parts = [("finger", color, (0, 0, 0), (1, 1, 1))]
        for s in (-1, 1):
            parts.append(("ball", "eyewhite", (0.82, 0.38 * s, 2.0), (0.28, 0.3, 0.34)))
            parts.append(("ball", "pupil", (1.06, 0.38 * s + rng.uniform(-.06, .06), 2.0 + rng.uniform(-.08, .08)), (0.09, 0.14, 0.16)))
        self.fans.append(dict(pos=np.array(pos, float), yaw=yaw, parts=parts, scale=scale, phase=rng.uniform(0, 6.28), speed=rng.uniform(5, 9)))

    def crowd(self):
        def ball(u, v):
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1)
            bmesh.ops.triangulate(bm, faces=bm.faces)
            return np.array([x.co for x in bm.verts]), np.array([[x.index for x in f.verts] for f in bm.faces])
        fv, ff = ball(20, 14)
        fv[:, 2] = np.where(np.abs(fv[:, 2]) > 1e-6, fv[:, 2] + np.where(fv[:, 2] > 0, 2.2, 0), 0)       # stretch a ball into a finger
        shapes = dict(finger=(fv, ff), ball=ball(12, 8))
        groups = {}
        for i, f in enumerate(self.fans):
            c, s = math.cos(f["yaw"]), math.sin(f["yaw"])
            for shape, mat, loc, sc in f["parts"]:
                v, fc = shapes[shape]
                v = v * sc + loc
                v = np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], -1) * f["scale"] + f["pos"]
                g = groups.setdefault(mat, [[], [], [], 0])
                g[0].append(v); g[1].append(fc + g[3]); g[2].append(np.full(len(v), i)); g[3] += len(v)
        self.crowd_parts = []
        for mat, (V, F, I, _) in groups.items():
            m = {"eyewhite": lambda: self.mat("eyewhite", (0.95, 0.95, 0.95), 0.15), "pupil": lambda: self.mat("pupil", (0.01, 0.01, 0.01), 0.1)}.get(mat, lambda: self.mat(f"skin{mat}", mat, 0.5, sss=0.2))()
            V = np.concatenate(V)
            o = self.mesh("crowd", V, np.concatenate(F), m, True, 180)
            o.cycles.use_motion_blur = False
            self.crowd_parts.append((o, V, np.concatenate(I)))

    SKINS = [(0.75, 0.45, 0.3), (0.5, 0.26, 0.15), (0.85, 0.6, 0.45), (0.25, 0.12, 0.07), (0.62, 0.36, 0.22), (0.9, 0.68, 0.55)]

    def stands(self, x0, x1, y, z, rows, n, look, seed=0, scale=0.022, step=(0.1, 0.075), side=1):
        """bleachers along x, going up and away in y (side = +1 or -1)"""
        rng = np.random.default_rng(seed)
        wood = self.mat("bench", (0.10, 0.14, 0.26), 0.6)
        for r in range(rows):
            yy, zz = y + side * r * step[0], z + r * step[1]
            self.box(f"step{side}{r}", (x1 - x0 + 0.1, step[0], step[1] + 0.02), ((x0 + x1) / 2, yy, zz - step[1] / 2), wood)
            for i in range(n):
                if rng.random() < 0.1:
                    continue
                x = x0 + (i + 0.5 + rng.uniform(-0.2, 0.2) + 0.5 * (r % 2)) * (x1 - x0) / n
                self.finger_fan((x, yy, zz + 0.02), scale * rng.uniform(0.85, 1.15), self.SKINS[rng.integers(6)], rng, look)

    def cheer(self, t, level=0.3):
        if not self.fans:
            return
        if not self.crowd_parts:
            self.crowd()
        z = np.array([f["scale"] * level * max(0, math.sin(f["speed"] * t * (0.6 + level) + f["phase"])) for f in self.fans])
        for o, V, i in self.crowd_parts:
            W = V.copy(); W[:, 2] += z[i]
            o.data.vertices.foreach_set("co", W.astype(np.float32).ravel())
            o.data.update()

    # ---- the camera
    def aim(self, pos, target, lens=50, fstop=4.0, focus=None, roll=0.0):
        c = self.cam
        c.location = pos
        q = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y")
        c.rotation_mode = "QUATERNION"
        c.rotation_quaternion = q @ Quaternion((0, 0, 1), roll)
        c.data.lens = lens
        c.data.clip_start = 0.005
        c.data.dof.focus_distance = focus or (Vector(target) - Vector(pos)).length
        c.data.dof.aperture_fstop = fstop

    def shoot(self, path):
        self.s.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


def sample(track, t, dt):
    """poses at time t, in between the recorded pictures. track: [T, ..., 7] or [T, ...]"""
    x = np.clip(t / dt, 0, len(track) - 1.001)
    i, f = int(x), x - int(x)
    out = track[i] * (1 - f) + track[i + 1] * f
    if track.shape[-1] == 7:
        out[..., 3:] /= np.linalg.norm(out[..., 3:], axis=-1, keepdims=True)
    return out


def encode(folder, out, fps):
    import imageio_ffmpeg
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{folder}/%05d.jpg",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)], check=True)
