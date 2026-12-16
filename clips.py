"""
Turn trained brains into clips for Blender (clips/*.npz).     env_sim/Scripts/python clips.py dive runs/dive1/last.pt
Which attempt gets filmed is said out loud in the clip's meta: "picked" = random landed attempt, worst, best...
"""
import argparse
import json
import math

import numpy as np
import torch

from record import export_meshes, first_done, poses, rollout, save_clip, water_ending

rng = np.random.default_rng(0)


def dive(ckpt, out, which=None, pick="random", n=512, seed=1, noise=0.0):
    """one clip per dive. pick: 'random' (a random attempt, landed or not), 'landed' (random successful one), 'worst' (flattest entry)"""
    import events.dive as E
    m = E.Event.model()
    export_meshes(m)
    each = n // len(E.NAMES)
    V = []
    def before(env):
        env.dive[:] = torch.arange(n, device=env.device) // each % len(E.NAMES)
        mask = torch.ones(n, dtype=torch.bool, device=env.device)
        # place() picked random dives: put everybody on the platform again, facing the right way for theirs
        pool = env.dive.clone()
        env.pool = pool
        real = torch.randint
        torch.randint = lambda hi, size, device=None: torch.arange(n, device=device)
        env.place(mask, n)
        torch.randint = real
    env, tape, res = rollout("dive", ckpt, n, 3.0, before, lambda e, s: V.append(e.qvel.cpu().numpy().copy()), seed, noise=noise)
    when, R = first_done(res)
    table = {}
    for i, nm in enumerate(E.NAMES):
        w = np.where((R["dive"] == i))[0]
        table[nm] = float((R["ok"][w] & (when[w] >= 0)).mean())
        if which and nm not in which:
            continue
        c = w[when[w] > 0]
        good = c[R["ok"][c]]
        if len(c) == 0:
            print(nm, "never entered the water"); continue
        if pick == "landed" and len(good): k = good[0]
        elif pick == "worst": k = c[np.argmax(R["tilt"][c])]
        else: k = c[0]
        s = int(when[k])
        end = water_ending(m, tape[s * 5, k], V[s - 1][k])
        q = np.concatenate([tape[:s * 5 + 1, k], end])
        meta = dict(event="dive", dive=nm, entry_t=s * 0.02, landed=bool(R["ok"][k]), picked=pick, success_rate=table[nm], tilt_deg=float(np.degrees(R["tilt"][k])),
                    turn_deg=float(np.degrees(R["phi"][k])), target_deg=float(E.DIVES[nm][1]), spin=float(R["spin"][k]), straight=float(R["straight"][k]),
                    degree_of_difficulty=round(1.2 + abs(E.DIVES[nm][1]) / 450 + (0.3 if nm.startswith(("reverse", "inward")) else 0), 1), jump_cm=float(R["top"][k] * 100), scraped_s=float(R["scraped"][k]), entry_speed=float(-V[s - 1][k][2]), x=float(tape[s * 5, k, 0]), brain=str(ckpt))
        print(json.dumps(meta))
        save_clip(f"{out}_{nm.replace(' ', '_').replace('/', '-')}.npz", poses(m, q)[:, None], meta)
    print("success rates:", json.dumps({k: round(v, 3) for k, v in table.items()}))


def lift(ckpt, out, which=None, pick="landed", n=256, seed=1, noise=0.0):
    """which: weights in kg. Prints how often each weight class gets lifted (that's the personal best table)"""
    import events.lift as E
    m = E.Event.model()
    top = E.Event.wmax
    old = E.Event.weights
    E.Event.weights = lambda self: torch.arange(self.n, device=self.device) / self.n * (top - 0.2) + 0.2
    tab = np.zeros(int(top)); cnt = np.zeros(int(top))
    runs = []
    env, tape, res = rollout("lift", ckpt, 2048, 4.4, seed=seed, film=1)
    when, R = first_done(res)
    for k in range(2048):
        b = min(int(R["kg"][k]), int(top) - 1); cnt[b] += 1; tab[b] += bool(R["ok"][k]) and when[k] >= 0
    rate = tab / cnt
    print("lifted, by weight:", {f"{i}-{i+1}kg": round(float(x), 2) for i, x in enumerate(rate)})
    for kg in [float(x) for x in which or [2]]:
        E.Event.weights = lambda self: torch.full((self.n,), kg, device=self.device)
        env, tape, res = rollout("lift", ckpt, 64, 5.5, seed=seed + 1)
        when, R = first_done(res)
        ok = R["ok"] & (when >= 0)
        c = np.where(ok if pick == "landed" else ~ok)[0]
        k = int(c[0]) if len(c) else 0
        heights = [float(r["h"][k]) for r in res]
        s = int(when[k]) if when[k] >= 0 else len(res) - 1
        b = env.bq
        q = tape[:, k]
        meta = dict(event="lift", kg=kg, body_weights=round(kg / 0.75, 1), lifted=bool(ok[k]), finished_t=round((s + 1) * 0.02, 2), held_s=round(float(max(r["held"][k] for r in res[:s + 1])), 2), max_palm_height_mm=round(1000 * max(heights[:s + 1])),
                    needed_palm_height_mm=E.GOAL_H * 1000, start_palm_height_mm=E.START_H * 1000, picked=pick, success_rate=float(ok.mean()), brain=str(ckpt), cheer_t=(s + 1) * 0.02 if ok[k] else 1e9,
                    degree_of_difficulty=round(1 + min(kg, 25) / 10, 1))
        print(json.dumps(meta))
        save_clip(f"{out}_{kg:g}kg.npz", poses(m, q)[:, None], meta, bar=q[:, b:b + 7], palm=q[:, :7])


def trampoline(ckpt, out, which=None, pick="best", n=256, seed=1, noise=0.0):
    """which: the routine, e.g. "straight jump" "back somersault" ... The next move is called after each good landing."""
    import events.trampoline as E
    m = E.Event.model()
    plan = which or ["straight jump", "straight jump", "back somersault", "straight jump", "front somersault", "back somersault", "back somersault", "front somersault"]
    ids = torch.tensor([E.NAMES.index(x) for x in plan] + [0] * 99, device="cuda")
    step = torch.zeros(n, dtype=torch.long, device="cuda")
    log = [[] for _ in range(n)]

    def before(env):
        env.move[:] = ids[0]

    def each(env, s):
        land, good = env.result["land"], env.result["good"]
        for k in land.nonzero()[:, 0].tolist():
            log[k].append(dict(t=round((s + 1) * 0.02, 2), move=E.NAMES[int(env.result["move"][k])], landed=bool(good[k]), height_cm=round(float(env.result["top"][k]) * 100, 1)))
        step.add_(good.long())
        env.move[:] = ids[step]
        tgt = env.T[env.move]
        env.prog = torch.where(land, torch.where(tgt.abs() > 0.1, 1 - (tgt - env.phi).abs() / tgt.abs().clamp(min=0.1), 1 - env.phi.abs() / 3), env.prog)
    env, tape, res = rollout("trampoline", ckpt, n, 12.0, before, each, seed)
    fell = np.stack([r["fell"] for r in res])
    tf = np.where(fell.any(0), fell.argmax(0), len(res))
    done = np.array([sum(x["landed"] for x in log[k] if x["t"] <= tf[k] * 0.02 + 0.02) for k in range(n)])
    full = (done >= len(plan))
    print(f"finished the whole routine: {full.mean():.1%}; moves landed on average {done.mean():.1f}; still on after 12 s: {(tf == len(res)).mean():.1%}")
    c = np.where(full)[0]
    if pick == "fail":
        bad = np.where(~full & (tf < len(res)))[0]                       # fell off before finishing; take the one that got furthest
        if not len(bad):
            raise SystemExit("nobody failed, nothing to save")
        k = int(bad[np.argsort(-done[bad])[0]])
    else:
        k = int(c[0]) if len(c) else int(done.argmax())
    moves = [x for x in log[k] if x["t"] <= tf[k] * 0.02 + 0.02]
    if full[k]:
        i = [j for j, x in enumerate(moves) if x["landed"]][len(plan) - 1]
        moves = moves[:i + 1]
        tend = moves[-1]["t"] + 1.0
    else:
        tend = min(12.0, tf[k] * 0.02 + 1.6)
    som = sum(abs(E.MOVES[x["move"]]) for x in moves if x["landed"])
    meta = dict(event="trampoline", routine=plan, finished_routine=bool(full[k]), fell_at_s=None if tf[k] == len(res) or full[k] else round(tf[k] * 0.02, 2), bounces=moves, somersaults=som,
                picked=pick, success_rate=float(full.mean()), brain=str(ckpt), cheer_t=tend - 1.0 if full[k] else 1e9, degree_of_difficulty=round(1 + 0.2 * som, 1))
    print(json.dumps(meta))
    q = tape[:int(tend / 0.004), k]
    save_clip(f"{out}_{pick}.npz", poses(m, q)[:, None], meta, bed=q[:, env.bq])


def hurdles(ckpt, out, which=None, pick="landed", n=64, seed=1, noise=0.0):
    """which: lanes as name=checkpoint=height_cm. Every lane is simulated on its own and they're put side by side for the film"""
    import events.hurdles as E
    from train import Agent
    m = E.Event.model()
    lanes = [x.split("=") for x in which] if which else [["Champion", ckpt, "5"]]
    H, A, info, clacks = [], [], [], []
    for name, ck, cm in lanes:
        E.Event.heights = (float(cm) / 100,) * 2
        env = E.Event(2)
        c = torch.load(ck, map_location="cuda", weights_only=True)["agent"]
        ag = Agent(c["on.mean"].shape[0]).cuda(); ag.load_state_dict(c)
        brain = ag if c["on.mean"].shape[0] == env.nobs else (lambda o, ag=ag: ag(torch.cat([o[:, :75], o[:, 76:]], -1)))      # older brains never knew the hurdle height
        del env
        env, tape, res = rollout("hurdles", brain, n, 7.9, seed=seed)
        when, R = first_done(res)
        ok = R["ok"] & (when >= 0)
        print(f"{name}: finished {ok.mean():.0%}, time {R['t'][ok].mean() if ok.any() else float('nan'):.2f} s, hurdles knocked {R['down'][ok].mean() if ok.any() else float('nan'):.2f} of 5 (clean: {(R['down'][ok] == 0).mean() if ok.any() else 0:.0%})")
        k = int(np.argsort(np.abs(R["t"] - np.median(R["t"][ok])) + 99 * ~ok)[0]) if ok.any() else 0             # the run with the median time
        s = int(when[k]) if when[k] >= 0 else len(res) - 1
        info.append(dict(name=name, finished=bool(ok[k]), time_s=round(float(R["t"][k]), 2) if ok[k] else None, knocked=int(res[s]["down"][k]), distance_m=round(float(max(r["x"][k] for r in res[:s + 1])), 2), finish_rate=float(ok.mean()), mean_knocked=float(R["down"][ok].mean()) if ok.any() else None))
        q = tape[:, k].copy()
        A.append(q[:, env.hq.cpu().numpy()])
        for j in range(A[-1].shape[1]):                     # when each hurdle goes over, for the sound
            over = np.where(np.abs(A[-1][:, j]) > 0.5)[0]
            if len(over):
                clacks.append(round(float(over[0]) * 0.004, 3))
        q[:, 1] += 0.30 * len(H) - 0.0                      # lane offset
        H.append(poses(m, q))
    champ = info[0]
    meta = dict(event="hurdles", hurdles=E.HURDLES, finish=E.FINISH, tall=float(lanes[0][2]) / 100, hurdle_height_cm=float(lanes[0][2]), lanes=info, champion=champ, picked="the run with the median time, per lane", brain=str(ckpt),
                cheer_t=champ["time_s"] or 1e9, clacks=sorted(clacks), degree_of_difficulty=round(1 + float(lanes[0][2]) / 5, 1))
    print(json.dumps(meta))
    save_clip(f"{out}.npz", np.stack(H, 1), meta, hurdles=np.stack(A, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("event")
    p.add_argument("ckpt")
    p.add_argument("--out", default=None)
    p.add_argument("--which", nargs="*")
    p.add_argument("--pick", default="landed")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--noise", type=float, default=0.0)
    a = p.parse_args()
    globals()[a.event](a.ckpt, a.out or f"clips/{a.event}", a.which, a.pick, seed=a.seed, noise=a.noise)
