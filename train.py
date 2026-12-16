"""
PPO on the GPU, for any event (adapted from the skateboard project's train_tricks.py).

    env_sim/Scripts/python train.py dive --name dive1 --iters 1000
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import torch
import torch.nn as nn


class Norm(nn.Module):
    """running mean/std"""
    def __init__(self, n):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        m, v, k = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d, tot = m - self.mean, self.count + k
        self.var = (self.var * self.count + v * k + d ** 2 * self.count * k / tot) / tot
        self.mean = self.mean + d * k / tot
        self.count = torch.clamp(tot, max=2e8)

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-4)).clamp(-8, 8)


def mlp(i, o, hid=(512, 256, 128)):
    L = []
    for h in hid:
        L += [nn.Linear(i, h), nn.ELU()]
        i = h
    return nn.Sequential(*L, nn.Linear(i, o))


class Agent(nn.Module):
    def __init__(self, nobs, na=16):
        super().__init__()
        self.on = Norm(nobs)
        self.pi, self.vf = mlp(nobs, na), mlp(nobs, 1)
        self.log_std = nn.Parameter(torch.full((na,), -0.5))
        with torch.no_grad():
            self.pi[-1].weight *= 0.01

    def dist(self, o):
        return torch.distributions.Normal(self.pi(self.on(o)), self.log_std.clamp(-2.3, 0.2).exp(), validate_args=False)

    def value(self, o): return self.vf(self.on(o)).squeeze(-1)
    def forward(self, o): return self.pi(self.on(o))


def event(name):
    return importlib.import_module(f"events.{name}").Event


def load(path, env):
    ck = torch.load(path, map_location=env.device, weights_only=True)
    ag = Agent(env.nobs).to(env.device)
    ag.load_state_dict(ck["agent"])
    return ag


def train(a):
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    env = event(a.event)(a.n, seed=a.seed)
    for kv in a.set or []:
        k, v = kv.split("=")
        assert hasattr(env, k), k
        setattr(env, k, type(getattr(env, k))(float(v)))
    env.reset_idx(torch.ones(env.n, dtype=torch.bool, device=env.device))
    env.obs = env.observe()
    ag = load(a.resume, env) if a.resume else Agent(env.nobs).to(env.device)
    if a.resume:
        with torch.no_grad():
            ag.log_std.clamp_(min=a.reset_std)
    opt = torch.optim.Adam(ag.parameters(), lr=3e-4, eps=1e-5)
    lr, T, N, gam, lam = 3e-4, a.horizon, a.n, a.gamma, 0.95
    z = lambda *s: torch.zeros(T, N, *s, device=env.device)
    B = dict(o=z(env.nobs), a=z(16), lp=z(), v=z(), r=z(), d=z())
    mu_b, o, t0 = z(16), env.obs, time.time()
    log = open(out / "log.jsonl", "a")
    save = lambda f, it: torch.save(dict(agent=ag.state_dict(), it=it), out / f)
    save("it0.pt", 0)
    for it in range(1, a.iters + 1):
        rsum, tms = 0.0, {}
        env.progress = it / a.iters
        with torch.no_grad():
            for t in range(T):
                ag.on.update(o)
                D = ag.dist(o)
                act = D.sample()
                B["o"][t], B["a"][t], B["lp"][t], B["v"][t] = o, act, D.log_prob(act).sum(-1), ag.value(o)
                mu_b[t], sd_b = D.mean, D.stddev[0].clone()
                o, r, done, timeout, terms = env.step(act)
                rsum += r.mean()
                r = r * 0.1
                if env.final_obs is not None:                 # running out of time isn't a failure
                    r = r + gam * ag.value(env.final_obs) * timeout
                B["r"][t], B["d"][t] = r, done.float()
                for k, v in terms.items():
                    tms[k] = tms.get(k, 0.0) + v / T
            nv, g = ag.value(o), 0.0
            adv = torch.zeros_like(B["r"])
            for t in reversed(range(T)):
                nd = 1 - B["d"][t]
                g = B["r"][t] + gam * nv * nd - B["v"][t] + gam * lam * nd * g
                adv[t], nv = g, B["v"][t]
            ret = adv + B["v"]
        F = {k: v.flatten(0, 1) for k, v in B.items()}
        advf, retf, muf = adv.flatten(), ret.flatten(), mu_b.flatten(0, 1)
        advf = (advf - advf.mean()) / (advf.std() + 1e-8)
        for _ in range(a.epochs):
            for idx in torch.randperm(T * N, device=env.device).chunk(a.minibatches):
                D = ag.dist(F["o"][idx])
                ratio = (D.log_prob(F["a"][idx]).sum(-1) - F["lp"][idx]).exp()
                A = advf[idx]
                pl = -torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A).mean()
                v = ag.value(F["o"][idx])
                vc = F["v"][idx] + (v - F["v"][idx]).clamp(-0.3, 0.3)
                vl = torch.max((v - retf[idx]) ** 2, (vc - retf[idx]) ** 2).mean()
                loss = pl + vl - a.ent * D.entropy().sum(-1).mean() + 0.001 * (D.mean.abs() - 3).clamp(min=0).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ag.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    sd = D.stddev[0]
                    kl = (torch.log(sd / sd_b) + (sd_b ** 2 + (D.mean - muf[idx]) ** 2) / (2 * sd ** 2) - 0.5).sum(-1).mean().item()
                lr = max(1e-5, lr / 1.3) if kl > 0.02 else (min(1e-3, lr * 1.3) if kl < 0.006 else lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
        if it % 25 == 0 or it == a.iters:
            rec = dict(it=it, msteps=it * T * N / 1e6, min=(time.time() - t0) / 60, rew=(rsum / T).item(), std=ag.log_std.exp().mean().item(), lr=lr,
                       **{k: float(v) for k, v in tms.items()}, **env.pop_tally())
            log.write(json.dumps(rec) + "\n")
            log.flush()
            save("last.pt", it)
            if it % 100 == 0 or it == a.iters:
                print(" ".join(f"{k}={v:.3g}" for k, v in rec.items()), flush=True)
        if it in (50, 150, 300) or it % 500 == 0:             # souvenirs for the fail reel
            save(f"it{it}.pt", it)
    print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("event")
    p.add_argument("--name", required=True)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=6)
    p.add_argument("--ent", type=float, default=0.003)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume")
    p.add_argument("--reset-std", type=float, default=-1.5)
    p.add_argument("--set", nargs="*", help="change an event setting, e.g. w_smooth=0.01")
    train(p.parse_args())
