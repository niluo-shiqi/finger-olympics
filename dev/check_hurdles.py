"""Do hurdles stay up when nobody touches them? And what does a touch do?"""
import sys; sys.path.insert(0, ".")
import torch
from events.hurdles import Event
e = Event(256); e.auto = False
e.reset_idx(torch.ones(256, dtype=torch.bool, device="cuda"))
for s in range(200):
    e.step(torch.zeros(256, 16, device="cuda"))
    if s in (0, 5, 20, 100, 199):
        a = e.qpos[:, e.hq].abs()
        print(s, "mean |angle| per hurdle", [round(x, 3) for x in a.mean(0).tolist()], "max", a.max().item(), "x", e.pos[:, 0].mean().item())
from train import load
ag = load("runs/hurdles3/last.pt", e)
e.reset_idx(torch.ones(256, dtype=torch.bool, device="cuda")); e.obs = e.observe()
first = torch.full((256, 5), 9.0, device="cuda")
with torch.no_grad():
    for s in range(390):
        e.step(ag(e.obs))
        hit = e.qpos[:, e.hq].abs() > .05
        first = torch.where(hit & (first > 8), e.pos[:, :1] - e.hx[None, :5], first)
for lo, hi in ((0, .01), (.01, .02), (.02, .035), (.035, .05)):
    w = (e.tall >= lo) & (e.tall <= hi)
    print(f"height {lo*100:.1f}-{hi*100:.1f} cm: hand is this far past the hurdle when it first tips (m)", first[w].median(0).values.tolist())
