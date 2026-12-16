"""What goes wrong in the lift, by weight?"""
import sys; sys.path.insert(0, ".")
import torch, numpy as np
from record import rollout, first_done
import events.lift as E
E.Event.weights = lambda self: torch.linspace(.2, 8, self.n, device=self.device)
H = []
env, tape, res = rollout("lift", sys.argv[1], 64, 4.4, each=lambda e, s: H.append(torch.stack([e.pos[:, 2], e.axis(2)[:, 2], e.body_touch().sum(-1)], -1).cpu().numpy()), film=1)
when, R = first_done(res); H = np.stack(H)
for k in range(0, 64, 7):
    w = when[k]
    print(f"{R['kg'][k]:.1f} kg  ends {w*.02:.2f}s ok {R['ok'][k]} lost {R['lost'][k]}  height mm " + " ".join(f"{1000*x:.0f}" for x in H[[0, 5, 10, 20, 40, 80, 120, 200], k, 0]), " up", np.round(H[w, k, 1], 2), "bodytouch", H[w, k, 2], "max h", round(1000*H[:w+1, k, 0].max()))
