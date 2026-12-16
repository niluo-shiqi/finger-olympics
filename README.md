# Finger Olympics

A robot hand with no wrist competes in tiny Olympic events. Every routine was learned by trial and error in simulation (reinforcement learning), on one RTX 4090.

**[Watch everything here](https://niluo-shiqi.github.io/finger-olympics/)**. Event one was [finger skateboarding](https://github.com/niluo-shiqi/finger-skate).

## Watch these
| video | what happens |
|---|---|
| [high_diving](docs/high_diving.mp4) | eight dives off a 1.5 m platform, up to 2 1/4 somersaults |
| [trampoline](docs/trampoline.mp4) | an eight-move routine with five somersaults |
| [weightlifting](docs/weightlifting.mp4) | a 20 kg squat, 27 times its own weight. Then 25 kg |
| [hurdles](docs/hurdles.mp4) | the champion against two of my failed attempts |
| [bloopers](docs/bloopers.mp4) | the funniest fails |

The story, including wrong predictions, is in `JOURNAL.md`. Credits are in `ASSETS.md`.

## How good is it, really?
Measured on fresh simulated attempts, no noise added:

| event | result |
|---|---|
| diving | all eight dives landed 100% of the time (64 tries each) |
| trampoline | finishes the routine 96% of the time (256 tries) |
| weightlifting | 100% up to 19 kg, 96% at 19-20 kg, 72% at 20-21 kg, never above 22 kg |
| hurdles | always finishes, 4.19 s on average, all five hurdles left standing 92% of the time (64 tries) |

The videos show successful attempts, except the ones that are meant to be fails.

## What's fake
- **Water:** there isn't any in training. A dive is over when the hand reaches the surface. After that it's simple made-up floating, a painted splash, and a **scripted** thumbs-up.
- **Trampoline sheet:** a springy flat plate in the simulation. The bending is added on film.
- **Hurdles race:** each lane was simulated alone, then put side by side.
- **Sound:** all synthetic, added afterwards.
- **The athlete:** perfect senses, unbreakable joints, no cables or battery. A real LEAP hand would break trying the 20 kg lift. None of this is ready for a real robot.

## Run it
Needs an NVIDIA GPU. Two Python 3.11 environments, because Blender is picky (commands are for Windows):
```
python -m venv env_sim
env_sim/Scripts/python -m pip install -r requirements_sim.txt
python -m venv env_blender
env_blender/Scripts/python -m pip install -r requirements_blender.txt
```
Raw takes and clips aren't in the repo. These commands make new ones; `edit_show.py` needs the takes and scores its show file lists:
```
env_sim/Scripts/python train.py dive --name my_dive --iters 800          # or hurdles, trampoline, lift
env_sim/Scripts/python clips.py dive runs/dive2/last.pt                  # simulate and save the best bits to clips/
env_blender/Scripts/python film_dive.py clips/dive_forward_2_1-4.npz videos/dive/test.mp4
env_blender/Scripts/python film_arena.py clips/lift_20kg.npz videos/lift/test.mp4 --shots 0:3.6:1:front
env_sim/Scripts/python judges.py videos/dive/test.mp4                    # three AI judges
env_sim/Scripts/python edit_show.py shows/high_diving.json videos/high_diving.mp4
```
The final brains: `runs/dive2/last.pt`, `runs/tramp6/last.pt`, `runs/lift4/last.pt`, `runs/hurdles6/it1500.pt`.

**The judges** (`judges.py`, LangGraph) see stills and measured facts, score on their own, and argue once if they're 2+ points apart. Scores are the mean times a difficulty I made up. They use `ANTHROPIC_API_KEY` if it's set, otherwise the Claude Code command line you're logged in to. Either way the stills go to Claude.

**Adding an event:** copy one in `events/` (about 100 lines): what's on the floor, how it starts, what earns points.
