# Assets and credits

| what | from | license |
|---|---|---|
| **The hand**: `leap_hand/` (meshes + MuJoCo model of the right LEAP hand) | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/leap_hand), built from the [dex-urdf](https://github.com/dexsuite/dex-urdf) model of the [LEAP Hand](https://leaphand.com/) (Carnegie Mellon). Copied from the skateboard project, files unchanged | MIT, Copyright 2023 Ananye Agarwal (`leap_hand/LICENSE`) |
| **Everything else on screen**: pool, platform, hurdles, barbell, trampoline, stands, finger audience, banners | built from code here (`film_set.py`, `film_dive.py`, `film_arena.py`) | made for this project |
| **Lettering** | Arial Black and Arial from this PC's Windows fonts. Not copied into the project, only visible in the videos | Microsoft font license |

`assets/hand_meshes.npz` is the LEAP hand's meshes in the form MuJoCo uses them (same MIT license).

No other assets were downloaded.

Software: MuJoCo, MuJoCo Warp (Apache 2.0), PyTorch (BSD), Blender as a Python module `bpy` (GPL), LangGraph (MIT).
`train.py` is adapted from the skateboard project's `train_tricks.py`.
