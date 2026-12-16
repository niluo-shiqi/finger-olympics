"""contact sheet of a video: dev/sheet.py in.mp4 out.jpg [n] [from] [to]"""
import sys, imageio.v2 as iio, numpy as np
from PIL import Image
v, out = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
fr = [f for f in iio.get_reader(v)]; a, b = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
ids = np.linspace(a * (len(fr) - 1), b * (len(fr) - 1), n).astype(int)
S = Image.new("RGB", (480 * 4, 270 * ((n + 3) // 4)))
for k, i in enumerate(ids): S.paste(Image.fromarray(fr[i]).resize((480, 270)), (480 * (k % 4), 270 * (k // 4)))
S.save(out, quality=85); print(len(fr), "frames")
