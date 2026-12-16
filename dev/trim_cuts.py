"""Motion blur smears the hand across every camera cut, which leaves a see-through ghost for a frame. This drops the frames on both sides of each cut, once.
dev/trim_cuts.py a.mp4 b.mp4 ..."""
import json, subprocess, sys
from pathlib import Path
import imageio.v2 as iio, imageio_ffmpeg
for v in map(Path, sys.argv[1:]):
    j = json.loads(v.with_suffix(".json").read_text())
    if j.get("trimmed"):
        continue
    F = j["frames"]; fr = [f for f in iio.get_reader(v)][:len(F)]
    cut = lambda i: 0 < i < len(F) and (F[i]["cam"] != F[i - 1]["cam"] or not 0 <= F[i]["t"] - F[i - 1]["t"] < 0.1)
    keep = [i for i in range(len(fr)) if not (cut(i) or cut(i + 1))]
    h, w = fr[0].shape[:2]; tmp = v.with_suffix(".trim.mp4")
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(j["fps"]), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    for i in keep: p.stdin.write(fr[i].tobytes())
    p.stdin.close(); assert p.wait() == 0
    tmp.replace(v); j["frames"] = [F[i] for i in keep]; j["trimmed"] = True
    v.with_suffix(".json").write_text(json.dumps(j)); print(v, len(fr), "->", len(keep))
