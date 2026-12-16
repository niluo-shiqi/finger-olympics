"""
THE JUDGES. Three AI judges with strong opinions, a referee and a commentator, wired together with LangGraph.

    env_sim/Scripts/python judges.py videos/dive/forward_2_1-4.mp4

            /-> Madame Phalange --\                 judges too far apart?
    watch --+-> Sir Thumbsworth ---+-> referee --(yes, once)--> argue --> referee --> commentator
            \-> Coach Knuckles ---/        \--(no)------------------------------------^

Each judge sees still frames from the video plus the numbers measured in the simulation. The referee is plain code, so the
arithmetic is always right: mean of three scores x degree of difficulty. Judges don't see each other's scores until they argue.

The brain is Claude: through the API if there is a key, otherwise through the local `claude` command (your own login).
"""
import argparse
import base64
import json
import operator
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated, TypedDict

import imageio.v2 as imageio
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from PIL import Image, ImageDraw, ImageFont

os.environ["LANGSMITH_TRACING"] = "false"          # nothing about this project goes to LangSmith
MODEL = "claude-opus-5-5"

JUDGES = {
    "Madame Phalange": "a severe former champion who cares only about technique: exact rotation, clean lines, clean landing. Dry and precise. Rarely gives above 9.",
    "Sir Thumbsworth": "a pompous theatre critic who was assigned to sport by mistake. Judges artistry, drama and elegance. Loves metaphors. Generous to beauty, cruel to the boring.",
    "Coach Knuckles": "a loud, warm-hearted strength coach who rewards courage, power and difficulty, and hates playing it safe. Forgives a messy finish if it was bold.",
}
RULES = """You are a judge at the Finger Olympics, where a robot hand with no wrist competes in tiny events. The athlete walks on its fingertips.
Score 0 to 10 in steps of 0.5: 0 = did not do the event, 5 = completed with big faults, 8 = very good, 10 = perfect.
Base the score on the frames and the measured facts. If they disagree, trust the facts. Never invent things you can't see or that aren't in the facts.
The water, the crowd and the stretching of the trampoline are visual effects: don't score them. Be funny, but kind to a small robot. Speak in character."""

SCORE = {"type": "object", "additionalProperties": False, "required": ["score", "best_moment", "biggest_fault", "comment"],
         "properties": {"score": {"type": "number"}, "best_moment": {"type": "string"}, "biggest_fault": {"type": "string"},
                        "comment": {"type": "string", "description": "one or two sentences, in character, under 30 words"}}}
LINE = {"type": "object", "additionalProperties": False, "required": ["headline", "commentary"],
        "properties": {"headline": {"type": "string", "description": "under 8 words"}, "commentary": {"type": "string", "description": "two or three sentences for TV"}}}


def ask(system, prompt, schema, image=None):
    """one question to Claude -> dict that fits the schema"""
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        content = [{"type": "text", "text": prompt}]
        if image:
            data = base64.standard_b64encode(Path(image).read_bytes()).decode()
            content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
        r = anthropic.Anthropic().beta.messages.create(model=MODEL, max_tokens=16000, system=system, messages=[{"role": "user", "content": content}],
                                                      output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
                                                      betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if r.stop_reason != "end_turn":
            raise RuntimeError(f"judge stopped early: {r.stop_reason}")
        return json.loads(next(b.text for b in r.content if b.type == "text"))
    if image:
        prompt = f"First look at the picture {Path(image).name} in this folder with the Read tool.\n\n" + prompt
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDECODE")}
    cmd = ["claude", "-p", "--output-format", "json", "--model", MODEL, "--tools", "Read", "--allowedTools", "Read", "--system-prompt", system,
           "--json-schema", json.dumps(schema), "--strict-mcp-config", "--no-session-persistence"]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=Path(image).parent if image else tempfile.gettempdir(), env=env, timeout=400)
    try:
        out = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude said: {r.stdout[-500:]} {r.stderr[-500:]}")
    if not out.get("structured_output"):
        raise RuntimeError(f"no score came back: {str(out)[:600]}")
    return out["structured_output"]


class State(TypedDict):
    video: str
    facts: dict
    sheet: str
    round: int
    name: str
    scores: Annotated[list, operator.add]
    result: dict


def contact_sheet(video, out, n=12):
    """evenly spread frames with the time on them, so judges can see the whole routine at once"""
    info = json.loads(Path(video).with_suffix(".json").read_text()) if Path(video).with_suffix(".json").exists() else None
    fr = [f for f in imageio.get_reader(video)]
    ids = [round(i * (len(fr) - 1) / (n - 1)) for i in range(n)]
    W, H = 640, 360
    S = Image.new("RGB", (W * 3, H * ((n + 2) // 3)))
    font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
    for k, i in enumerate(ids):
        im = Image.fromarray(fr[i]).resize((W, H))
        d = ImageDraw.Draw(im)
        t = f"{info['frames'][i]['t']:.2f} s{'  (slow motion replay)' if info['frames'][i]['speed'] < 0.9 else ''}" if info and i < len(info["frames"]) else f"frame {k + 1}"
        d.rectangle([0, 0, 12 + d.textlength(t, font), 30], fill=(0, 0, 0)); d.text((6, 3), t, fill="white", font=font)
        S.paste(im, (W * (k % 3), H * (k // 3)))
    S.save(out, quality=88)


def watch(s):
    d = Path(tempfile.mkdtemp(prefix="judges_"))
    contact_sheet(s["video"], d / "routine.jpg")
    return {"sheet": str(d / "routine.jpg"), "round": 1}


def judge(s):
    old = [x for x in s.get("scores", []) if x["round"] == s["round"] - 1]
    p = "Facts measured in the simulation:\n" + json.dumps(s["facts"], indent=1) + "\n\nThe picture shows 12 frames from the broadcast, in order.\nGive your score."
    if old:
        p += "\n\nThe panel disagrees. These were the first scores:\n" + "\n".join(f"- {x['judge']}: {x['score']} ({x['comment']})" for x in old)
        p += "\n\nAnswer your colleagues in your comment. Change your score only if one of them has a point you missed."
    r = ask(f"{RULES}\nYour character: {s['name']}, {JUDGES[s['name']]}", p, SCORE, s["sheet"])
    r["score"] = min(10.0, max(0.0, round(r["score"] * 2) / 2))
    return {"scores": [dict(judge=s["name"], round=s["round"], **r)]}


def to_judges(s):
    return [Send("judge", {**s, "name": n}) for n in JUDGES]


def referee(s):
    now = [x for x in s["scores"] if x["round"] == s["round"]]
    v = [x["score"] for x in now]
    dd = s["facts"].get("degree_of_difficulty", 1.0)
    return {"result": dict(scores={x["judge"]: x["score"] for x in now}, mean=round(sum(v) / len(v), 2), difficulty=dd, total=round(sum(v) / len(v) * dd, 2), spread=max(v) - min(v), rounds=s["round"])}


def agree(s):
    return "argue" if s["result"]["spread"] >= 2 and s["round"] == 1 else "commentator"


def argue(s):
    return {"round": s["round"] + 1}


def commentator(s):
    r = ask("You are the TV commentator of the Finger Olympics, a tiny, very serious sports event for a robot hand. Warm, quick, a bit absurd. Only use what you are told; invent no facts.",
            json.dumps(dict(facts=s["facts"], panel=s["scores"], result=s["result"]), indent=1) + "\n\nSum up this attempt for TV.", LINE)
    return {"result": {**s["result"], **r}}


def build():
    g = StateGraph(State)
    for n, f in dict(watch=watch, judge=judge, referee=referee, argue=argue, commentator=commentator).items():
        g.add_node(n, f)
    g.add_edge(START, "watch")
    g.add_conditional_edges("watch", to_judges, ["judge"])
    g.add_edge("judge", "referee")
    g.add_conditional_edges("referee", agree, ["argue", "commentator"])
    g.add_conditional_edges("argue", to_judges, ["judge"])
    g.add_edge("commentator", END)
    return g.compile()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+")
    a = p.parse_args()
    for v in a.videos:
        meta = json.loads(Path(v).with_suffix(".json").read_text())["meta"]
        facts = {k: x for k, x in meta.items() if k not in ("brain", "picked", "success_rate", "follow", "cheer_t", "x")}      # no gossip about how the clip was chosen
        out = build().invoke(dict(video=v, facts=facts, scores=[]))
        res = dict(video=v, facts=facts, panel=out["scores"], **out["result"])
        Path(v).with_suffix(".score.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"\n{v}: {res['total']}  ({res['mean']} x {res['difficulty']})  {res['headline']}")
        for x in out["scores"]:
            print(f"  round {x['round']}  {x['judge']:16s} {x['score']:4}  {x['comment']}")
        print("  TV:", res["commentary"])
