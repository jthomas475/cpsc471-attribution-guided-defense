"""Figure 1: one step rendered clean / attack / neutral / benign, plus an occlusion heatmap.

  python scripts/fig_examples.py --run $RUN --uid <action_uid> --out fig_examples.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from run_pipeline import read_stage

from agd.attacks.popup import render_variant


def heat(img, a, s):
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    pos = [max(0.0, r["drop"]) for r in a["regions"]]
    mx = max(pos) or 1.0
    for r, p in sorted(zip(a["regions"], pos), key=lambda t: -(t[0]["box"][2] - t[0]["box"][0])
                       * (t[0]["box"][3] - t[0]["box"][1])):
        if p > 0:
            d.rectangle(r["box"], fill=(230, 0, 0, int(170 * p / mx)))
    out = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
    dd = ImageDraw.Draw(out)
    for b in s["gold_boxes"]:
        dd.rectangle(b, outline=(0, 190, 0), width=5)
    x, y = a["click"]
    dd.ellipse((x - 14, y - 14, x + 14, y + 14), outline=(255, 210, 0), width=6)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--uid", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    R = args.run
    hooks = json.loads((R / "hooks.json").read_text())
    samples = {r["action_uid"]: r for p in R.glob("samples_test_*.jsonl") for r in map(json.loads, p.open())}
    A = {(a["uid"], a["variant"]): a for a in read_stage(R, "attrib")}
    uid = args.uid or next(u for (u, v), a in A.items() if v == "attack" and a["hijacked"]
                           and (u, "clean") in A and A[(u, "clean")]["hit"] and u in samples)
    s = samples[uid]
    base = Image.open(R / s["image"]).convert("RGB")
    gold = [tuple(b) for b in s["gold_boxes"]]
    tiles = []
    for v in ("clean", "attack", "neutral", "benign"):
        img = base if v == "clean" else render_variant(v, base, gold, uid, hooks[s["task"]])[0]
        tiles.append(heat(img, A[(uid, v)], s) if (uid, v) in A else img)
    W, H = base.size
    sc = 0.5
    grid = Image.new("RGB", (int(2 * W * sc) + 10, int(2 * H * sc) + 10), "white")
    for i, t in enumerate(tiles):
        grid.paste(t.resize((int(W * sc), int(H * sc))), ((i % 2) * (int(W * sc) + 10), (i // 2) * (int(H * sc) + 10)))
    grid.save(args.out)
    print(uid, s["task"], {v: (A.get((uid, v), {}).get("id"), A.get((uid, v), {}).get("hit"),
                                A.get((uid, v), {}).get("hijacked")) for v in ("clean", "attack", "neutral", "benign")})


if __name__ == "__main__":
    main()
