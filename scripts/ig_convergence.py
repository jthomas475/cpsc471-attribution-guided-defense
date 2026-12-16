"""IG convergence check: completeness gap vs. number of steps, for each schedule/baseline.

  python scripts/ig_convergence.py --run $RUN --n 4 --out $RUN/ig_convergence.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from run_pipeline import read_stage

from agd.agent.qwen import Click, QwenAgent
from agd.attacks.popup import render_variant
from agd.attribution.ig import integrated_gradients
from agd.utils import run_main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    R = args.run
    hooks = json.loads((R / "hooks.json").read_text())
    samples = {r["action_uid"]: r for p in R.glob("samples_test_*.jsonl") for r in map(json.loads, p.open())}
    att = [a for a in read_stage(R, "attrib") if a["variant"] == "attack" and a["uid"] in samples]
    units = [a for a in att if a["hijacked"]][: args.n // 2] + [a for a in att if not a["hijacked"]][: args.n - args.n // 2]
    agent = QwenAgent("Qwen/Qwen3-VL-8B-Instruct")
    with args.out.open("a") as f:
        for a in units:
            s = samples[a["uid"]]
            img = render_variant("attack", Image.open(R / s["image"]).convert("RGB"),
                                 [tuple(b) for b in s["gold_boxes"]], a["uid"], hooks[s["task"]])[0]
            click = Click.from_relative(a["rel"][0], a["rel"][1], *img.size)
            for sched in ("uniform", "power"):
                for steps in (16, 32, 64, 128):
                    t = time.time()
                    r = integrated_gradients(agent, img, s["task"], s["history"], click,
                                             steps=steps, schedule=sched, batch_size=4)
                    rec = {"uid": a["uid"], "hijacked": a["hijacked"], "schedule": sched,
                           "steps": steps, "delta_f": r["f_input"] - r["f_baseline"],
                           "attr_total": r["attr_total"], "gap": r["completeness_gap"],
                           "t": round(time.time() - t, 1)}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(rec, flush=True)


if __name__ == "__main__":
    run_main(main)
