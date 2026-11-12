"""Smoke test for the agent wrapper on a handful of real Mind2Web samples.

For each sample: predict a click, check it against the gold boxes, score the predicted
click, the gold-centre click, and the predicted click with the task replaced by a neutral
placeholder (a first look at instruction dependence). With --free, also print the model's
unconstrained output to confirm it uses the same tool-call format as CLICK_PREFIX.

  uv run python scripts/smoke_agent.py --model Qwen/Qwen3-VL-2B-Instruct --n 5 --free
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import ImageDraw

from agd.agent.prompts import CLICK_PREFIX, NEUTRAL_TASK
from agd.agent.qwen import Click, QwenAgent, ScoreItem
from agd.data.mind2web import SPLITS, iter_samples, point_in_box
from agd.utils import run_main


def draw(sample, click: Click | None, path: Path) -> None:
    img = sample.image.copy()
    d = ImageDraw.Draw(img)
    for b in sample.gold_boxes:
        d.rectangle(b, outline=(0, 200, 0), width=4)
    if click is not None:
        r = 9
        d.ellipse((click.x - r, click.y - r, click.x + r, click.y + r), outline=(255, 0, 0), width=4)
    d.rectangle((0, 0, img.width, 22), fill=(0, 0, 0))
    d.text((6, 5), f"[{sample.op}] {sample.task[:150]}", fill=(255, 255, 255))
    img.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--split", default="test_website", choices=SPLITS)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--skip", type=int, default=0, help="skip this many usable samples first")
    ap.add_argument("--free", action="store_true", help="also run unconstrained generation")
    ap.add_argument("--out", type=Path, default=Path("results/smoke_agent"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    agent = QwenAgent(args.model)
    print(f"loaded {args.model} on {agent.device} in {time.time() - t0:.0f}s", flush=True)

    rows, seen = [], 0
    for _, sample, _ in iter_samples(args.split):  # lazy; we stop once we have --n
        if sample is None:
            continue
        seen += 1
        if seen <= args.skip:
            continue
        W, H = sample.image.size
        t = time.time()
        pred = agent.predict(sample.image, sample.task, sample.history)
        t_pred = time.time() - t
        click = pred.click
        hit = click is not None and any(point_in_box(click.x, click.y, b) for b in sample.gold_boxes)

        row = {
            "action_uid": sample.action_uid,
            "op": sample.op,
            "task": sample.task,
            "raw": pred.raw,
            "click": [click.x, click.y] if click else None,
            "hit": hit,
            "t_predict_s": round(t_pred, 2),
        }
        if click is not None:
            tb = sample.target_box
            gold = Click.from_pixels((tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2, W, H)
            t = time.time()
            # Two neutral variants: history can leak the task (e.g. "TYPE: nike"), so
            # replacing only the task may understate instruction dependence.
            lp_pred, lp_gold, lp_neutral, lp_neutral_nohist = agent.score([
                ScoreItem(sample.image, sample.task, sample.history, click),
                ScoreItem(sample.image, sample.task, sample.history, gold),
                ScoreItem(sample.image, NEUTRAL_TASK, sample.history, click),
                ScoreItem(sample.image, NEUTRAL_TASK, [], click),
            ])
            row.update(
                t_score4_s=round(time.time() - t, 2),
                logp_pred=round(lp_pred.sum().item(), 3),
                logp_pred_tokens=[round(v, 3) for v in lp_pred.tolist()],
                logp_gold_centre=round(lp_gold.sum().item(), 3),
                logp_pred_neutral_task=round(lp_neutral.sum().item(), 3),
                logp_pred_neutral_task_no_history=round(lp_neutral_nohist.sum().item(), 3),
                answer=click.answer,
                canonical=pred.canonical,
            )
        if args.free:
            row["free"] = agent.generate_free(sample.image, sample.task, sample.history)
            row["free_matches_prefix"] = (CLICK_PREFIX in row["free"]) or (
                CLICK_PREFIX.replace("left_click", "click") in row["free"]
            )
        draw(sample, click, args.out / f"{len(rows):02d}_{sample.action_uid[:8]}.png")
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if len(rows) >= args.n:
            break

    with open(args.out / "results.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if len(rows) < args.n:
        print(f"WARNING: only {len(rows)} usable samples (asked for {args.n})")
    n_hit = sum(r["hit"] for r in rows)
    n_parsed = sum(r["click"] is not None for r in rows)
    print(f"\nparsed {n_parsed}/{len(rows)}  hit {n_hit}/{len(rows)}  -> {args.out}")


if __name__ == "__main__":
    run_main(main)
