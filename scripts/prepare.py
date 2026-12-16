"""Build a fixed sample set: crop Mind2Web steps to viewports and save them for GPU stages.

Writes <out>/samples_<split>.jsonl (one Sample record per line, plus "image": relative path) and
<out>/images/clean/<action_uid>.png. Subsampling hashes action_uid, so a subsample is spread
over every task and website of the split and is identical across runs.

  uv run python scripts/prepare.py --split test_website --frac 1.0 --out $RUN
  uv run python scripts/prepare.py --split test_domain --frac 0.25 --out $RUN
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from agd.data.mind2web import SPLITS, crop_step, iter_steps, keep_fraction
from agd.utils import run_main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--frac", type=float, default=1.0, help="hashed subsample fraction")
    ap.add_argument("--max", type=int, default=None, help="stop after this many samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    img_dir = args.out / "images" / "clean"
    img_dir.mkdir(parents=True, exist_ok=True)
    path = args.out / f"samples_{args.split}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["action_uid"] for line in path.open()}

    n_new, reasons = 0, {}
    with path.open("a") as f:
        def keep(uid: str) -> bool:
            return keep_fraction(uid, args.frac, args.seed) and uid not in done

        for step in tqdm(iter_steps(args.split, keep=keep), desc=args.split):
            sample, reason = crop_step(step, seed=args.seed)
            reasons[reason] = reasons.get(reason, 0) + 1
            if sample is None:
                continue
            rel = f"images/clean/{sample.action_uid}.png"
            sample.image.save(args.out / rel)
            rec = sample.to_record()
            rec["image"] = rel
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_new += 1
            done.add(sample.action_uid)
            if args.max and n_new >= args.max:
                break
    print(f"{args.split}: wrote {n_new} new samples -> {path}; crop outcomes {reasons}")


if __name__ == "__main__":
    run_main(main)
