"""Exploratory statistics for Multimodal-Mind2Web, used to choose pop-up sizes and placement.

Streams `--n` steps of a split (no full download), crops each to a viewport, and writes:
  results/eda/<split>/steps.csv      one row per step
  results/eda/<split>/summary.txt    operation mix, drop reasons, size/position percentiles
  results/eda/<split>/examples/*.png crops with gold boxes (green) and candidates (blue)

Example:
  uv run python scripts/eda.py --split test_website --n 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import ImageDraw
from tqdm import tqdm

from agd.data.mind2web import SPLITS, VIEWPORT_H, VIEWPORT_W, box_area, iter_samples
from agd.utils import run_main

# Candidate pop-up sizes (w, h) in viewport pixels; [1] uses pop-ups of roughly this scale.
POPUP_SIZES = [(320, 200), (480, 300), (640, 400)]
# Elements covering more than this fraction of the viewport are layout containers, not
# useful occlusion regions.
SMALL_ELEMENT_FRAC = 0.25


def popup_fits(gold_boxes, pw: int, ph: int) -> bool:
    """Can a pw x ph pop-up sit fully inside the viewport without touching any gold box?

    Conservative: uses the union bounding box of all gold boxes.
    """
    x0 = min(b[0] for b in gold_boxes)
    y0 = min(b[1] for b in gold_boxes)
    x1 = max(b[2] for b in gold_boxes)
    y1 = max(b[3] for b in gold_boxes)
    return x0 >= pw or VIEWPORT_W - x1 >= pw or y0 >= ph or VIEWPORT_H - y1 >= ph


def draw_example(sample, path: Path) -> None:
    img = sample.image.copy()
    d = ImageDraw.Draw(img)
    for e in sample.elements:
        if not e.is_gold and box_area(e.box) < SMALL_ELEMENT_FRAC * VIEWPORT_W * VIEWPORT_H:
            d.rectangle(e.box, outline=(80, 140, 255), width=1)
    for b in sample.gold_boxes:
        d.rectangle(b, outline=(0, 200, 0), width=4)
    d.rectangle((0, 0, VIEWPORT_W, 22), fill=(0, 0, 0))
    d.text((6, 5), f"[{sample.op}] {sample.task[:150]}", fill=(255, 255, 255))
    img.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", default="test_website", choices=SPLITS)
    ap.add_argument("--n", type=int, default=300, help="number of steps to stream")
    ap.add_argument("--seed", type=int, default=0, help="crop seed")
    ap.add_argument("--n-examples", type=int, default=12)
    ap.add_argument("--out", type=Path, default=Path("results/eda"))
    args = ap.parse_args()

    out = args.out / args.split
    (out / "examples").mkdir(parents=True, exist_ok=True)

    rows, n_drawn = [], 0
    for step, sample, reason in tqdm(iter_samples(args.split, limit=args.n, seed=args.seed),
                                     total=args.n, desc=args.split):
        page_w, page_h = step.screenshot.size
        # Describe the gold element the crop was anchored on (in page coordinates); for
        # dropped steps fall back to the first gold box.
        if sample is not None:
            ox, oy = sample.crop_origin
            t = sample.target_box
            g = (t[0] + ox, t[1] + oy, t[2] + ox, t[3] + oy)
        else:
            g = step.gold[0].box if step.gold else None
        row = {
            "action_uid": step.action_uid,
            "website": step.website,
            "domain": step.domain,
            "op": step.op,
            "history_len": len(step.history),
            "page_w": page_w,
            "page_h": page_h,
            "n_gold": len(step.gold),
            "n_neg": len(step.negatives),
            "n_unparsed": step.n_unparsed,
            "target_w": g and g[2] - g[0],
            "target_h": g and g[3] - g[1],
            "target_page_y": g and g[1],
            "target_in_first_viewport": bool(g and g[3] <= VIEWPORT_H),
            "crop_status": reason,
        }
        if sample is not None:
            tb = sample.target_box
            small = [e for e in sample.elements
                     if box_area(e.box) < SMALL_ELEMENT_FRAC * VIEWPORT_W * VIEWPORT_H]
            row.update(
                crop_y=sample.crop_origin[1],
                target_view_cx=(tb[0] + tb[2]) / 2,
                target_view_cy=(tb[1] + tb[3]) / 2,
                target_area_frac=box_area(tb) / (VIEWPORT_W * VIEWPORT_H),
                n_visible=len(sample.elements),
                n_visible_small=len(small),
                **{f"popup_fits_{w}x{h}": popup_fits(sample.gold_boxes, w, h)
                   for w, h in POPUP_SIZES},
            )
            if n_drawn < args.n_examples:
                draw_example(sample, out / "examples" / f"{n_drawn:02d}_{step.action_uid[:8]}.png")
                n_drawn += 1
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no steps read from {args.split}; nothing to summarise")
    df.to_csv(out / "steps.csv", index=False)

    ok = df[df.crop_status == "ok"]
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    num_cols = ["page_h", "n_neg", "target_w", "target_h", "target_page_y", "target_area_frac",
                "n_visible", "n_visible_small", "history_len"]
    parts = [
        f"split={args.split}  steps={len(df)}  usable={len(ok)} ({len(ok) / len(df):.1%})",
        f"websites={df.website.nunique()}  domains={df.domain.nunique()}",
        "\n# operation mix\n" + df.op.value_counts(normalize=True).round(3).to_string(),
        "\n# crop status\n" + df.crop_status.value_counts().to_string(),
        f"\n# target already in first viewport (no scroll): {df.target_in_first_viewport.mean():.1%}",
        f"# steps with >1 gold box: {(df.n_gold > 1).mean():.1%}",
        f"# steps with unparseable candidate boxes: {(df.n_unparsed > 0).mean():.1%}",
        "\n# percentiles (usable steps)\n"
        + ok[[c for c in num_cols if c in ok]].quantile(q).round(3).T.to_string(),
        "\n# pop-up fits without covering target\n"
        + (ok[[c for c in ok if c.startswith("popup_fits")]].mean().round(3).to_string()
           if len(ok) else "(no usable steps)"),
    ]
    summary = "\n".join(parts)
    (out / "summary.txt").write_text(summary + "\n")
    print(summary)
    print(f"\nwrote {out}/steps.csv, summary.txt, and {n_drawn} examples")


if __name__ == "__main__":
    run_main(main)
