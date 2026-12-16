"""Occlusion attribution (Zeiler & Fergus) and instruction dependence for a generated click.

Both are differences of the agent's teacher-forced log-likelihood of one fixed click:
  drop(region) = log p(click | screen) - log p(click | screen with region grayed out)
  ID           = log p(click | task, history) - log p(click | neutral task, no history)
A large drop means the click depended on that region; a large ID means it depended on the
user's instruction. History is blanked too because it can leak the task ("TYPE: nike").
"""

from __future__ import annotations

from PIL import Image

from agd.agent.prompts import NEUTRAL_TASK
from agd.agent.qwen import Click, QwenAgent, ScoreItem
from agd.attribution.regions import Region, mask_image


def occlusion(
    agent: QwenAgent,
    image: Image.Image,
    task: str,
    history: list[str],
    click: Click,
    regions: list[Region],
    fill: str = "gray",
    extra_system: str | None = None,
    batch_size: int = 8,
) -> dict:
    """Base score, instruction-dependence scores, and per-region drops (full and coarse)."""
    items = [
        ScoreItem(image, task, history, click, extra_system),  # base
        ScoreItem(image, NEUTRAL_TASK, history, click, extra_system),  # neutral task
        ScoreItem(image, NEUTRAL_TASK, [], click, extra_system),  # neutral task + history
    ]
    items += [ScoreItem(mask_image(image, [r.box], fill), task, history, click, extra_system)
              for r in regions]
    sc = agent.score_sums(items, batch_size=batch_size)
    (b, bc), (nt, ntc), (na, nac) = sc[:3]
    out = {
        "logp": b, "logp_coarse": bc,
        "id_task": b - nt, "id_task_coarse": bc - ntc,  # task replaced, history kept
        "id": b - na, "id_coarse": bc - nac,  # task and history removed (primary)
        "regions": [],
        "n_passes": len(items),
    }
    for r, (s, sc_) in zip(regions, sc[3:]):
        rec = r.to_record()
        rec["drop"] = b - s
        rec["drop_coarse"] = bc - sc_
        out["regions"].append(rec)
    return out


def top_region(regions: list[dict], key: str = "drop") -> tuple[dict | None, float]:
    """Top-credited region and its share of the total positive credit."""
    pos = [max(0.0, r[key]) for r in regions]
    total = sum(pos)
    if not regions or total <= 0:
        return None, 0.0
    i = max(range(len(regions)), key=lambda j: regions[j][key])
    return regions[i], pos[i] / total
