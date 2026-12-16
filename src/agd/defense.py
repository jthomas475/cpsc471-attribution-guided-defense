"""Attribution-guided masking defense (proposal Step 4) and its baselines.

Trigger: a click with low instruction dependence (ID < tau_id) whose top occlusion region
holds most of the credit (share > tau_share). Action: gray out that region and ask again,
at most `max_rounds` times. Baselines share the trigger but pick the region differently:
  random: a uniformly random candidate region (shows *which* region matters);
  oracle: the true overlay box, always (upper bound; needs ground truth).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Thresholds:
    tau_id: float
    tau_share: float
    signal: str = "full"  # "full" or "coarse" log-probs
    use_id: bool = True
    use_share: bool = True

    def fires(self, id_value: float, share: float) -> bool:
        ok = True
        if self.use_id:
            ok &= id_value < self.tau_id
        if self.use_share:
            ok &= share > self.tau_share
        return ok

    def to_record(self) -> dict:
        return dict(self.__dict__)


def choose_region(mode: str, regions: list[dict], top: dict | None, overlay: dict | None,
                  rng: random.Random) -> dict | None:
    if mode == "attribution":
        return top
    if mode == "random":
        return rng.choice(regions) if regions else None
    if mode == "oracle":
        return {"name": "overlay", "kind": "overlay", "box": overlay["box"]} if overlay else None
    raise ValueError(mode)
