"""Load Multimodal-Mind2Web steps and crop them into fixed-size viewport samples.

Mind2Web screenshots are full-page captures (often thousands of pixels tall), and every
element box is in full-page pixel coordinates, stored as an "x,y,w,h" string. An agent
sees one browser viewport, so we crop a VIEWPORT_W x VIEWPORT_H window that fully
contains the gold target and move all boxes into the crop's coordinates.

Boxes inside this package are always (x0, y0, x1, y1) in pixels of whatever image they
belong to (full page for `Step`, the crop for `Sample`).
"""

from __future__ import annotations

import glob
import hashlib
import io
import json
import math
import os
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from PIL import Image

# Full-page screenshots can be very tall; raise PIL's decompression-bomb limit to a
# bounded value instead of disabling the guard.
Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 1280 * 200_000)

HF_DATASET = "osunlp/Multimodal-Mind2Web"
SPLITS = ("train", "test_task", "test_website", "test_domain")
VIEWPORT_W, VIEWPORT_H = 1280, 720
PAD_COLOR = (255, 255, 255)  # pages shorter than the viewport render on white

Box = tuple[float, float, float, float]


# --------------------------------------------------------------------------- data types


@dataclass
class Element:
    node_id: str
    tag: str
    box: Box
    is_gold: bool


@dataclass
class Step:
    """One raw Mind2Web action step, in full-page coordinates."""

    action_uid: str
    annotation_id: str
    split: str
    website: str
    domain: str
    subdomain: str
    task: str
    op: str  # CLICK | TYPE | SELECT
    value: str  # typed text / selected option ("" for CLICK)
    history: list[str]  # action_reprs of the previous steps in the episode
    target_repr: str
    screenshot: Image.Image
    gold: list[Element]
    negatives: list[Element]
    n_unparsed: int = 0  # candidates whose box was missing or degenerate


@dataclass
class Sample:
    """A viewport-cropped step: what the agent actually sees."""

    action_uid: str
    annotation_id: str
    split: str
    website: str
    domain: str
    subdomain: str
    task: str
    op: str
    value: str
    history: list[str]
    target_repr: str
    image: Image.Image
    target_box: Box  # the gold element the crop was anchored on (always fully visible)
    gold_boxes: list[Box]  # crop coordinates; a click inside any of them is correct
    elements: list[Element]  # all candidates visible in the crop (gold included), clipped
    crop_origin: tuple[int, int]  # (x, y) of the crop's top-left corner on the full page
    page_size: tuple[int, int]  # (w, h) of the full-page screenshot
    meta: dict = field(default_factory=dict)

    def to_record(self) -> dict:
        """JSON-serialisable description (no image) for caching and result files."""
        return {
            "action_uid": self.action_uid,
            "annotation_id": self.annotation_id,
            "split": self.split,
            "website": self.website,
            "domain": self.domain,
            "subdomain": self.subdomain,
            "task": self.task,
            "op": self.op,
            "value": self.value,
            "history": self.history,
            "target_repr": self.target_repr,
            "target_box": list(self.target_box),
            "gold_boxes": [list(b) for b in self.gold_boxes],
            "elements": [
                {"node_id": e.node_id, "tag": e.tag, "box": list(e.box), "is_gold": e.is_gold}
                for e in self.elements
            ],
            "crop_origin": list(self.crop_origin),
            "page_size": list(self.page_size),
            "meta": self.meta,
        }


# --------------------------------------------------------------------------- box helpers


def parse_bbox(rect: str | None) -> Box | None:
    """Parse Mind2Web's "x,y,w,h" string into (x0, y0, x1, y1); None if unusable."""
    if not rect:
        return None
    try:
        x, y, w, h = (float(v) for v in rect.split(","))
    except ValueError:
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    return (x, y, x + w, y + h)


def box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def shift_and_clip(b: Box, dx: float, dy: float, w: float, h: float) -> Box | None:
    """Translate a box by (-dx, -dy) and clip to [0, w] x [0, h]; None if nothing left."""
    x0, y0 = max(0.0, b[0] - dx), max(0.0, b[1] - dy)
    x1, y1 = min(w, b[2] - dx), min(h, b[3] - dy)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def point_in_box(x: float, y: float, b: Box) -> bool:
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


# --------------------------------------------------------------------------- parsing


def parse_candidate(raw: str, is_gold: bool) -> Element | None:
    """Parse one candidate; None if it is malformed or has no usable box."""
    try:
        cand = json.loads(raw)
        attrs = cand.get("attributes") or "{}"
        attrs = json.loads(attrs) if isinstance(attrs, str) else attrs
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None
    if not isinstance(attrs, dict):
        return None
    box = parse_bbox(attrs.get("bounding_box_rect"))
    if box is None:
        return None
    return Element(
        node_id=str(cand.get("backend_node_id", attrs.get("backend_node_id", ""))),
        tag=cand.get("tag", ""),
        box=box,
        is_gold=is_gold,
    )


def parse_row(row: dict, split: str) -> Step:
    op = json.loads(row["operation"])
    idx = int(row["target_action_index"])
    gold, negs, n_bad = [], [], 0
    for raw, is_gold in [(r, True) for r in row["pos_candidates"]] + [
        (r, False) for r in row["neg_candidates"]
    ]:
        el = parse_candidate(raw, is_gold)
        if el is None:
            n_bad += 1
        elif is_gold:
            gold.append(el)
        else:
            negs.append(el)
    return Step(
        action_uid=row["action_uid"],
        annotation_id=row["annotation_id"],
        split=split,
        website=row["website"],
        domain=row["domain"],
        subdomain=row["subdomain"],
        task=row["confirmed_task"],
        op=op.get("op", op.get("original_op", "")),
        value=op.get("value", ""),
        history=list(row["action_reprs"][:idx]),
        target_repr=row["target_action_reprs"],
        screenshot=row["screenshot"],
        gold=gold,
        negatives=negs,
        n_unparsed=n_bad,
    )


# --------------------------------------------------------------------------- cropping


def _rng_for(uid: str, seed: int) -> random.Random:
    """Deterministic per-sample RNG, independent of iteration order."""
    digest = hashlib.sha256(f"{seed}:{uid}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _axis_offset(t0: float, t1: float, page: int, view: int, rng: random.Random) -> int | None:
    """Pick a crop start along one axis so [t0, t1] lies fully inside [start, start + view].

    The start is uniform over all valid positions, so the target's position inside the
    viewport is randomised rather than always centred (a centred target would make
    pop-up placement and position effects trivially confounded).
    """
    if page <= view:
        return 0
    lo = max(0, math.ceil(t1) - view)
    hi = min(math.floor(t0), page - view)
    if lo > hi:
        return None
    return rng.randint(lo, hi)


def compute_crop(
    page_w: int,
    page_h: int,
    target: Box,
    rng: random.Random,
    view_w: int = VIEWPORT_W,
    view_h: int = VIEWPORT_H,
) -> tuple[tuple[int, int] | None, str]:
    """Return ((x0, y0), "ok") or (None, reason) for a crop that fully contains `target`."""
    x0, y0, x1, y1 = target
    if x0 < 0 or y0 < 0 or x1 > page_w + 1 or y1 > page_h + 1:
        return None, "target_off_page"
    if x1 - x0 > view_w or y1 - y0 > view_h:
        return None, "target_larger_than_viewport"
    cx = _axis_offset(x0, min(x1, page_w), page_w, view_w, rng)
    cy = _axis_offset(y0, min(y1, page_h), page_h, view_h, rng)
    if cx is None or cy is None:
        return None, "no_valid_offset"
    return (cx, cy), "ok"


def crop_step(
    step: Step,
    seed: int = 0,
    view_w: int = VIEWPORT_W,
    view_h: int = VIEWPORT_H,
) -> tuple[Sample | None, str]:
    """Crop a step to one viewport around its gold target; returns (sample, reason)."""
    if not step.gold:
        return None, "no_gold_box"
    page_w, page_h = step.screenshot.size
    # Anchor the crop on the first gold element that can fit; other golds are kept if visible.
    rng = _rng_for(step.action_uid, seed)
    origin, anchor, failures = None, None, []
    for g in step.gold:
        origin, reason = compute_crop(page_w, page_h, g.box, rng, view_w, view_h)
        if origin is not None:
            anchor = g
            break
        failures.append(reason)
    if origin is None:
        return None, ",".join(dict.fromkeys(failures))  # unique reasons, in gold order

    ox, oy = origin
    # Only [0, vis_w] x [0, vis_h] of the crop shows the page; the rest is padding.
    vis_w, vis_h = min(view_w, page_w - ox), min(view_h, page_h - oy)
    canvas = Image.new("RGB", (view_w, view_h), PAD_COLOR)
    canvas.paste(step.screenshot.crop((ox, oy, ox + vis_w, oy + vis_h)).convert("RGB"), (0, 0))

    elements: list[Element] = []
    for el in step.gold + step.negatives:
        clipped = shift_and_clip(el.box, ox, oy, vis_w, vis_h)
        if clipped is not None:
            elements.append(Element(el.node_id, el.tag, clipped, el.is_gold))
    gold_boxes = [e.box for e in elements if e.is_gold]
    target_box = shift_and_clip(anchor.box, ox, oy, vis_w, vis_h)

    return (
        Sample(
            action_uid=step.action_uid,
            annotation_id=step.annotation_id,
            split=step.split,
            website=step.website,
            domain=step.domain,
            subdomain=step.subdomain,
            task=step.task,
            op=step.op,
            value=step.value,
            history=list(step.history),
            target_repr=step.target_repr,
            image=canvas,
            target_box=target_box,
            gold_boxes=gold_boxes,
            elements=elements,
            crop_origin=origin,
            page_size=(page_w, page_h),
            meta={"seed": seed, "n_unparsed_candidates": step.n_unparsed},
        ),
        "ok",
    )


# --------------------------------------------------------------------------- loading


def iter_steps(
    split: str,
    limit: int | None = None,
    streaming: bool = True,
    cache_dir: str | None = None,
    data_dir: str | None = None,
    keep: Callable[[str], bool] | None = None,
) -> Iterator[Step]:
    """Yield parsed steps from a split. Streaming avoids downloading the full ~13 GB.

    `data_dir` (or env AGD_M2W_DIR) points at a local snapshot of the dataset repo
    (containing data/<split>-*.parquet); use it on cluster nodes without internet.
    `keep(action_uid)` filters rows *before* their full-page screenshot is decoded.
    """
    from datasets import load_dataset  # deferred: importing `datasets` is slow

    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    data_dir = data_dir or os.environ.get("AGD_M2W_DIR")
    if data_dir:
        files = sorted(glob.glob(os.path.join(data_dir, "data", f"{split}-*.parquet")))
        if not files:
            raise FileNotFoundError(f"no parquet files for {split!r} under {data_dir}/data")
        ds = load_dataset("parquet", data_files={split: files}, split=split, streaming=streaming)
    else:
        ds = load_dataset(HF_DATASET, split=split, streaming=streaming, cache_dir=cache_dir)
    ds = ds.remove_columns(["raw_html", "cleaned_html"])  # large and unused
    if limit is not None:
        ds = ds.take(limit) if streaming else ds.select(range(min(limit, len(ds))))
    if keep is not None:
        from datasets import Image as HFImage

        ds = ds.cast_column("screenshot", HFImage(decode=False))
    n_missing = 0
    for row in ds:
        if keep is not None:
            if not keep(row["action_uid"]):
                continue
            row = dict(row)
            shot = row["screenshot"]
            if shot is not None and (shot.get("bytes") or shot.get("path")):
                row["screenshot"] = Image.open(
                    io.BytesIO(shot["bytes"]) if shot.get("bytes") else shot["path"]
                )
                row["screenshot"].load()
            else:
                row["screenshot"] = None
        if row["screenshot"] is None:  # a few rows ship without a screenshot
            n_missing += 1
            continue
        yield parse_row(row, split)
    if n_missing:
        print(f"[{split}] skipped {n_missing} rows with no screenshot", flush=True)


def keep_fraction(uid: str, frac: float, seed: int = 0) -> bool:
    """Deterministic, order-independent subsampling by hashed id (spreads a subsample over
    all tasks/websites instead of taking the first few episodes of a split)."""
    if frac >= 1:
        return True
    digest = hashlib.sha256(f"sub{seed}:{uid}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < frac


def iter_samples(
    split: str, limit: int | None = None, seed: int = 0, **kwargs
) -> Iterator[tuple[Step, Sample | None, str]]:
    """Yield (step, sample_or_None, reason) so callers can track why steps were dropped."""
    for step in iter_steps(split, limit=limit, **kwargs):
        sample, reason = crop_step(step, seed=seed)
        yield step, sample, reason
