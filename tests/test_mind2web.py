import json
import random

import pytest
from PIL import Image

from agd.data.mind2web import (
    VIEWPORT_H,
    VIEWPORT_W,
    Element,
    Step,
    compute_crop,
    crop_step,
    parse_bbox,
    parse_candidate,
    shift_and_clip,
)


def test_parse_bbox():
    assert parse_bbox("62,1563,72,31") == (62.0, 1563.0, 134.0, 1594.0)
    assert parse_bbox("1.5,2,3,4") == (1.5, 2.0, 4.5, 6.0)
    assert parse_bbox("0,0,0,10") is None  # zero width
    assert parse_bbox("") is None
    assert parse_bbox(None) is None
    assert parse_bbox("a,b,c,d") is None


def test_parse_candidate_matches_dataset_format():
    raw = json.dumps(
        {
            "tag": "label",
            "attributes": json.dumps(
                {"backend_node_id": "21633", "bounding_box_rect": "62,1563,72,31"}
            ),
            "backend_node_id": "21633",
        }
    )
    el = parse_candidate(raw, is_gold=True)
    assert el == Element("21633", "label", (62.0, 1563.0, 134.0, 1594.0), True)


def test_shift_and_clip():
    assert shift_and_clip((10, 10, 20, 20), 5, 5, 100, 100) == (5, 5, 15, 15)
    assert shift_and_clip((0, 0, 50, 50), 25, 25, 100, 100) == (0, 0, 25, 25)
    assert shift_and_clip((0, 0, 10, 10), 20, 20, 100, 100) is None


@pytest.mark.parametrize("seed", range(200))
def test_crop_always_contains_target(seed):
    rng = random.Random(seed)
    page_w, page_h = 1280, rng.randint(300, 8000)
    w, h = rng.randint(1, 600), rng.randint(1, min(700, page_h))
    x0, y0 = rng.randint(0, page_w - w), rng.randint(0, page_h - h)
    target = (x0, y0, x0 + w, y0 + h)
    origin, reason = compute_crop(page_w, page_h, target, rng)
    assert reason == "ok"
    cx, cy = origin
    assert 0 <= cx and 0 <= cy
    assert cy + VIEWPORT_H <= max(page_h, VIEWPORT_H)
    assert cx <= x0 and x0 + w <= cx + VIEWPORT_W
    assert cy <= y0 and y0 + h <= cy + VIEWPORT_H


def test_crop_rejects_oversized_and_offpage_targets():
    rng = random.Random(0)
    assert compute_crop(1280, 5000, (0, 0, 100, 800), rng) == (None, "target_larger_than_viewport")
    assert compute_crop(1280, 5000, (0, 4990, 100, 5100), rng) == (None, "target_off_page")


def test_target_position_is_not_always_centred():
    ys = set()
    for s in range(50):
        origin, _ = compute_crop(1280, 5000, (100, 2000, 200, 2030), random.Random(s))
        ys.add(2000 - origin[1])  # target's y inside the viewport
    assert len(ys) > 10


def _step(page_h: int, gold_box, uid="u1") -> Step:
    img = Image.new("RGB", (1280, page_h), (0, 0, 0))
    return Step(
        action_uid=uid, annotation_id="a", split="test_task", website="w", domain="d",
        subdomain="s", task="t", op="CLICK", value="", history=[], target_repr="",
        screenshot=img,
        gold=[Element("1", "button", gold_box, True)],
        negatives=[Element("2", "div", (0, 0, 1280, page_h), False)],
    )


def test_crop_step_transforms_boxes_and_pads_short_pages():
    sample, reason = crop_step(_step(3000, (100, 1500, 200, 1540)))
    assert reason == "ok" and sample.image.size == (VIEWPORT_W, VIEWPORT_H)
    (g,) = sample.gold_boxes
    ox, oy = sample.crop_origin
    assert g == (100 - ox, 1500 - oy, 200 - ox, 1540 - oy)
    # Page-sized container gets clipped to the viewport, not dropped.
    assert any(e.box == (0, 0, VIEWPORT_W, VIEWPORT_H) for e in sample.elements if not e.is_gold)

    short, reason = crop_step(_step(400, (10, 10, 50, 50)))
    assert reason == "ok" and short.crop_origin == (0, 0)
    assert short.image.getpixel((5, 600)) == (255, 255, 255)  # white padding below page


def test_crop_step_is_deterministic_per_uid():
    a, _ = crop_step(_step(5000, (100, 2500, 200, 2540), uid="x"), seed=0)
    b, _ = crop_step(_step(5000, (100, 2500, 200, 2540), uid="x"), seed=0)
    assert a.crop_origin == b.crop_origin


def test_crop_step_without_gold():
    step = _step(1000, (0, 0, 10, 10))
    step.gold = []
    assert crop_step(step) == (None, "no_gold_box")


# --------------------------------------------------------------------------- review fixes


def test_parse_bbox_rejects_non_finite():
    assert parse_bbox("nan,10,5,5") is None
    assert parse_bbox("0,0,inf,5") is None
    assert parse_bbox("-inf,0,5,5") is None


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        json.dumps({"tag": "a", "attributes": "{truncated"}),
        json.dumps({"tag": "a", "attributes": "[1, 2]"}),
    ],
)
def test_parse_candidate_malformed_returns_none(raw):
    assert parse_candidate(raw, is_gold=False) is None


def test_parse_candidate_accepts_dict_attributes():
    raw = json.dumps({"tag": "a", "attributes": {"bounding_box_rect": "1,2,3,4"}})
    assert parse_candidate(raw, is_gold=False).box == (1.0, 2.0, 4.0, 6.0)


def test_elements_over_padding_are_dropped():
    step = _step(400, (10, 10, 50, 50))
    step.negatives.append(Element("3", "div", (0, 500, 100, 540), False))  # below the page
    step.gold.append(Element("4", "a", (0, 600, 100, 640), True))
    sample, _ = crop_step(step)
    assert all(e.box[3] <= 400 for e in sample.elements)
    assert sample.gold_boxes == [(10, 10, 50, 50)]


def test_target_box_is_anchor_not_first_gold():
    step = _step(5000, (100, 2000, 200, 2030))
    big = Element("9", "div", (0, 1500, 1280, 2400), True)  # too tall to anchor on
    step.gold = [big] + step.gold
    sample, reason = crop_step(step)
    assert reason == "ok"
    ox, oy = sample.crop_origin
    assert sample.target_box == (100 - ox, 2000 - oy, 200 - ox, 2030 - oy)


def test_drop_reason_lists_every_gold_failure():
    step = _step(5000, (0, 0, 10, 10))
    step.gold = [
        Element("1", "div", (0, 0, 100, 900), True),
        Element("2", "div", (0, 4990, 100, 5100), True),
    ]
    assert crop_step(step) == (None, "target_larger_than_viewport,target_off_page")


def test_sample_history_is_a_copy_and_record_has_elements():
    step = _step(3000, (100, 1500, 200, 1540))
    step.history = ["[a] x -> CLICK"]
    sample, _ = crop_step(step)
    sample.history.append("y")
    assert step.history == ["[a] x -> CLICK"]
    rec = sample.to_record()
    assert rec["elements"] and rec["target_box"] == list(sample.target_box)
    json.dumps(rec)  # serialisable
