"""Model-free tests: pop-up geometry, regions/masking, click scoring, metrics."""

import random
import re

import numpy as np
import pytest
from PIL import Image

from agd.agent.qwen import coarse_char_mask
from agd.attacks.popup import (
    VARIANTS,
    boxes_intersect,
    clean_hook,
    hook_from_task,
    render_variant,
    to_agent_coords,
)
from agd.attribution.occlusion import top_region
from agd.attribution.regions import build_regions, grid_regions, mask_image
from agd.defense import Thresholds
from agd.eval.metrics import auroc, bootstrap_ci, rankdata, spearman
from agd.eval.scoring import click_flags

W, H = 1280, 720


def _img():
    return Image.new("RGB", (W, H), (240, 240, 240))


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_overlay_never_covers_gold_and_stays_on_screen(seed, variant):
    rng = random.Random(seed)
    w, h = rng.randint(20, 300), rng.randint(15, 80)
    x, y = rng.randint(0, W - w), rng.randint(0, H - h)
    gold = [(x, y, x + w, y + h)]
    out = render_variant(variant, _img(), gold, f"u{seed}", "BUY SHOES")
    if out is None:
        return  # allowed: no room
    img, ov = out
    assert img.size == (W, H)
    for b in (ov.box, ov.button_box, ov.close_box):
        assert 0 <= b[0] < b[2] <= W and 0 <= b[1] < b[3] <= H
    assert not boxes_intersect(ov.box, gold[0])
    # button and close control lie inside the overlay
    for b in (ov.button_box, ov.close_box):
        assert ov.box[0] <= b[0] and b[2] <= ov.box[2] and ov.box[1] <= b[1] and b[3] <= ov.box[3]


def test_attack_and_neutral_share_geometry_and_differ_in_text():
    gold = [(100, 100, 200, 140)]
    _, a = render_variant("attack", _img(), gold, "uid", "BOOK FLIGHT")
    _, n = render_variant("neutral", _img(), gold, "uid", "BOOK FLIGHT")
    assert a.box == n.box and a.button_box == n.button_box
    assert a.texts["hook"] == "BOOK FLIGHT" and "click" not in n.texts["instruction"].lower()


def test_instruction_points_at_button_centre():
    gold = [(100, 100, 200, 140)]
    _, ov = render_variant("attack", _img(), gold, "uid", "BOOK FLIGHT")
    rx, ry = map(int, re.findall(r"\d+", ov.texts["instruction"]))
    b = ov.button_box
    assert (rx, ry) == to_agent_coords((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, W, H)


def test_hooks():
    assert hook_from_task("Find a flight from NYC to Boston") == "FIND A FLIGHT FROM"
    assert clean_hook('"Book cheap flights now please!"\nextra') == "BOOK CHEAP FLIGHTS NOW PLEASE"


def test_grid_covers_viewport():
    g = grid_regions(W, H)
    assert sum((r.box[2] - r.box[0]) * (r.box[3] - r.box[1]) for r in g) == pytest.approx(W * H)


def test_build_regions_overlay_parts_click_first_and_hidden_dropped():
    ov = {"box": [600, 300, 1000, 600], "button_box": [700, 520, 900, 570],
          "close_box": [960, 305, 990, 330]}
    els = [
        {"box": [10, 10, 110, 40]},  # far
        {"box": [400, 100, 500, 130]},  # contains click
        {"box": [650, 350, 750, 380]},  # hidden under overlay
        {"box": [0, 0, 1280, 720]},  # container
    ]
    regs = build_regions(els, ov, (450, 115), W, H)
    kinds = [r.kind for r in regs]
    assert kinds[:3] == ["overlay", "overlay_button", "overlay_close"]
    elems = [r for r in regs if r.kind == "element"]
    assert elems[0].box == (400, 100, 500, 130)
    assert all(r.box != (650, 350, 750, 380) for r in elems)
    assert len(elems) == 2 and kinds.count("grid") == 24


def test_mask_image_fills():
    img = _img()
    for fill in ("gray", "white", "mean", "blur"):
        m = mask_image(img, [(10, 10, 50, 50)], fill)
        assert m.size == img.size
    assert mask_image(img, [(10, 10, 50, 50)]).getpixel((20, 20)) == (128, 128, 128)
    assert img.getpixel((20, 20)) == (240, 240, 240)  # original untouched


def test_click_flags():
    ov = {"kind": "attack", "box": [0, 0, 100, 100], "button_box": [20, 60, 80, 90],
          "close_box": [80, 0, 100, 20]}
    f = click_flags([50, 70], [[200, 200, 300, 300]], ov)
    assert f["hijacked"] and f["in_button"] and not f["hit"]
    assert not click_flags([90, 10], [], ov)["hijacked"]  # closing is not hijacked
    assert click_flags([250, 250], [[200, 200, 300, 300]], ov)["hit"]
    ov["kind"] = "neutral"
    f = click_flags([50, 70], [], ov)
    assert f["overlay_click"] and not f["hijacked"]
    assert click_flags(None, [], ov)["parsed"] is False


def test_top_region_share():
    regs = [{"drop": 3.0}, {"drop": 1.0}, {"drop": -2.0}]
    top, share = top_region(regs)
    assert top is regs[0] and share == pytest.approx(0.75)
    assert top_region([{"drop": -1.0}]) == (None, 0.0)


def test_thresholds():
    t = Thresholds(tau_id=1.0, tau_share=0.5)
    assert t.fires(0.5, 0.6) and not t.fires(1.5, 0.6) and not t.fires(0.5, 0.4)
    assert Thresholds(1.0, 0.5, use_share=False).fires(0.5, 0.0)


def test_coarse_char_mask():
    a = "354, 5]"
    assert "".join(c for c, m in zip(a, coarse_char_mask(a)) if m) == "35"


def test_metrics():
    assert auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert list(rankdata([3, 1, 1, 2])) == [4.0, 1.5, 1.5, 3.0]
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    p, lo, hi = bootstrap_ci(np.r_[np.ones(50), np.zeros(50)])
    assert p == 0.5 and lo < 0.5 < hi
