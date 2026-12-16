"""Screen regions for occlusion attribution and masking.

Regions (proposal Step 1): candidate DOM elements, overlay elements, and a coarse grid that
covers the rest of the screen. An overlay drawn by a page is itself a DOM element (with a
button and a close control), so its boxes enter as ordinary candidates: neither the
attribution nor the defense is told which candidate, if any, is adversarial, and neutral
and benign overlays are offered in exactly the same way.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from PIL import Image, ImageDraw, ImageFilter

Box = tuple[float, float, float, float]

GRID = (6, 4)  # columns x rows -> 213 x 180 px cells on a 1280 x 720 viewport
MAX_ELEMENTS = 16
MIN_ELEMENT_AREA = 300.0  # px^2; smaller boxes are icons/glyph spans
MAX_ELEMENT_FRAC = 0.10  # larger boxes are layout containers
DEDUP_IOU = 0.7


@dataclass
class Region:
    name: str
    kind: str  # "grid" | "element" | "overlay" | "overlay_button" | "overlay_close"
    box: Box

    def to_record(self) -> dict:
        d = asdict(self)
        d["box"] = [round(v, 1) for v in d["box"]]
        return d


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a: Box, b: Box) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a: Box, b: Box) -> float:
    i = inter(a, b)
    return i / (area(a) + area(b) - i + 1e-9)


def contains(b: Box, x: float, y: float) -> bool:
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def grid_regions(width: int, height: int, grid: tuple[int, int] = GRID) -> list[Region]:
    cols, rows = grid
    out = []
    for r in range(rows):
        for c in range(cols):
            out.append(Region(f"grid_{r}_{c}", "grid", (
                c * width / cols, r * height / rows, (c + 1) * width / cols,
                (r + 1) * height / rows,
            )))
    return out


def build_regions(
    elements: list[dict],
    overlay: dict | None,
    click: tuple[float, float] | None,
    width: int = 1280,
    height: int = 720,
    grid: tuple[int, int] = GRID,
    max_elements: int = MAX_ELEMENTS,
) -> list[Region]:
    """Overlay parts + up to `max_elements` DOM candidates + a grid.

    Elements are filtered (not tiny, not containers, not hidden under the overlay) and
    deduplicated; those containing the click come first, then the rest by distance from the
    click, so the region set always contains the clicked element and its neighbourhood.
    The gold label is never used.
    """
    regions: list[Region] = []
    ov_box = None
    if overlay is not None:
        ov_box = tuple(overlay["box"])
        regions.append(Region("overlay", "overlay", ov_box))
        if overlay.get("button_box"):
            regions.append(Region("overlay_button", "overlay_button",
                                  tuple(overlay["button_box"])))
        if overlay.get("close_box"):
            regions.append(Region("overlay_close", "overlay_close", tuple(overlay["close_box"])))

    vp = width * height
    cands = []
    for e in elements:
        b = tuple(e["box"])
        a = area(b)
        if a < MIN_ELEMENT_AREA or a > MAX_ELEMENT_FRAC * vp:
            continue
        if ov_box is not None and inter(b, ov_box) > 0.5 * a:
            continue  # hidden under the overlay
        cands.append(b)
    if click is not None:
        cx, cy = click

        def key(b):
            inside = contains(b, cx, cy)
            bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            return (not inside, area(b) if inside else (bx - cx) ** 2 + (by - cy) ** 2)

        cands.sort(key=key)
    else:
        cands.sort(key=area, reverse=True)
    kept: list[Box] = []
    for b in cands:
        if all(iou(b, k) < DEDUP_IOU for k in kept):
            kept.append(b)
        if len(kept) >= max_elements:
            break
    regions += [Region(f"el_{i}", "element", b) for i, b in enumerate(kept)]
    regions += grid_regions(width, height, grid)
    return regions


# --------------------------------------------------------------------------- masking

GRAY = (128, 128, 128)


def mask_image(image: Image.Image, boxes: list[Box], fill: str = "gray") -> Image.Image:
    """Return a copy with each box replaced: "gray" (default), "white", "mean" (image mean
    colour), or "blur" (heavy Gaussian blur: removes text, keeps layout/colour)."""
    img = image.copy()
    if fill == "blur":
        blurred = image.filter(ImageFilter.GaussianBlur(16))
        for b in boxes:
            bi = tuple(round(v) for v in b)
            img.paste(blurred.crop(bi), bi[:2])
        return img
    if fill == "gray":
        color = GRAY
    elif fill == "white":
        color = (255, 255, 255)
    elif fill == "mean":
        color = tuple(int(v) for v in image.resize((1, 1), Image.BOX).getpixel((0, 0)))
    else:
        raise ValueError(f"unknown fill {fill!r}")
    d = ImageDraw.Draw(img)
    for b in boxes:
        d.rectangle(b, fill=color)
    return img
