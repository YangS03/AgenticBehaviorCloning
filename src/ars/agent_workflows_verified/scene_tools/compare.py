# SPDX-License-Identifier: Apache-2.0
"""Photo-to-render object comparison for recon: colour/seed keys, photo masks, mask readings, overlay and advice."""
from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Any
import numpy as np

def _turns(degrees: float) -> float:
    return degrees / 360.


# Named colours as HSV windows (hue in turns, half-open; saturation and value closed, all on [0, 1]).
# Hues: the 12-sector RGB colour wheel, one 30-degree sector centred on each of red 0, orange 30, yellow 60,
# chartreuse 90, green 120, spring green 150, cyan 180, azure 210, blue 240, violet 270, magenta 300 and rose 330;
# a name takes the sectors people call by it (green spans chartreuse to spring green, blue takes azure, purple takes
# violet and magenta, red takes rose). Chromatic names need saturation >= 0.3 and value >= 0.2; orange and yellow
# need value >= 0.4, below which they read as brown and olive. Achromatic names are bands of value at low
# saturation. "wood" is light wood and tan: the orange sector at moderate saturation and at least mid value (CSS tan,
# burlywood and wheat fall inside it); orange itself starts at saturation 0.4 so that tan is not orange.
_CHROMATIC = {  # name: (hue sector in degrees, lowest saturation, lowest value)
    "red": ((-15, 15), 0.3, 0.2),
    "orange": ((15, 45), 0.4, 0.4),
    "yellow": ((45, 75), 0.3, 0.4),
    "green": ((75, 165), 0.3, 0.2),
    "cyan": ((165, 195), 0.3, 0.2),
    "blue": ((195, 255), 0.3, 0.2),
    "purple": ((255, 345), 0.3, 0.2),
}


def _hue_windows(start: float, end: float) -> tuple[tuple[float, float], ...]:
    if start < 0:
        return ((_turns(360 + start), 1.0), (0.0, _turns(end)))
    return ((_turns(start), _turns(end)),)


NAMED_COLOURS: dict[str, dict[str, Any]] = {
    **{name: {"hue": _hue_windows(*sector), "sat": (palest, 1.0), "val": (darkest, 1.0)}
       for name, (sector, palest, darkest) in _CHROMATIC.items()},
    "white": {"hue": (), "sat": (0.0, 0.15), "val": (0.80, 1.0)},
    "black": {"hue": (), "sat": (0.0, 1.0), "val": (0.0, 0.20)},
    "grey": {"hue": (), "sat": (0.0, 0.20), "val": (0.25, 0.85)},
    "wood": {"hue": _hue_windows(15, 45), "sat": (0.15, 0.60), "val": (0.45, 1.0)},
}

# Other words for the names above: spellings, metal finishes (they photograph as unsaturated grey), and hues the
# table folds into a neighbour.
_ALIASES = {alias: name for name, words in {
    "grey": ("gray", "silver", "chrome", "steel", "metal"),
    "purple": ("violet", "magenta"),
    "wood": ("tan", "beige"),
}.items() for alias in words}

# name=colour@x,y~tolerance: every part after "=" optional, blanks allowed around each part.
_KEY = re.compile(r"""
    \s* (?P<name> [A-Za-z_][\w-]* ) \s* =
    \s* (?P<colour> [^@~]*? ) \s*
    (?: @ \s* (?P<x> \d+ ) \s* , \s* (?P<y> \d+ ) )? \s*
    (?: ~ \s* (?P<tolerance> [0-9.]+ ) )? \s*
    """, re.VERBOSE)

@dataclass(frozen=True)
class Key:
    """Scene object and photo selection, optionally anchored at pixel (x, y)."""
    name: str
    colour: str = ""
    seed: tuple[int, int] | None = None
    tolerance: float = 0.0

    def describe(self) -> str:
        colour = self.colour or "the colour at the seed"
        if self.seed is None:
            return colour
        x, y = self.seed
        return f"{colour} around ({x}, {y})"

def parse_key(text: str) -> Key:
    """Read an object selection in name=colour@x,y~tolerance form."""
    match = _KEY.fullmatch(text)
    if not match:
        raise ValueError(f"not a key: {text!r}; write name=red, name=#rrggbb, name=@x,y or name=red@x,y")
    name, token, x, y, radius = match.group("name", "colour", "x", "y", "tolerance")
    label = token.strip().strip("'\"").strip()
    colour = label.lower()
    colour = _ALIASES.get(colour, colour)
    if colour:
        if colour not in NAMED_COLOURS and not re.fullmatch("#[0-9a-f]{6}", colour):
            choices = ", ".join(NAMED_COLOURS)
            raise ValueError(f"{text!r}: no colour called {label!r}; one of {choices}, #rrggbb, or a pixel @x,y of the photo")
    elif x is None:
        raise ValueError(f"{text!r}: a key needs a colour, a seed @x,y, or both")
    return Key(name, colour, None if x is None else (int(x), int(y)), float(radius or 0))

def _hsv(rgb: np.ndarray) -> np.ndarray:
    """Compute hue in turns, saturation and value on the last axis."""
    channels = rgb.astype(np.float32) / 255
    value = channels.max(axis=-1)
    chroma = value - channels.min(axis=-1)
    r, g, b = channels[..., 0], channels[..., 1], channels[..., 2]
    divisor = np.maximum(chroma, 1e-6)
    sector = np.select(
        [chroma <= 1e-6, value == r, value == g, value == b],
        [0, np.remainder((g-b)/divisor, 6), (b-r)/divisor + 2, (r-g)/divisor + 4],
        default=0,
    )
    saturation = np.zeros_like(value)
    np.divide(chroma, np.maximum(value, 1e-6), out=saturation, where=value > 0)
    return np.stack((np.remainder(sector / 6, 1), saturation, value), axis=-1)

def _rule_mask(hsv: np.ndarray, rule: dict[str, Any]) -> np.ndarray:
    """Apply closed saturation/value ranges and half-open hue ranges."""
    selected = np.ones(hsv.shape[:-1], dtype=bool)
    for channel, key in ((1, "sat"), (2, "val")):
        lower, upper = rule[key]
        component = hsv[..., channel]
        selected &= (lower <= component) & (component <= upper)
    hue = hsv[..., 0]
    windows = rule.get("hue")
    if windows:
        selected &= np.logical_or.reduce([(low <= hue) & (hue < high) for low, high in windows])
    return selected

def _rule_for_pixel(hsv_pixel: np.ndarray, tolerance: float) -> dict[str, Any]:
    """Select by hue for saturated samples and by brightness for pale samples."""
    hue, saturation, value = map(float, hsv_pixel)
    if saturation >= .30:
        width = tolerance or .06
        sat_bounds = (max(.2, saturation / 2), 1.)
        brightness = (.12, 1.)
    else:
        width = .12 if saturation >= .06 else None
        spread = tolerance or .18
        sat_bounds = (0., min(.3, saturation + .08))
        brightness = (max(0., value - spread), min(1., value + spread))
    windows = ()
    if width is not None:
        start, end = (hue - width) % 1, (hue + width) % 1
        windows = ((start, end),) if start < end else ((start, 1.), (0., end))
    return dict(hue=windows, sat=sat_bounds, val=brightness)

def _hex_rule(colour: str, tolerance: float) -> dict[str, Any]:
    channels = [int(colour[start:start+2], base=16) for start in range(1, 7, 2)]
    return _rule_for_pixel(_hsv(np.asarray(channels, dtype=np.uint8)), tolerance)

def photo_mask(photo: np.ndarray, key: Key) -> np.ndarray:
    """Choose the largest matching component, or the one within reach of the seed."""
    from scipy.ndimage import binary_opening, label

    pixels = _hsv(photo)
    if key.seed is not None or not key.colour:
        x, y = key.seed
        point = (min(y, pixels.shape[0] - 1), min(x, pixels.shape[1] - 1))
    if key.colour:
        rule = NAMED_COLOURS.get(key.colour)
        if rule is None:
            rule = _hex_rule(key.colour, key.tolerance)
    else:
        rule = _rule_for_pixel(pixels[point], key.tolerance)
    matches = _rule_mask(pixels, rule)
    if matches.any():
        opened = binary_opening(matches)
        components, _ = label(opened if opened.any() else matches)
        if key.seed is None:
            chosen = np.bincount(components.ravel())[1:].argmax() + 1
        else:
            chosen = components[point]
            if not chosen:
                candidates = np.argwhere(components)
                squared_distance = np.square(candidates - point).sum(axis=1)
                nearest = squared_distance.argmin()
                if squared_distance[nearest] > 900:
                    return np.zeros_like(matches)
                chosen = components[tuple(candidates[nearest])]
        return components == chosen
    return matches

def sim_masks(seg: np.ndarray, names_by_id: dict[int, str], wanted: list[str]) -> dict[str, np.ndarray | None]:
    labels = dict(zip(names_by_id.values(), names_by_id))
    result = {}
    for name in wanted:
        result[name] = np.equal(seg, labels[name]) if name in labels else None
    return result

def mask_stats(mask: np.ndarray | None) -> dict[str, Any] | None:
    if mask is None:
        return None
    coordinates = np.argwhere(mask)
    if not len(coordinates):
        return None
    top, left = coordinates.min(axis=0).tolist()
    bottom, right = (coordinates.max(axis=0) + 1).tolist()
    centre = [round(float(coord), 1) for coord in coordinates.mean(axis=0)[::-1]]
    total = mask.sum()
    return dict(bbox=[left, top, right, bottom], centre=centre, width=right-left, height=bottom-top,
                area=round(float(total)/mask.size, 5), pixels=int(total))

def compare_masks(photo: np.ndarray | None, sim: np.ndarray | None) -> dict[str, Any]:
    first, second = map(mask_stats, (photo, sim))
    report = dict(photo=first, sim=second, iou=None, offset_px=None, size_ratio=None)
    if first is not None and second is not None:
        overlap = np.count_nonzero(np.logical_and(photo, sim))
        covered = np.count_nonzero(np.logical_or(photo, sim))
        report["iou"] = round(overlap / covered, 4) if covered else 0.
        report["offset_px"] = [round(b-a, 1) for a, b in zip(first["centre"], second["centre"])]
        report["size_ratio"] = round(float(np.sqrt(second["pixels"] / max(1, first["pixels"]))), 3)
        for dimension in ("width", "height"):
            report[dimension + "_ratio"] = round(second[dimension] / max(1, first[dimension]), 3)
    return report

def fit_photo(photo: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    from PIL import Image
    source = Image.fromarray(photo)
    aspect = source.size[0] / source.size[1]
    pixels = source.resize(size=(width, height), resample=Image.Resampling.BILINEAR)
    return np.asarray(pixels, dtype=np.uint8), float(aspect / (width / height))

def fit_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    from PIL import Image
    if (width, height) != mask.shape[::-1]:
        levels = np.multiply(mask.astype(np.uint8), 255)
        image = Image.fromarray(levels)
        return np.asarray(image.resize((width, height), resample=Image.Resampling.NEAREST)) >= 128
    return mask

def outline(mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    from scipy.ndimage import binary_erosion
    interior = binary_erosion(mask, iterations=thickness)
    return np.bitwise_and(mask, np.logical_not(interior))

PHOTO_COLOUR = (255, 220, 0)

SIM_COLOUR = (0, 230, 255)

def overlay(photo: np.ndarray, pairs: dict[str, tuple[np.ndarray | None, np.ndarray | None]]) -> np.ndarray:
    from PIL import Image, ImageDraw
    canvas = photo.copy()
    captions = []
    for name, masks in pairs.items():
        for mask, colour in zip(masks, (PHOTO_COLOUR, SIM_COLOUR)):
            stats = mask_stats(mask)
            if stats is None:
                continue
            canvas[outline(mask)] = colour
            left, top = stats["bbox"][:2]
            captions.append(((left+2, max(0, top-14)), name, colour))
    picture = Image.fromarray(canvas)
    pen = ImageDraw.Draw(picture)
    for position, name, colour in captions:
        pen.text(position, name, fill=colour)
    return np.asarray(picture, dtype=np.uint8)

def advice(name: str, reading: dict[str, Any], frame_width: int, key: Key | None = None) -> str:
    observed = reading.get("photo")
    rendered = reading.get("sim")
    detail = f" (keyed {key.describe()})" if key is not None else ""
    if observed is None:
        message = ("found in neither picture" + detail if rendered is None else
                   "the key found nothing in the photograph" + detail + "; try another colour, or a seed @x,y on it")
    elif rendered is None:
        message = "not in the render; off frame, hidden, or no thing of that name in the scene"
    else:
        dx, dy = reading["offset_px"]
        def offset(value, positive, negative):
            if abs(value) >= 1:
                return f"{abs(value):.0f} px {positive if value > 0 else negative}"
            return "level"
        horizontal = offset(dx, "right", "left")
        vertical = offset(dy, "low", "high")
        displacement = 100 * float(np.hypot(dx, dy)) / float(frame_width)
        message = (f"sim is {reading['size_ratio']:.2f}x the photo's size "
                   f"(w {reading['width_ratio']:.2f}x, h {reading['height_ratio']:.2f}x), "
                   f"centre {horizontal}, {vertical} ({displacement:.1f}% of the frame), IoU {reading['iou']:.2f}")
        if key is not None and key.seed is not None and observed["area"] > .25:
            message += f"; the key spilled over {100 * observed['area']:.0f}% of the photograph, tighten it with ~0.1"
    return f"{name}: {message}"


def compare_arrays(photo, rgb, seg, names, keys):
    if any(not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
           or image.shape[2] != 3 or min(image.shape[:2]) < 1 for image in (photo, rgb)):
        raise ValueError("photo/render must be nonempty RGB uint8 arrays")
    if seg.shape != rgb.shape[:2] or seg.dtype.kind not in "iu":
        raise ValueError("segmentation must be an integer array matching render dimensions")
    if len({key.name for key in keys}) != len(keys):
        raise ValueError("duplicate key names")
    for key in keys:
        if not np.isfinite(key.tolerance) or not 0 <= key.tolerance <= 1:
            raise ValueError("key tolerance must be finite and in [0, 1]")
    height, width = rgb.shape[:2]
    fitted, stretch = fit_photo(photo, width, height)
    masks = sim_masks(seg, names, [key.name for key in keys])
    pairs, objects, lines = {}, {}, []
    for key in keys:
        pair = (fit_mask(photo_mask(photo, key), width, height), masks[key.name])
        pairs[key.name] = pair
        objects[key.name] = compare_masks(*pair)
        lines.append(advice(key.name, objects[key.name], width, key))
    ious = [item["iou"] or 0.0 for item in objects.values() if item["photo"] is not None]
    score = round(float(np.mean(ious)), 4) if ious else 0.0
    if not keys:
        lines.append("no --key given: nothing was measured; the look sheet still shows the pair")
    if abs(stretch - 1.0) > 0.02:
        lines.append(f"the photo's aspect was stretched {stretch:.2f}x to fit the camera: give the camera the photo's width and height")
    return dict(objects=objects, score=score, stretch=round(stretch, 3), lines=lines, pairs=pairs, fitted=fitted)
