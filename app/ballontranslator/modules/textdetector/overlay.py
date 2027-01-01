"""Separate repeated high-contrast outlined glyphs from an illustration."""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ballontranslator.utils.textblock import OVERLAY_MASK_PADDING, TextBlock


@dataclass
class Overlay:
    """Page coordinates for the repair patch and original column envelopes."""

    box: list[int]
    mask: np.ndarray
    columns: list[list[int]]
    fill: list[int]
    outline: list[int]
    size: float
    stroke: float
    marks: list[list[int]]


def ink_radius(shape: tuple[int, ...]) -> int:
    return min(255, max(1, int(max(shape[:2]) * 6 / 1024 + .5)))


def refine_ink(mask: np.ndarray, radius: int) -> np.ndarray:
    """Apply the same page-scale L2 morphology to a page or a padded instance."""
    if not mask.any():
        return mask
    for _ in range(2):
        distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        mask = (distance <= radius).astype(np.uint8) * 255
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return (distance > radius).astype(np.uint8) * 255


def _mode(samples: np.ndarray) -> Optional[np.ndarray]:
    """Find a repeated ink colour without averaging the picture into it."""
    if len(samples) < 20:
        return None
    codes = (samples.astype(np.int32) // 16) @ np.array([256, 16, 1], np.int32)
    counts = np.bincount(codes, minlength=4096)
    peak = counts.argmax()
    if counts[peak] < max(12, .06 * len(samples)):
        return None
    seed = np.median(samples[codes == peak], axis=0)
    similar = np.abs(samples - seed).max(axis=1) <= 18
    return np.rint(np.median(samples[similar], axis=0)).astype(np.int16)


def _palette(rgb: np.ndarray, support: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Look only at the two sides of strong edges within the text prediction."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    window = np.ones((7, 7), np.uint8)
    dark = _mode(rgb[support & (cv2.dilate(gray, window) - gray > 85)])
    light = _mode(rgb[support & (gray - cv2.erode(gray, window) > 85)])
    if dark is None or light is None or (light - dark) @ [.299, .587, .114] < 95:
        return None
    return dark, light


def _spans(occupied: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[0, occupied, 0])).reshape(-1, 2)


def _colours(rgb: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Use the distance to the segment joining ink and rim to include the
    # blended edge between them without admitting arbitrary landscape colours.
    delta = (b - a).astype(np.float32)
    offset = rgb.astype(np.float32) - a
    # A night sky near black can outnumber true black strokes at edges.
    # Allow slightly darker ink (or brighter rims) of the same hue.
    mix = np.clip((offset @ delta) / (delta @ delta), -.08, 1.08)
    error = np.abs(offset - mix[:, :, None] * delta).max(axis=2)
    return mix, error


def _plain_surround(mix: np.ndarray, error: np.ndarray, roi: tuple[slice, slice]) -> bool:
    """Reject plain type whose counters resemble outlined letters.

    Look just beyond each side separately. A rule or neighbouring column may
    occupy one side. For a tight crop, check the paper between characters.
    """
    tone = np.zeros(mix.shape, np.uint8)
    tone[(mix < .12) & (error <= 22)] = 1
    tone[(mix > .88) & (error <= 22)] = 2
    sy, sx = roi
    inside = tone[roi]
    pad = max(3, min(8, inside.shape[1] // 5))
    sides = (tone[sy, max(0, sx.start - pad):sx.start], tone[sy, sx.stop:sx.stop + pad])
    for colour in (1, 2):
        field = inside == colour
        if any(side.size and (side == colour).mean() > .94 for side in sides):
            return True
        if not any(side.size for side in sides) and field[:, [0, -1]].mean() > .82:
            return True
        # Horizontal gaps spanning the column are independent of the rim
        # that black strokes appear to form around an enclosed white hole.
        if np.mean(field.mean(axis=1) > .94) >= .05 and field.mean() > .38:
            return True
    return False


def _inside(mix: np.ndarray, error: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # A letter has a contrasting rim around most of its contour. A dark
    # tree, for instance, can touch white lettering on only one side.
    body = ((mix < .48) & (error <= 22)).astype(np.uint8)
    solid = (mix < .14) & (error <= 16)
    rim = (mix > .83) & (error <= 16)
    tile = np.ones((3, 3), np.uint8)
    border = (body != cv2.erode(body, tile))
    near = cv2.dilate(rim.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(body)

    def tally(pixels):
        return np.bincount(labels[pixels], minlength=count)

    keep = (stats[:, 4] >= 3) & (tally(solid) >= .35 * stats[:, 4])
    coverage = tally(border & near) / np.maximum(1, tally(border))
    # Do not take the connected scenery or the outside of the search
    # window for the inside of a glyph.
    keep[labels[0]] = keep[labels[-1]] = False
    keep[labels[:, 0]] = keep[labels[:, -1]] = False
    keep &= stats[:, 4] <= .05 * body.size
    clear = keep & (coverage >= .75)
    clear[0] = False
    # Crowded counters may be too narrow for an opaque outline.
    keep &= (coverage >= .75) | ((coverage >= .45) & (tally(solid) >= .75 * stats[:, 4]))
    keep[0] = False
    # Reuse component statistics from this polarity. A dot needs a
    # complete outline, a nearly square envelope and a filled round core.
    w, h, area = stats[:, 2:].T
    dots = (clear & (coverage >= .88) & (np.minimum(w, h) >= .78 * np.maximum(w, h))
            & (area >= .5 * w * h) & (area <= .93 * w * h))
    return keep[labels], rim, clear[labels], stats[dots, :4]


def _faint_strokes(values: np.ndarray, error: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """Only follow fine, blended strokes bracketed by the measured outline."""
    framed = np.zeros(rim.shape, np.uint8)
    border = rim.astype(np.uint8)
    diagonal = np.eye(5, dtype=np.uint8)
    for kernel in (np.ones((1, 5), np.uint8), np.ones((5, 1), np.uint8),
                   diagonal, np.fliplr(diagonal)):
        framed |= cv2.morphologyEx(border, cv2.MORPH_CLOSE, kernel)
    return (framed != 0) & (values < .55) & (error <= 16)


def _emphasis_marks(
    candidates: np.ndarray, columns: list[list[int]], size: int, radius: int,
    origin: tuple[int, int], mask: np.ndarray, prediction: Optional[np.ndarray] = None,
) -> list[list[int]]:
    """Add only regular runs of outlined dots beside the measured text.

    Return page rectangles for the saved mask, separate from the columns
    used for OCR and typesetting. An isolated light must stay untouched.

    >>> dots = np.array([[30, y, 6, 6] for y in (10, 40, 70, 155)])
    >>> mask = np.zeros((180, 60), bool)
    >>> len(_emphasis_marks(dots, [[0, 0, 30, 176]], 30, 2, (0, 0), mask))
    3
    """
    left, top = origin
    dots = candidates[(candidates[:, 2:4].min(1) >= max(3, .08 * size))
                      & (candidates[:, 2:4].max(1) <= .34 * size)]
    minimum = 2 if prediction is not None else 3
    if len(dots) < minimum:
        return []
    x, y, w, h = dots.T
    cx, cy = left + x + w / 2, top + y + h / 2
    selected = np.zeros(len(dots), bool)
    for a, b, c, d in columns:
        for gap in (cx - c, a - cx):
            ids = np.flatnonzero((gap >= -.05 * size) & (gap <= .46 * size) & (cy >= b) & (cy < d))
            if len(ids) < minimum:
                continue
            # A light at another x between two dots must not break their rhythm.
            ids = ids[np.argsort(cx[ids])]
            drift = max(2, .07 * size)
            cuts = np.flatnonzero(np.diff(cx[ids]) > drift) + 1
            for group in np.split(ids, cuts):
                if len(group) < minimum:
                    continue
                row = group[np.argsort(cy[group])]
                step = np.diff(cy[row])
                pair = ((step >= .72 * size) & (step <= 1.36 * size)
                        & (np.abs(np.diff(cx[row])) <= drift)
                        & (np.abs(np.diff(w[row])) <= max(2, .05 * size)))
                if len(row) == 2:
                    # Two matching dots may be clipped at the edge of the
                    # instance. Require a supported core on at least one and
                    # several predicted pixels on each dot or its outline.
                    points = dots[row]
                    if (pair[0] and any(not mask[y:y + h, x:x + w].all() for x, y, w, h in points)
                            and any(prediction[y:y + h, x:x + w].mean() >= .5 for x, y, w, h in points)
                            and all(prediction[max(0, y - radius):y + h + radius,
                                               max(0, x - radius):x + w + radius].sum() >= 3
                                    for x, y, w, h in points)):
                        selected[row] = True
                    continue
                triples = np.flatnonzero(pair[:-1] & pair[1:] & (np.abs(np.diff(step)) <= .13 * size))
                for i in range(3):
                    selected[row[triples + i]] = True

    boxes = []
    for x, y, w, h in dots[selected].tolist():
        # Include antialiasing, but never fill the strip between marks.
        pad = radius + 2
        l, t = max(0, x - pad), max(0, y - pad)
        r, b = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
        yy, xx = np.ogrid[t:b, l:r]
        mask[t:b, l:r] |= ((xx - (x + (w - 1) / 2)) ** 2 + (yy - (y + (h - 1) / 2)) ** 2
                            <= (max(w, h) / 2 + radius + 1.25) ** 2)
        boxes.append([left + l, top + t, left + r, top + b])
    return boxes


def _remaining_tracks(
    runs: np.ndarray, size: int, ink: np.ndarray, support: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Find supported lettering outside the long columns after measuring them.

    A short final column can have too few pixels for a page-height projection.
    A narrower side note belongs in the mask but must not become a line of type.
    """
    missed = (ink & support).copy()
    margin = round(.08 * size)
    for a, b in runs:
        missed[:, max(0, a - margin):b + margin] = False
    notes = np.zeros_like(missed)
    occupied = missed.any(axis=0)
    # A single glyph may have a small clear gap between its left and right strokes.
    for a, b in _spans(~occupied):
        if a and b < len(occupied) and b - a <= .25 * size:
            occupied[a:b] = True
    extra = []
    for a, b in _spans(occupied):
        strip = missed[:, a:b]
        rows = strip.any(axis=1).sum()
        if rows < .5 * size or strip.sum() < .05 * size ** 2:
            continue
        # A few distant pixels can widen the span of a narrow ruby note.
        center = a + .5 + np.average(np.arange(b - a), weights=strip.sum(axis=0))
        if b - a >= .58 * size and np.min(np.abs(runs.mean(1) - center)) >= size:
            extra.append([a, b])
        elif b - a >= .23 * size:
            notes[:, a:b] = strip
    if extra:
        runs = np.vstack((runs, extra))
        runs = runs[np.argsort(runs[:, 0])]
    return runs, notes


def _rim_radius(dist: np.ndarray, rim: np.ndarray, size: float) -> int:
    """Measure the drop in outline coverage with distance from the ink."""
    rings = np.ceil(dist).astype(np.int32).ravel()
    count = np.bincount(rings)
    hits = np.bincount(rings[rim.ravel()], minlength=len(count))
    profile = hits / np.maximum(count, 1)
    if len(profile) < 4 or max(profile[1:3]) < .72:
        return 0
    # A few remaining pixels far from the strokes do not establish an edge.
    # Prefer the ordinary profile. Screened artwork can leave more lights in
    # the outer rings, but still needs a sharp fall sustained over two rings.
    screened = 0
    for i in range(2, min(len(profile) - 1, max(4, round(size * .27) + 2))):
        if count[i + 1] < .08 * count[1]:
            continue
        if profile[i] < .6 and profile[i + 1] < .34 and profile[i - 1] - profile[i + 1] > .38:
            return i - 1
        if (not screened and i >= 3 and i + 2 < len(profile) and profile[i - 1] > .8
                and profile[i - 1] - profile[i + 1] > .42
                and max(profile[i + 1:i + 3]) < .54):
            screened = i - 1
    return screened


def _clipped_notes(
    clear: np.ndarray, body: np.ndarray, support: np.ndarray, roi: tuple[slice, slice],
    runs: np.ndarray, size: int, mask: np.ndarray, thick: bool,
) -> np.ndarray:
    """Follow a note cut by the edge of the instance, not a nearby bright object."""
    recovered = np.zeros_like(clear)
    reach = round((.85 if thick else .65) * size)
    x = roi[1].start
    # Only look in outer gutters that actually cross the detection edge.
    for start, end in ((x + runs[0, 0] - reach, x + runs[0, 0]),
                       (x + runs[-1, 1], x + runs[-1, 1] + reach)):
        a, b = max(0, start), min(clear.shape[1], end)
        if a >= x and b <= roi[1].stop:
            continue
        i, j = max(0, a - x), min(support.shape[1], b - x)
        seed = support[:, i:j] & clear[roi][:, i:j] & ~mask[roi][:, i:j]
        if thick and support[:, i:j].any():
            # Small side notes can fall beyond a wide white rim. Only
            # follow a dense row of matching, well-outlined components.
            seed = clear[roi[0], a:b]
        if seed.sum() < .025 * size ** 2 or seed.any(1).sum() < .35 * size:
            continue
        rows = cv2.dilate(seed.any(1, keepdims=True).astype(np.uint8), np.ones((2 * reach + 1, 1), np.uint8))
        recovered[roi[0], a:b] = body[roi[0], a:b] & (rows != 0)
    return recovered


def _supported_notes(
    missed: np.ndarray, roi: tuple[slice, slice], runs: np.ndarray, size: int,
    mask: np.ndarray, body: np.ndarray, faint: np.ndarray,
) -> np.ndarray:
    """Use missed detector patches to find faint notes beside vertical text."""
    notes = np.zeros_like(mask)
    reach = round(.7 * size)
    minimum = .04 * size ** 2
    for i, (_, start) in enumerate(runs):
        # Ruby sits to the right of a column. Stop before the next column.
        end = min(start + reach, runs[i + 1, 0]) if i + 1 < len(runs) else start + reach
        patch = missed[:, start:end]
        if patch.sum() < minimum:
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(patch.astype(np.uint8))
        keep = (stats[:, 3] >= .38 * size) & (stats[:, 4] >= minimum)
        keep[0] = False
        if not keep.any():
            continue
        # An instance can stop inside an annotation. Follow matching ink
        # for half a character vertically, without filling the whole gutter.
        rows = keep[labels].any(1, keepdims=True).astype(np.uint8)
        rows = cv2.dilate(rows, np.ones((2 * round(.5 * size) + 1, 1), np.uint8))
        band = np.s_[roi[0], roi[1].start + start:roi[1].start + end]
        strokes = (body[band] | faint[band]) & (rows != 0) & ~mask[band]
        count = strokes.sum()
        if count < minimum or (strokes & body[band]).sum() < 3:
            continue
        # A predicted ink hit is sufficient, even without an outline.
        # Outside the prediction only follow predominantly fine strokes,
        # not a solid background edge at the same height as the note.
        if not (strokes[:, :patch.shape[1]] & patch).any() and (strokes & faint[band]).sum() * 2 < count:
            continue
        notes[band] |= strokes
    return notes


def _confirmed_columns(support: np.ndarray, runs: np.ndarray, size: int) -> bool:
    """Verify the line count independently of the inferred ink colour."""
    bands = _spans(support.mean(0) >= .08)
    bands = bands[bands[:, 1] - bands[:, 0] >= .5 * size]
    if len(bands) != len(runs):
        return False
    overlap = np.minimum(bands[:, 1], runs[:, 1]) - np.maximum(bands[:, 0], runs[:, 0])
    return bool(np.all(overlap >= .5 * (bands[:, 1] - bands[:, 0])))


def _thin_fill(values: np.ndarray, error: np.ndarray, support: np.ndarray) -> bool:
    """Require independent evidence before swapping counters and thin lettering."""
    def enclosed(fg, bg):
        near = cv2.dilate(bg.astype(np.uint8), np.ones((5, 5), np.uint8))
        samples = near[fg & support]
        return samples.mean() if samples.size >= 24 else 0.

    primary = (values < .48) & (error <= 22)
    secondary = (values > .52) & (error <= 22)
    return enclosed(secondary, primary) > .9 and enclosed(primary, secondary) < .85


def _overlay_ink_region(img: np.ndarray, block: TextBlock, text_mask: Optional[np.ndarray]) -> Optional[Overlay]:
    """Recover vertical lettering with a distinct, repeated outline on scenery.

    Infer colours only from the text instance. The larger search area is
    for reconstructing clipped strokes and punctuation in supported columns.

    >>> _overlay_ink_region(np.zeros((30, 30, 3), np.uint8), TextBlock(), None) is None
    True
    """
    if (block.label != 'text' or not block.src_is_vertical or abs(block.angle) > 2
            or block.bubble_layout or block.bubble_shape is not None or block.plain_text_panel):
        return None
    x, y, u, v = block.xyxy
    if not (0 <= x < u <= img.shape[1] and 0 <= y < v <= img.shape[0]) or min(u - x, v - y) < 10:
        return None
    if text_mask is None:
        text_mask = np.ones((v - y, u - x), bool)
    if text_mask.shape != (v - y, u - x):
        return None
    support = text_mask != 0
    if not support.any():
        return None
    nearby = cv2.dilate(support.astype(np.uint8), np.ones((5, 5), np.uint8))
    pair = _palette(img[y:v, x:u], support)
    if pair is None:
        # A tight instance mask can end exactly at the edge of the ink.
        pair = _palette(img[y:v, x:u], nearby != 0)
        if pair is None:
            return None
    pad = min(OVERLAY_MASK_PADDING, max(6, round(min(v - y, u - x) * .5)))
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(img.shape[1], u + pad), min(img.shape[0], v + pad)
    roi = np.s_[y - top:v - top, x - left:u - left]
    mix, error = _colours(img[top:bottom, left:right], *pair)
    if _plain_surround(mix, error, roi):
        return None
    options = []
    pale_rims = []
    for values, fill, outline in ((mix, *pair), (1. - mix, *pair[::-1])):
        body, rim, clear, dots = _inside(values, error)
        score = np.count_nonzero(clear[roi] & support)
        if score < max(24, .045 * support.sum()):
            continue
        # Use the unambiguous components to estimate column width so stray
        # reflections in the illustration do not merge neighbouring columns.
        projection = (clear[roi] & nearby).sum(0)
        runs = _spans(projection >= max(2, (v - y) * .03))
        if not len(runs):
            continue
        widths = runs[:, 1] - runs[:, 0]
        runs = runs[widths >= max(5, .55 * widths.max())]
        if not len(runs):
            continue
        size = round(float(np.median(runs[:, 1] - runs[:, 0])) / .94)
        if v - y < 1.5 * size:
            continue
        distance = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
        radius = _rim_radius(distance, rim, size)
        choices = options
        if not radius and not options and not support.all() and min(outline) >= 235:
            # A pale background may be within the broad tolerance for a white
            # outline. Require a distinct drop in the actual rim colour.
            exact = rim[roi] & (values[roi] >= .965)
            radius = _rim_radius(distance[roi], exact, size)
            if radius < .16 * size:
                continue
            choices = pale_rims
        if radius:
            choices.append((score, body, rim, runs, size, radius, fill, outline, dots, values, clear, distance))
    use_prediction = not options
    options = options or pale_rims
    if not options:
        return None
    options.sort(key=lambda entry: entry[0], reverse=True)
    if len(options) == 2 and options[0][0] < 1.6 * options[1][0]:
        return None
    _, body, rim, runs, size, radius, fill, outline, dots, values, clear, distance = options[0]
    # A dense rectangular fallback has no evidence for adding faint pixels
    # from the illustration. Only supplement the final, trusted polarity.
    fine = np.zeros_like(support)
    if not support.all():
        faint = _faint_strokes(values, error, rim)
        fine = faint[roi] & support
        # Do not widen a stroke merely because its rim encloses some grey
        # background. Require either solid ink or several uncovered pixels
        # within a glyph-sized window, as in a thin antialiased letter.
        missed = fine & (distance[roi] > radius + 1.65)
        count = cv2.boxFilter(missed.astype(np.uint8), cv2.CV_32F, (size, size), normalize=False)
        body[roi] |= fine & ((values[roi] < .14) | (count >= .012 * size ** 2))
    runs, notes = _remaining_tracks(runs, size, clear[roi] | fine, support)
    # Follow the letter tracks a short distance beyond the detector. Never
    # include a neighbouring column or an isolated bright object in a gap.
    valid = np.zeros_like(body)
    reach = min(pad, max(4, round(.38 * size)))
    for start, end in runs:
        l = max(0, int(x - left + start) - round(.15 * size))
        r = int(x - left + end) + round(.15 * size)
        hit = np.flatnonzero((body[roi][:, start:end] & support[:, start:end]).any(1))
        if len(hit) < size * .5:
            return None
        lo = max(y - top - reach, int(hit[0]) + y - top - size)
        hi = min(v - top + reach, int(hit[-1]) + y - top + size)
        valid[max(0, lo):hi, l:r] = True
    core = body & valid
    core[roi] &= ~notes
    if not core.any():
        return None
    distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    # The final one to two pixels carry the antialiased outer edge.
    mask = distance <= radius + 1.65
    # On small type the visible rim can be wider than the surviving core.
    # Only follow a substantial missing edge inside a measured text mask,
    # where the same colour is rare in the surrounding picture.
    if size <= 22 and not notes.any() and not support.all():
        edge = rim[roi] & support & ~mask[roi] & (distance[roi] <= .55 * size)
        if edge.sum() > .01 * support.sum() and rim[roi][~support].mean() < .04:
            near = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
            mask[roi] |= near & support & (values[roi] > .55) & (error[roi] <= 16)
    columns = []
    centres = runs.mean(1) + x - left
    edges = [0, *np.rint((centres[1:] + centres[:-1]) * .5).astype(int), mask.shape[1]]
    for l, r in zip(edges, edges[1:]):
        a, b, width, height = cv2.boundingRect(mask[:, l:r].astype(np.uint8))
        if not height or width > size * 1.75:
            return None
        a, b = left + int(l) + a, top + b
        columns.append([a, b, a + width, b + height])
    # Refine both tones on the selected glyphs, not the entire search box.
    rgb = img[top:bottom, left:right]
    inner = _mode(rgb[core & (error <= 16)])
    outer = _mode(rgb[mask & rim])
    if inner is not None and outer is not None:
        fill, outline = inner, outer
    # A dot caught in the faint strokes can widen the mask all the way
    # across its own centre. Measure its gap from the text track instead.
    tracks = [[max(a, int(x + l) - radius - 1), b, min(c, int(x + r) + radius + 1), d]
              for (l, r), (a, b, c, d) in zip(runs, columns)]
    prediction = None
    if len(dots) >= 2 and not support.all():
        prediction = np.zeros_like(mask)
        prediction[roi] = support
    marks = _emphasis_marks(dots, tracks if not support.all() else columns, size, radius,
                            (left, top), mask, prediction)
    extra = np.zeros_like(mask)
    extra[roi] = notes
    if not support.all():
        extra |= _clipped_notes(clear, body, support, roi, runs, size, mask, use_prediction)
    if extra.any():
        extra = cv2.distanceTransform((~extra).astype(np.uint8), cv2.DIST_L2, 5) <= radius + 2.65
        mask |= extra
    if not support.all():
        missed = support & ~mask[roi]
        if use_prediction or missed.sum() > .15 * support.sum():
            # The "ink" can actually be holes surrounded by a thick rim.
            # Don't publish the reversed palette or an unreliable layout.
            if not _confirmed_columns(support, runs, size):
                return None
            ink = support & (values[roi] < .48) & (error[roi] <= 22)
            if (missed & ink).sum() > .35 * ink.sum():
                if not _thin_fill(values[roi], error[roi], support):
                    return None
                # A wide outline can inflate a detector band. It is evidence
                # for a column, never a replacement for the measured em size.
                fill, outline = outline, fill
            # Keep the typography, but repair the whole detected instance.
            region = np.zeros_like(mask, dtype=np.uint8)
            region[roi] = support * 255
            margin = min(ink_radius(img.shape), (pad - 1) // 2)
            extra |= refine_ink(region, margin) != 0
            mask |= extra
        elif missed.any():
            gap = _supported_notes(missed, roi, runs, size, mask, body, faint)
            if gap.any():
                extra |= cv2.distanceTransform((~gap).astype(np.uint8), cv2.DIST_L2, 5) <= radius + 2.65
                mask |= extra
    if extra.any():
        # Keep the additional ink inside the persisted repair windows.
        _, _, stats, _ = cv2.connectedComponentsWithStats(extra.astype(np.uint8))
        for a, b, w, h, _ in stats[1:].tolist():
            marks.append([left + a, top + b, left + a + w, top + b + h])
    return Overlay([left, top, right, bottom], mask.astype(np.uint8) * 255, columns[::-1],
                   fill.tolist(), outline.tolist(), float(size), 2. * radius / size, marks)
