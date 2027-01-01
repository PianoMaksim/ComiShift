"""Read dense Japanese columns without turning OCR crops into editable text boxes."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

from ballontranslator.utils.textblock import TextBlock, examine_textblk
from ballontranslator.utils.erase_mask import union_masks


_PARAGRAPH_ENDS = tuple('。！？!?”）)」』】〉》〕］')


@dataclass
class Column:
    center: int
    start: int
    end: int
    pixels: np.ndarray
    density: np.ndarray


@dataclass
class Columns:
    rows: list[list[Column]]
    size: float
    paper: float
    outlined: bool
    pitch: float
    bubble: bool = False


def _spans(active: np.ndarray, minimum: int = 1) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(np.uint8), 0]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= minimum]


def _runs(ink: np.ndarray, fraction: float) -> list[tuple[int, int]]:
    occupied = (ink.sum(axis=0) >= max(2, ink.shape[0] * fraction)).astype(np.uint8)
    closed = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    return _spans(closed.ravel(), 4)


def _width(runs: list[tuple[int, int]]) -> float:
    if not runs:
        return 0.
    widths = np.array([b - a for a, b in runs])
    return float(np.median(widths[widths >= .6 * np.percentile(widths, 75)]))


def _gap(runs: list[tuple[int, int]]) -> float:
    """Relative size of the gaps, usually larger between columns than between glyphs."""
    if len(runs) < 2:
        return 0.
    return float(np.median([b[0] - a[1] for a, b in zip(runs, runs[1:])])) / _width(runs)


def _pitch(rows: list[list[Column]], size: float) -> float:
    """Estimate vertical advance from repeating bands of occupied scanlines."""
    signals = []
    for row in rows:
        for column in row:
            if len(column.density) > 5 * size:
                signal = (column.density > 0).astype(float)
                signals.append(signal - signal.mean())
    energy = sum(float(s @ s) for s in signals)
    if not energy:
        return size
    score, lag = max((sum(s[lag:] @ s[:-lag] for s in signals) / energy, lag)
                     for lag in range(round(.82 * size), round(1.46 * size) + 1, max(1, round(size / 64))))
    return float(lag) if score > .15 else size


def _ruby_columns(ink: np.ndarray, bands: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Find repeated narrow readings beside full-width glyphs, not isolated punctuation."""
    width = _width(bands)
    if width < 6:
        return []
    # The 3-pixel closing in _runs can join ruby to the body. Look for the
    # original gutter before using projected gaps to decide the writing axis.
    raw = _spans(ink.sum(axis=0) >= max(2, ink.shape[0] * .016), 2)
    readings = []
    for (start, end), (a, b) in zip(raw, raw[1:]):
        if (.62 * width <= end - start <= 1.45 * width and a - end <= .48 * width
                and .10 * width <= b - a < .48 * width):
            readings.append((a, b))
    return readings if len(readings) >= 2 else []


def _without_ruby(ink: np.ndarray, readings: list[tuple[int, int]]) -> np.ndarray:
    cleaned = ink.copy()
    for a, b in readings:
        cleaned[:, a:b] = False
    return cleaned


def _has_plain_paper(gray: np.ndarray) -> bool:
    """Measure the background away from antialiased glyph edges and fine ruby."""
    background = gray[cv2.erode(gray, np.ones((5, 5), np.uint8)) >= 160]
    return background.size >= .18 * gray.size and background.std() < 6


def _rim_components(gray: np.ndarray, red: np.ndarray | bool, min_contrast: float = .75) -> tuple[np.ndarray, float]:
    """Keep connected strokes with a contrasting surround, excluding dark scenery."""
    ink = ((gray < 118) | red).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    edge = ink > cv2.erode(ink, np.ones((3, 3), np.uint8))
    rim = cv2.dilate(gray, np.ones((5, 5), np.uint8)) > 205
    boundary = np.bincount(labels[edge], minlength=len(stats))
    contrast = np.bincount(labels[edge & rim], minlength=len(stats))
    keep = (boundary >= 3) & (contrast >= min_contrast * boundary)
    long_side = stats[:, 2:4].max(axis=1)
    keep &= long_side < gray.shape[0] / 5
    keep[0] = False
    span = long_side[keep]
    scale = float(np.percentile(span, 90)) if span.size else 0.
    return keep[labels], scale


def _red_ink(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    return (r > 130) & (r - g > 80) & (r - b > 65)


def _scene_columns(
    gray: np.ndarray, red: np.ndarray, detected: float = 0,
    roi: tuple[slice, slice] = (slice(None), slice(None)),
) -> Optional[tuple[bool, np.ndarray, list[tuple[int, int]]]]:
    """Compare a stroke estimate with column widths and an independent detector hint."""
    candidates = []
    for inverse in (False, True):
        mask, scale = _rim_components(255 - gray if inverse else gray, False if inverse else red)
        mask = mask[roi]
        runs = _runs(mask, .07)
        width = _width(runs)
        if width < 5:
            continue
        runs = [(a, b) for a, b in runs if b - a >= .48 * width]
        if len(runs) < 2 and mask.shape[1] > width * 2:
            continue
        if any(b - a > width * 1.25 for a, b in runs):
            continue
        # Dense speckles can outnumber letters. A single wide band must not
        # certify itself when the characteristic component size is too small.
        strokes_match = scale >= 4 and .55 * scale <= width <= 1.65 * scale
        columns_match = (len(runs) >= 2 and .7 * detected <= width <= 1.15 * detected
                         and all(b - a >= .7 * width for a, b in runs))
        if not (strokes_match or columns_match):
            continue
        coverage = sum(int(mask[:, a:b].sum()) for a, b in runs)
        # Prefer a stroke-confirmed polarity over noise with a plausible width.
        candidates.append(((strokes_match, coverage), inverse, mask, runs))
    return max(candidates, key=lambda c: c[0])[1:] if candidates else None


def _paper_interior(gray: np.ndarray, paper: float) -> Optional[np.ndarray]:
    """Trace connected paper inside a bubble. Glyphs are holes in the paper, not its edge."""
    if paper < 180:
        return None
    bright = (gray >= .82 * paper).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < .35 * gray.size:
        return None
    connected = (labels == largest).astype(np.uint8)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inner = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(inner)
    # Restore small notches where a character touches the outline. Don't fill
    # substantial concavities between the lobes of a joined bubble.
    if cv2.contourArea(inner) > .94 * cv2.contourArea(hull):
        inner = hull
    return cv2.fillPoly(np.zeros_like(gray), [inner], 1).astype(bool)


def _outline_ink(rgb: np.ndarray, gray: np.ndarray, size: float, isolate: bool = False) -> tuple[np.ndarray, np.ndarray]:
    # Isolate OCR input only. Neither the detection mask nor the source pixels are edited.
    red = _red_ink(rgb)
    if isolate:
        # Finding columns tolerates partial rims. The final OCR crop needs
        # stronger local contrast to keep background flecks out of the cuts.
        contrast, _ = _rim_components(gray, red, min_contrast=.90)
        red &= contrast
    dark = (gray < 118) & ~red
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    keep = (stats[:, 2:4].max(axis=1) <= size * 1.1) & (stats[:, 4] > 2)
    keep[0] = False
    core = keep[labels]
    if isolate:
        core &= contrast
    isolated = np.where(core, np.clip((gray.astype(float) - 25) * 1.5, 0, 255), 255)
    red_difference = rgb[red, 0].astype(np.int16) - rgb[red, 1]
    isolated[red] = np.clip(255 - (red_difference - 15) * 1.4, 0, 255)
    return core | red, np.repeat(isolated.astype(np.uint8)[:, :, None], 3, axis=2)


def _bubble_body(marks: np.ndarray, size: float, protected: np.ndarray) -> np.ndarray:
    """Exclude short, detached border fragments before splitting tiers or counting glyphs."""
    gaps = np.flatnonzero(np.diff(marks) > 1.25 * size)
    if not len(gaps):
        return marks
    parts = np.split(marks, gaps + 1)
    if not any(g[-1] - g[0] >= 3 * size for g in parts):
        return marks
    # A deliberate blank before a word or punctuation is not evidence of
    # noise. A fragment is eligible only if it lies entirely along the rim.
    substantial = [g for g in parts if g[-1] - g[0] >= .7 * size or protected[g].any()]
    return marks[(marks >= substantial[0][0]) & (marks <= substantial[-1][-1])]


def _columns(rgb: np.ndarray, ink: np.ndarray, runs: list[tuple[int, int]],
             size: float, outlined: bool, x: int, y: int, protected: Optional[np.ndarray] = None) -> list[Column]:
    result = []
    for i, (left, right) in enumerate(runs):
        mid = (left + right) // 2
        # Stop at the gutter midpoint, including for narrow columns and punctuation.
        lo = max(0, (runs[i - 1][1] + left) // 2 if i else 0)
        hi = min(ink.shape[1], (right + runs[i + 1][0]) // 2 if i + 1 < len(runs) else ink.shape[1])
        half = round(size * (.5 if outlined else .77))
        lo, hi = max(lo, mid - half), min(hi, mid + half + 1)
        radius = round(size * .34) if outlined else half
        density = ink[:, max(lo, mid - radius):min(hi, mid + radius + 1)].sum(axis=1)
        marks = np.flatnonzero(density >= (max(3, round(size * .09)) if outlined else 1))
        if protected is not None:
            marks = _bubble_body(marks, size, protected[:, lo:hi].any(axis=1))
        if outlined and len(marks):
            # Reject isolated scenery well beyond the last glyph in a short column.
            gaps = np.flatnonzero(np.diff(marks) > size * 1.35)
            if len(gaps):
                groups = np.split(marks, gaps + 1)
                main = max(groups, key=len)
                substantial = [g for g in groups if len(g) >= min(size * .4, len(main))]
                marks = np.concatenate(substantial)
        if outlined and (not len(marks) or marks[0] > size or len(ink) - marks[-1] > size):
            # A thin leading glyph can have only one pixel on each
            # scanline. Require sustained ink, not isolated bright spots.
            rows = np.flatnonzero(ink[:, left:right].any(axis=1))
            groups = np.split(rows, np.flatnonzero(np.diff(rows) > .25 * size) + 1)
            supported = [g for g in groups if len(g) >= .4 * size]
            if supported:
                marks = np.union1d(marks, np.concatenate(supported))
        if not len(marks):
            continue
        top, bottom = int(marks[0]), int(marks[-1]) + 1
        margin = round(size * (.44 if outlined else .23))
        a, b = max(0, top - margin), min(len(ink), bottom + margin)
        result.append(Column(x + mid, y + top, y + bottom, rgb[a:b, lo:hi], density[a:b]))
    return result[::-1]


def _recover_night_scene(
    image: np.ndarray, x1: int, y1: int, x2: int, y2: int, detected: float,
    levels: Optional[tuple[float, float]] = None,
) -> Optional[Columns]:
    """Locate repeated glyphs when scenery joined a column or swamped the stroke count."""
    pad = round(.65 * detected)
    x, y = max(0, x1 - pad), max(0, y1 - pad)
    rgb = image[y:y2 + pad, x:x2 + pad]
    if levels is not None:
        low, high = levels
        rgb = np.clip((rgb.astype(np.float32) - low) * (255. / (high - low)), 0, 255).astype(np.uint8)
    roi = (slice(y1 - y, y2 - y), slice(x1 - x, x2 - x))
    candidates = []
    for inverse in (False, True):
        source = 255 - rgb if inverse else rgb
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        ink, crop = _outline_ink(source, gray, detected, isolate=True)
        # Locate with substantial, non-solid components. Keep fine strokes and
        # punctuation in the actual crop, without projecting the scenery again.
        binary = ink.astype(np.uint8)
        _, labels, stats, centers = cv2.connectedComponentsWithStats(binary)
        widths, heights, areas = stats[:, 2:].T
        lettering = ((np.maximum(widths, heights) >= .35 * detected)
                     & (np.minimum(widths, heights) >= .1 * detected)
                     & (areas < .90 * widths * heights))
        if detected >= 24:
            # A thin ring on the opposite polarity of a solid light is not
            # independent evidence of another letter.
            core = cv2.erode(binary, np.ones((3, 3), np.uint8))
            lettering &= np.bincount(labels[core != 0], minlength=len(stats)) > 0
        lettering[0] = False
        bands = _runs(lettering[labels][roi], .03)
        if not 1 <= len(bands) <= 64:
            continue
        width = _width(bands)
        # Fine, outlined lights can project as stripes between real columns.
        # Keep the outer bands for the completeness check below. A narrow
        # edge band might be a clipped column rather than background.
        if len(bands) > 2:
            bands[1:-1] = [(a, b) for a, b in bands[1:-1] if b - a >= .48 * width]
        if (not .56 * detected <= width <= 1.15 * detected
                or any(not .68 * width <= b - a <= 1.23 * width for a, b in bands)):
            continue
        # A fragment of a multi-column box must not replace its full text.
        if (max(bands[0][0], x2 - x1 - bands[-1][1]) > detected
                or any(c - b > 1.4 * detected for (_, b), (c, _) in zip(bands, bands[1:]))):
            continue
        cx, cy = centers.T
        cx, cy = cx + x - x1, cy + y - y1
        lettering &= (cy >= 0) & (cy < y2 - y1)
        nearby = np.zeros(len(stats), bool)
        support = []
        for a, b in bands:
            # Even a single column can be corroborated by glyphs at many heights.
            marks = lettering & (cx >= a) & (cx < b)
            support.append(len(np.unique(cy[marks] // detected)))
            nearby |= (cx >= a - .1 * detected) & (cx < b + .1 * detected)
        if min(support) < 2 or max(support) < max(5, .4 * (y2 - y1) / detected):
            continue
        size = max(width / .88, max(b - a for a, b in bands))
        shifted = [(a + x1 - x, b + x1 - x) for a, b in bands]
        ink &= nearby[labels]
        crop[~ink] = 255
        row = _columns(crop, ink, shifted, size, True, x, y)
        if len(row) == len(bands):
            candidates.append(((sum(support), -abs(size - detected)), row, size))
    if not candidates:
        return None
    _, row, size = max(candidates, key=lambda item: item[0])
    return Columns([row], size, 255., True, _pitch([row], size))


def locate(image: np.ndarray, block: TextBlock) -> Optional[Columns]:
    """Check both projection axes before trusting the detector's orientation or size.

    >>> empty = np.full((80, 40, 3), 255, np.uint8)
    >>> locate(empty, TextBlock(xyxy=[0, 0, 40, 80], label='text')) is None
    True
    """
    if (block.label != 'text' or abs(block.angle) > 8 or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3):
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, block.xyxy)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    width, height = x2 - x1, y2 - y1
    if min(width, height) < 8:
        return None
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    light = gray[gray > 110]
    if not light.size:
        return None
    layout = _project_columns(image, block, x1, y1, gray, light)
    if layout is not None:
        if not block.uses_overlay_layout:
            return layout
        tracks = block.overlay_columns
        if all(any(l <= col.center < r for col in layout.rows[0]) for l, _, r, _ in tracks):
            # The detector can miss a short ending. Keep it if there is a
            # glyph-sized stroke, but never read columns of halftone dots.
            for col in layout.rows[0]:
                if any(l <= col.center < r for l, _, r, _ in tracks):
                    continue
                gray = cv2.cvtColor(col.pixels, cv2.COLOR_RGB2GRAY)
                _, _, stats, _ = cv2.connectedComponentsWithStats((gray < 118).astype(np.uint8))
                if not np.any(stats[1:, 2:4] >= .35 * layout.size):
                    return None
            return layout
    detected = block._detected_font_size
    limit = height * 17 / 224
    if (not block.src_is_vertical or block.bubble_layout or block.bubble_shape is not None
            or block.uses_panel_layout or not 6 <= detected < 1.25 * limit
            or np.mean(gray < 110) < .20 or (_has_plain_paper(gray) and not block.uses_overlay_layout)):
        return None
    levels = None
    if np.mean(gray > 205) < .02:
        # Printed outlines may be gray throughout. Stretch the crop only
        # when both tones occupy enough area, then require the same rims.
        low, high = np.percentile(gray, (5, 95))
        if high - low < 120 or high < 160:
            return None
        levels = (float(low), float(high))
    recovered = _recover_night_scene(image, x1, y1, x2, y2, detected, levels)
    # A large detector hint alone is inconclusive. Only a complete set of
    # repeated, independently measured strokes can override its size.
    if recovered is None or min(detected, recovered.size) >= limit:
        return None
    row = recovered.rows[0]
    if detected >= limit:
        # A single column near the size threshold often reads cleanly
        # intact. Avoid inventing characters at unnecessary crop seams.
        # Very sparse crops can also mean isolation lost the fine strokes.
        if len(row) == 1 and recovered.size >= height * 16 / 224:
            return None
        if any(col.density.mean() < .12 * recovered.size for col in row):
            return None
    if block.uses_overlay_layout:
        tracks = block.overlay_columns
        if len(tracks) != len(row) or any(not l <= col.center < r for col, (l, _, r, _) in zip(row, tracks)):
            return None
    return recovered


def _body_bands(ink: np.ndarray, size: float, outlined: bool) -> list[tuple[int, int]]:
    """Recheck possible missing columns on the scale of one glyph."""
    runs = _runs(ink, .07 if outlined else .016)
    width = _width(runs)
    # A large patch of scenery cannot itself set the scale of a column.
    # Use the independent estimate from before isolation for this veto.
    if width > 1.5 * size:
        return []
    bands = [(a, b) for a, b in runs if b - a >= .48 * width]
    # On a twenty-glyph page a one-glyph ending can fail both the ink
    # threshold and the width test. Measure it again before dropping it.
    for left, right in _runs(ink, 0.):
        if not .48 * size <= right - left <= 1.25 * size:
            continue
        if ink[:, left:right].sum() < .06 * size * size:
            continue
        inside = [(a, b) for a, b in bands if left <= a and b <= right]
        if len(inside) == 1 and inside[0][1] - inside[0][0] >= .7 * (right - left):
            continue
        if any((a, b) not in inside and min(b, right) + .12 * size > max(a, left) for a, b in bands):
            continue
        bands = [pair for pair in bands if pair not in inside]
        bands.append((left, right))
    return sorted(bands)


def _project_columns(
    image: np.ndarray, block: TextBlock, x1: int, y1: int, gray: np.ndarray, light: np.ndarray,
) -> Optional[Columns]:
    h, w = image.shape[:2]
    height, width = gray.shape
    x2, y2 = x1 + width, y1 + height
    paper = float(np.median(light))
    outlined = float(light.std()) > 30 and np.mean(gray > 215) > .12 and not _has_plain_paper(gray)
    ink = gray < min(100., paper * .54)
    if outlined:
        # A narrow light rim is evidence for letters even against a dark scene.
        ink &= cv2.dilate(gray, np.ones((9, 9), np.uint8)) > 215
    bands = _runs(ink, .095 if outlined else .016)
    detected = block._detected_font_size
    bubble = block.bubble_layout or block.bubble_shape is not None
    if not outlined and (bubble or (not block.src_is_vertical and detected > 2 * _width(bands))):
        interior = _paper_interior(gray, paper)
        if interior is not None:
            bubble = True
            ink &= interior
            bands = _runs(ink, .016)
    readings = [] if outlined else _ruby_columns(ink, bands)
    if readings:
        ink = _without_ruby(ink, readings)
        bands = _runs(ink, .016)
    measured = _width(bands) / .91
    inverse = isolate = False
    # A dark scene can form one solid band. Check actual glyph edges before
    # letting its apparent width disqualify the region as ordinary large text.
    too_wide = detected > 0 and measured > 1.6 * detected
    unclear = measured < 6 or 224 * measured >= 15 * max(width, height)
    if too_wide or (unclear and (outlined or np.mean(gray < 110) > .25)):
        # A clipped island of background can look like a character. Measure
        # connectivity with context, then project only inside the original box.
        pad = max(0, round(min(.5 * detected, .25 * min(width, height))))
        xx, yy = max(0, x1 - pad), max(0, y1 - pad)
        context = image[yy:y2 + pad, xx:x2 + pad]
        roi = (slice(y1 - yy, y2 - yy), slice(x1 - xx, x2 - xx))
        proposal = _scene_columns(cv2.cvtColor(context, cv2.COLOR_RGB2GRAY), _red_ink(context), detected, roi)
        if proposal is not None:
            inverse, ink, bands = proposal
            measured = _width(bands) / .88
            outlined = isolate = True
            readings = []
    if measured < 6:
        return None
    size = detected if not isolate and .8 * measured <= detected <= 1.25 * measured else measured
    if outlined and not isolate and detected > size:
        # Counting only dense strokes can underestimate a light font. A
        # wider glyph must survive connected-component filtering below.
        if block.uses_overlay_layout or .72 * detected <= _width(_runs(ink, 0.)) <= 1.2 * detected:
            size = detected
    # Manga OCR resizes each crop to a square. The longer axis loses more detail.
    contradicted = not block.src_is_vertical and detected > 1.8 * measured
    # A disputed direction or ruby makes whole-box recognition less reliable.
    threshold = 13
    if outlined:
        threshold = 15
    elif readings or contradicted:
        threshold = 16
    if 224 * size / max(width, height) >= threshold:
        return None
    if height < 3 * size:
        return None
    if len(bands) == 1:
        if not block.src_is_vertical and height < width * 5:
            return None
    else:
        vertical_gap = _gap(bands)
        horizontal_gap = _gap(_runs(ink.T, .02))
        if horizontal_gap > max(.35, vertical_gap + .18):
            return None
        minimum = max(.17, horizontal_gap + .06) if contradicted or readings else max(.24, horizontal_gap + .12)
        if not block.src_is_vertical and vertical_gap < minimum:
            return None
    margin = int(round((.65 if outlined or readings else .32) * size))
    x, y = max(0, x1 - margin), max(0, y1 - margin)
    rgb = image[y:min(h, y2 + margin), x:min(w, x2 + margin)]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    protected = None
    if outlined:
        if inverse:
            rgb, gray = 255 - rgb, 255 - gray
        # Exclude unoutlined scenery that could bridge the gutters below
        # short columns. Keep the original crop for the recognition step.
        contrast = None
        if not isolate and block.uses_overlay_layout:
            contrast, _ = _rim_components(gray, _red_ink(rgb))
        mask, rgb = _outline_ink(rgb, gray, size, isolate)
        if contrast is not None:
            mask &= contrast
    else:
        mask = gray < min(105., paper * .6)
        if bubble:
            interior = _paper_interior(gray, paper)
            if interior is not None:
                mask &= interior
                diameter = 2 * max(1, round(size * .25)) + 1
                protected = cv2.erode(interior.astype(np.uint8), np.ones((diameter, diameter), np.uint8))
                rgb = rgb.copy()
                rgb[~interior] = round(paper)
        if readings:
            expanded = _ruby_columns(mask, _runs(mask, .016))
            strips = expanded or [(a + x1 - x, b + x1 - x) for a, b in readings]
            mask = _without_ruby(mask, strips)
            rgb = rgb.copy()
            for a, b in strips:
                rgb[:, max(0, a - 1):b + 1] = round(paper)
    if protected is not None:
        protected &= mask
    # Full-width blank gutters can separate stacked paragraphs with the same x range.
    ranges = [(0, len(mask))]
    if not outlined and len(bands) > 1:
        occupied = ink.any(axis=1)
        blank = _spans(~occupied, round(size * .9))
        if protected is not None and blank:
            core_rows = protected[y1 - y:y2 - y, x1 - x:x2 - x].any(axis=1)
            body = _bubble_body(np.flatnonzero(occupied), size, core_rows)
            if len(body):
                blank = [(a, b) for a, b in blank if body[0] < a and b < body[-1]]
        # A full-width space in the sole remaining column is still part
        # of that column. A second tier needs independent tracks below it.
        cuts = [0] + [y1 - y + (a + b) // 2 for a, b in blank if a > size and b < height - size
                      and sum(ink[b:, l:r].any() for l, r in bands) >= 2] + [len(mask)]
        ranges = list(zip(cuts, cuts[1:]))
    rows = []
    for a, b in ranges:
        part = mask[max(a, y1 - y):min(b, y2 - y), x1 - x:x2 - x]
        bands = _body_bands(part, size, outlined)
        measured = _width(bands)
        if measured < 5:
            return None
        bands = [(lo + x1 - x, hi + x1 - x) for lo, hi in bands]
        if outlined:
            # Outlines over scenery bias the coarse projection towards wider columns.
            size = measured / .88
        if not bands or len(bands) > 64 or (b - a) < size * 2:
            return None
        # A bridge between columns can leave two columns in a single projected band.
        # Never silently crop its outer strokes to the width of a single column.
        if any(hi - lo > size * (1.10 if outlined else 1.50) for lo, hi in bands):
            return None
        core = protected[a:b] if protected is not None else None
        row = _columns(rgb[a:b], mask[a:b], bands, size, outlined, x, y + a, core)
        if len(row) != len(bands):
            return None
        rows.append(row)
    return Columns(rows, size, paper, outlined, _pitch(rows, size), bubble)


def _cuts(column: Column, size: float, count: int) -> list[int]:
    length = len(column.density)
    costs = np.convolve(column.density, [1, 3, 1], 'same')
    radius = round(.62 * size)
    result = [0]
    for i in range(1, count):
        mid = round(length * i / count)
        lo, hi = max(result[-1] + 1, mid - radius), min(length - 1, mid + radius)
        result.append(min(range(lo, hi + 1), key=lambda j: costs[j] + abs(j - mid) * .14))
    return result + [length]


def _read_column(column: Column, layout: Columns, recognize: Callable[[np.ndarray], str]) -> str:
    size = layout.size
    length = len(column.pixels)
    pieces = max(1, round(length / (6 * size)) if layout.outlined else int(np.ceil(length / (11.5 * size))))
    # Keep short tails with their neighbour. Retry once when the ink and text lengths disagree.
    expected = max(1, round((column.end - column.start) / layout.pitch))
    pieces = min(pieces, max(1, expected // 3))

    def attempt(count: int) -> str:
        cuts = _cuts(column, size, count)
        parts = [recognize(column.pixels[a:b]) for a, b in zip(cuts, cuts[1:])]
        return ''.join(parts) if all(part.strip() for part in parts) else ''

    text = attempt(pieces)
    # A curved edge can prompt an extra glyph even after trimming. Only
    # retry small excesses beyond a whole slot; never delete model output.
    capacity = int(np.ceil((column.end - column.start) / layout.pitch))
    overflow = layout.bubble and expected >= 6 and len(text) > capacity
    if not text or overflow or abs(len(text) - expected) > max(1, expected * .10):
        other = pieces + 1 if expected >= 3 * (pieces + 1) else max(1, pieces - 1)
        if other == pieces:
            # One or two glyphs cannot be split safely. Change the margin instead.
            pad = max(1, round(size * .25))
            gray = round(layout.paper)
            retry = recognize(cv2.copyMakeBorder(
                column.pixels, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(gray, gray, gray)))
        else:
            retry = attempt(other)
        if retry.strip() and (not text or abs(len(retry) - expected) < abs(len(text) - expected)):
            text = retry
    return text


def read(layout: Columns, recognize: Callable[[np.ndarray], str]) -> str:
    """Join fragments before testing sentence boundaries. A short unfinished column continues.

    >>> def example(height):
    ...     return Column(5, 0, height, np.zeros((height, 10, 3), np.uint8), np.ones(height))
    >>> row = [example(40), example(20), example(20)]
    >>> answers = iter(['あいうえ', 'お。', 'かき'])
    >>> read(Columns([row], 10, 255, False, 10), lambda crop: next(answers)).splitlines()
    ['あいうえお。', 'かき']
    """
    paragraphs = []
    current = ''
    for row in layout.rows:
        full = max(c.end - c.start for c in row)
        for column in row:
            text = _read_column(column, layout, recognize)
            if not text.strip():
                return ''
            current += text
            if (column.end - column.start < .85 * full
                    and text.endswith(_PARAGRAPH_ENDS)):
                paragraphs.append(current)
                current = ''
    if current:
        paragraphs.append(current)
    return '\n'.join(paragraphs)


def _can_reflow(block: TextBlock) -> bool:
    return (block.det_model == 'koharu' and not block.translation and not block.rich_text
            and block.region_mask is None and block.region_inpaint_dict is None
            and block.text_alpha_mask is None)


def _same_passage(image: np.ndarray, right: TextBlock, left: TextBlock, a: Columns, b: Columns) -> bool:
    """Only reunite contiguous detector fragments across a blank, regular column gutter."""
    if (right.angle or left.angle or right.bubble_layout or left.bubble_layout
            or right.uses_overlay_layout or left.uses_overlay_layout
            or right.bubble_shape is not None or left.bubble_shape is not None
            or not _can_reflow(right) or not _can_reflow(left)
            or a.outlined or b.outlined or len(a.rows) != 1 or len(b.rows) != 1
            or min(len(a.rows[0]), len(b.rows[0])) < 3 or abs(a.paper - b.paper) > 15):
        return False
    size = min(a.size, b.size)
    if (abs(a.size - b.size) > .2 * size or abs(a.pitch - b.pitch) > .2 * size
            or abs(right.xyxy[0] - left.xyxy[2]) > size
            or max(abs(right.xyxy[i] - left.xyxy[i]) for i in (1, 3)) > size):
        return False
    rx, lx = a.rows[0][-1].center, b.rows[0][0].center
    spacing = [np.median(-np.diff([c.center for c in row])) for row in (a.rows[0], b.rows[0])]
    if any(abs(rx - lx - d) > .25 * d for d in spacing):
        return False
    middle = (rx + lx) // 2
    margin = max(1, round((rx - lx - size) / 3))
    top = max(0, right.xyxy[1], left.xyxy[1])
    bottom = min(image.shape[0], right.xyxy[3], left.xyxy[3])
    gutter = image[top:bottom, middle - margin:middle + margin]
    return bool(gutter.size and np.mean(gutter.mean(axis=2) < .6 * a.paper) < .03)


def output_block(image: np.ndarray, blocks: list[TextBlock], layout: Columns, allow_reflow: bool) -> TextBlock:
    """Rebuild derived geometry on a copy. A failed OCR must not mutate the source boxes."""
    source = blocks[0]
    if not allow_reflow or (len(blocks) == 1 and not _can_reflow(source)):
        return source
    if len(blocks) == 1 and source.src_is_vertical:
        # Keep normal dialogue and measured overlays untouched. A free caption
        # may have inherited the page median, including the width of its rim.
        if (not layout.outlined or layout.bubble or source.bubble_layout or source.bubble_shape is not None
                or source.plain_text_panel or source.overlay_columns or source.label != 'text'
                or source._detected_font_size <= 1.1 * layout.size or len(layout.rows) != 1):
            return source
        x, y, u, v = source.xyxy
        if (not 6 <= layout.size < (v - y) * 17 / 224
                or not (0 <= x < u <= image.shape[1] and 0 <= y < v <= image.shape[0])):
            return source
        # Confirm the scale with many glyphs along one track and a dark field.
        if not any(c.end - c.start >= max(8 * layout.pitch, .65 * (v - y)) for c in layout.rows[0]):
            return source
        gray = cv2.cvtColor(image[y:v, x:u], cv2.COLOR_RGB2GRAY)
        if np.mean(gray < 110) < .20 or _has_plain_paper(gray):
            return source
        result = deepcopy(source)
        result._detected_font_size = layout.size
        result.font_size = min(source.font_size, layout.size)
        return result
    result = deepcopy(blocks[0])
    result.src_is_vertical = result.vertical = True
    if len(blocks) > 1:
        result.erase_mask = union_masks(b.erase_mask for b in blocks)
        x1 = min(b.xyxy[0] for b in blocks)
        y1 = min(b.xyxy[1] for b in blocks)
        x2 = max(b.xyxy[2] for b in blocks)
        y2 = max(b.xyxy[3] for b in blocks)
        result.xyxy = [x1, y1, x2, y2]
        result._bounding_rect = [x1, y1, x2 - x1, y2 - y1]
        if result.uses_panel_layout:
            # Joined fragments have one continuous row. Measure across all
            # columns instead of inheriting only the right fragment's pitch.
            row = layout.rows[0]
            result.panel_column_pitch = (row[0].center - row[-1].center) / (len(row) - 1)
        result.lines = [line for block in blocks for line in block.lines]
    if len(result.lines):
        examine_textblk(result, image.shape[1], image.shape[0])
    size = blocks[0]._detected_font_size
    if not .7 * layout.size <= size <= 1.4 * layout.size:
        size = layout.size
    result.font_size = result._detected_font_size = size
    return result


def regions(
    image: np.ndarray, blocks: list[TextBlock], allow_reflow: bool,
) -> Iterator[tuple[list[TextBlock], Optional[Columns]]]:
    """Partition only the OCR work. Keep pristine boxes for fallback and error recovery."""
    layouts = [locate(image, b) for b in blocks]
    index = 0
    while index < len(blocks):
        layout = layouts[index]
        end = index + 1
        if layout is not None and allow_reflow:
            while (end < len(blocks) and layouts[end] is not None
                   and _same_passage(image, blocks[end - 1], blocks[end], layouts[end - 1], layouts[end])):
                end += 1
            if end > index + 1:
                row = [column for part in layouts[index:end] for column in part.rows[0]]
                layout = Columns([row], layout.size, layout.paper, False, layout.pitch)
        yield blocks[index:end], layout
        index = end
