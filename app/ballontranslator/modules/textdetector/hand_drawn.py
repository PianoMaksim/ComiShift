"""Resolve a manually drawn area against source lettering, without running a model."""

import math
from typing import Iterable, Iterator, Optional, Sequence

import cv2
import numpy as np

from ballontranslator.utils.bubble_shape import BubbleShape, trace_bubble
from ballontranslator.utils.textblock import TextBlock, examine_textblk


def _clip(image: np.ndarray, rect: Sequence[float]) -> list[int]:
    x, y, u, v = rect
    h, w = image.shape[:2]
    return [max(0, math.floor(x)), max(0, math.floor(y)), min(w, math.ceil(u)), min(h, math.ceil(v))]


def is_blank(image: np.ndarray, rect: Sequence[float]) -> bool:
    """Only suppress OCR when there is no variation, even in a single channel.

    A single dot or a faint stroke can be legitimate. Paper texture or
    compression noise errs on the side of trying recognition.

    >>> page = np.zeros((16, 16, 3), np.uint8)
    >>> is_blank(page, (2, 2, 12, 12))
    True
    >>> page[4, 5, 2] = 1
    >>> is_blank(page, (2, 2, 12, 12))
    False
    """
    x, y, u, v = _clip(image, rect)
    return x >= u or y >= v or bool(np.all(image[y:v, x:u] == image[y, x]))


def covered_blocks(rect: Sequence[float], candidates: Iterable[TextBlock]) -> Iterator[TextBlock]:
    x, y, u, v = rect
    for block in candidates:
        l, t, r, b = block.xyxy
        dx = min(u, r) - max(x, l)
        dy = min(v, b) - max(y, t)
        # Even a 20% shift on both axes leaves 64% of the text. Do not
        # count the edge of an adjacent balloon as a second selection.
        if min(dx, dy) > 0 and dx * dy >= .60 * (r - l) * (b - t):
            yield block


def has_multiple(rect: Sequence[float], candidates: Iterable[TextBlock]) -> bool:
    """A second independent region must not disappear in a relaxed local retry."""
    covered = covered_blocks(rect, candidates)
    return next(covered, None) is not None and next(covered, None) is not None


def match_block(rect: Sequence[float], candidates: Iterable[TextBlock]) -> Optional[TextBlock]:
    """Borrow a single unambiguous detection. Never mutate cached candidates.

    A user may draw around the text or around the whole balloon. Its outline
    can be much larger than its lettering, so use the letters for ownership
    and either extent for the scale check. A second substantial piece of
    text disqualifies even a close match to the first balloon.

    >>> first = TextBlock(xyxy=[20, 10, 60, 90])
    >>> match_block([12, 10, 52, 90], [first]) is first
    True
    >>> match_block([20, 10, 110, 90], [first, TextBlock(xyxy=[70, 10, 110, 90])]) is None
    True
    """
    covered = covered_blocks(rect, candidates)
    selected = next(covered, None)
    if selected is None or next(covered, None) is not None:
        return None
    x, y, u, v = rect
    l, t, r, b = selected.xyxy
    w, h = r - l, b - t
    if selected.bubble_layout and selected.bubble_shape is not None:
        _, _, bw, bh = selected.bubble_shape.frame
        w, h = max(w, bw), max(h, bh)
    if 8 < abs(selected.angle) <= 45:
        # A hand selection is axis-aligned. Include the rotated text's
        # projected span without loosening the normal upright size check.
        angle = math.radians(abs(selected.angle))
        c, s = math.cos(angle), math.sin(angle)
        w, h = max(w, w * c + h * s), max(h, w * s + h * c)
    # Don't let a single tiny detection claim a large manual selection.
    if u - x > 1.75 * w or v - y > 1.75 * h or (u - x) * (v - y) > 2.25 * w * h:
        return None
    return selected


def _closed_bubble(image: np.ndarray, box: list[int], gray: np.ndarray,
                   ink: np.ndarray) -> tuple[Optional[BubbleShape], np.ndarray]:
    """Find one closed paper region and exclude its rim from stroke measurement."""
    from .detector_koharu import _fill_holes

    x, y, u, v = box
    h, w = gray.shape
    paper = gray[~ink]
    if min(h, w) < 12 or paper.std() > 24:
        return None, ink
    level = float(np.median(paper))
    contrast = level - float(np.median(gray[ink]))
    if abs(contrast) < 60:
        return None, ink
    pad = min(320, max(w, h) // 2)
    ox, oy = max(0, x - pad), max(0, y - pad)
    field = cv2.cvtColor(image[oy:v + pad, ox:u + pad], cv2.COLOR_RGB2GRAY)
    cutoff = level - contrast / 2
    light = field > cutoff if contrast > 0 else field < cutoff
    _, labels, stats, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8))
    roi = np.s_[y - oy:v - oy, x - ox:u - ox]
    counts = np.bincount(labels[roi].ravel(), minlength=len(stats))
    counts[0] = 0
    label = counts.argmax()
    left, top, width, height, _ = stats[label]
    if (counts[label] < .5 * gray.size or not left or not top
            or left + width >= field.shape[1] or top + height >= field.shape[0]):
        return None, ink
    body = _fill_holes(labels == label)
    # A rectangular backing stays on the panel path. A tiny island or an
    # irregular patch of artwork must not enlarge the user's selection.
    coverage = float(body.sum()) / (width * height)
    # Leave the anti-aliased inner edge of the bubble wall out of OCR.
    core = cv2.erode(body.astype(np.uint8), np.ones((5, 5), np.uint8))
    inner = ink & (core[roi] != 0)
    if not .60 <= coverage <= .90 or not inner.any():
        return None, ink
    shape = trace_bubble(body, field.shape[::-1])
    return (shape.translated(ox, oy), inner) if shape is not None else (None, ink)


def _interior_strokes(ink: np.ndarray) -> np.ndarray:
    """Disregard a cropped frame edge when interior strokes corroborate text.

    A partial balloon rim may look like a long line of type. This filtered
    mask only guides measurement. Do not remove any pixels from OCR.
    """
    h, w = ink.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    x, y, width, height, area = stats.T
    inside = (x > 1) & (y > 1) & (x + width < w - 1) & (y + height < h - 1)
    inside[0] = False
    # Compare with the selected area, not the ink total. A solid strip of
    # artwork along the edge can outweigh every character combined.
    return inside[labels] if area[inside].sum() >= max(16, ink.size * .01) else ink


def measure_block(image: np.ndarray, rect: Sequence[float], *, allow_bubble: bool = True) -> Optional[TextBlock]:
    """Recover a source block from pixels if both detector passes miss.

    The selected area bounds OCR. Only a confirmed closed bubble can supply
    a larger typesetting frame. Style measurement uses the same rules as the
    whole-page detector and does not load its weights.

    >>> image = np.full((150, 60, 3), 255, np.uint8)
    >>> image[10:140, 20:35] = 0
    >>> block = measure_block(image, (5, 5, 55, 145))
    >>> block.label, block.src_is_vertical, round(block._detected_font_size)
    ('text', True, 16)
    """
    from .detector_koharu import _apply_source_style, _mask_angle, _panel_ink_region
    from .overlay import _overlay_ink_region

    x, y, u, v = box = _clip(image, rect)
    if min(u - x, v - y) < 2:
        return None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = image[:, :, :3]
    gray = cv2.cvtColor(image[y:v, x:u], cv2.COLOR_RGB2GRAY)
    _, split = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    ink = split != 0
    if ink.mean() > .5:
        ink = ~ink
    if not ink.any():
        return None
    shape = None
    if allow_bubble:
        shape, ink = _closed_bubble(image, box, gray, ink)
    if shape is not None:
        # Keep the bubble outline out of OCR even when drawn around the rim.
        a, b, width, height = cv2.boundingRect(ink.astype(np.uint8))
        box = [max(x, x + a - 2), max(y, y + b - 2),
               min(u, x + a + width + 2), min(v, y + b + height + 2)]
        ink = ink[box[1] - y:box[3] - y, box[0] - x:box[2] - x]
        x, y, u, v = box
    else:
        ink = _interior_strokes(ink)

    # Bound the projection search on very large manually drawn rectangles.
    profile = ink
    if max(ink.shape) > 224:
        scale = 224 / max(ink.shape)
        size = tuple(max(1, round(d * scale)) for d in ink.shape[::-1])
        profile = cv2.resize(ink.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= .25
    _, vertical = _mask_angle(profile, np.array([0, 0, *profile.shape[::-1]]))
    block = TextBlock(xyxy=box, src_is_vertical=vertical, label='text',
                      bubble_layout=shape is not None, bubble_shape=shape)
    block.set_lines_by_xywh([x, y, u - x, v - y])
    block.vertical = vertical
    examine_textblk(block, image.shape[1], image.shape[0])
    block.font_size = max(1., min(u - x, v - y) * .25)
    panel = _panel_ink_region(image, block, ink)
    if panel is not None:
        block.plain_text_panel = True
        block.panel_column_pitch = panel[2]
    else:
        overlay = _overlay_ink_region(image, block, None)
        if overlay is not None:
            block.overlay_columns = overlay.columns
            block.overlay_marks = overlay.marks
            block.font_size = block._detected_font_size = overlay.size
            block.set_font_colors(overlay.fill, overlay.outline)
            block.stroke_width = overlay.stroke
            return block
    _apply_source_style(image, [block], 1., [ink])
    return block
