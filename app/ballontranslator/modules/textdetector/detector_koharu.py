"""Koharu Layout HighRes text regions and instance masks, using RF-DETR."""

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import cv2
import numpy as np

from .base import DEVICE_SELECTOR, TextBlock, TextDetectorBase, register_textdetectors
from .overlay import _overlay_ink_region, ink_radius, refine_ink
from .panel_finder import text_panels
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import examine_textblk, panel_mask_padding, sort_regions
from ballontranslator.utils.bubble_shape import bubble_lobes, partition_bubble, trace_bubble

if TYPE_CHECKING:
    import torch


def _mask_angle(mask: np.ndarray, box: np.ndarray) -> Tuple[float, bool]:
    """Infer rotation and vertical writing from Koharu's mask projection profiles.

    >>> mask = np.zeros((90, 60), bool)
    >>> mask[10:14, 10:50] = mask[40:44, 10:50] = mask[70:74, 10:50] = True
    >>> _mask_angle(mask, np.array([0, 0, 60, 90]))
    (0.0, False)
    """
    # Match koharu-pipeline/stages/detection.rs: sample pixel centers within a 2px margin.
    left, top, right, bottom = box
    height, width = mask.shape
    x1, y1 = max(0, math.floor(left - 2)), max(0, math.floor(top - 2))
    x2, y2 = min(width, math.ceil(right + 2)), min(height, math.ceil(bottom + 2))
    y, x = np.nonzero(mask[y1:y2, x1:x2])
    fallback_vertical = bool(bottom - top > right - left)
    if not len(x):
        return 0.0, fallback_vertical
    x = x.astype(np.float64) + x1 + 0.5
    y = y.astype(np.float64) + y1 + 0.5
    min_x, max_x, min_y, max_y = x.min(), x.max(), y.min(), y.max()
    scores = [float('-inf'), float('-inf')]
    angles = [0.0, 0.0]
    for step in range(-90, 91):
        angle = step * 0.5
        radians = math.radians(angle)
        sin, cos = math.sin(radians), math.cos(radians)
        for direction, (axis_x, axis_y) in enumerate(((-sin, cos), (cos, sin))):
            minimum = (min_x if axis_x >= 0 else max_x) * axis_x + (min_y if axis_y >= 0 else max_y) * axis_y
            maximum = (max_x if axis_x >= 0 else min_x) * axis_x + (max_y if axis_y >= 0 else min_y) * axis_y
            origin = math.floor(minimum)
            length = math.ceil(maximum) - origin + 2
            projection = x * axis_x + y * axis_y - origin
            indices = projection.astype(np.intp)
            fraction = projection - indices
            histogram = np.bincount(indices, weights=1 - fraction, minlength=length)
            histogram += np.bincount(indices + 1, weights=fraction, minlength=length)
            score = float(histogram @ histogram) / len(x)
            if score > scores[direction]:
                scores[direction], angles[direction] = score, angle
    close = abs(scores[0] - scores[1]) <= max(scores) * 0.02
    vertical = fallback_vertical if close else scores[1] > scores[0]
    angle = angles[int(vertical)]
    return (0.0 if abs(angle) < 3 else angle), vertical


_LUMA = np.array([.299, .587, .114])


def _paper_regions(gray: np.ndarray, bubble: np.ndarray) -> Optional[np.ndarray]:
    """Label the light areas of a bubble that outlines keep apart.

    Two bubbles drawn into each other are often found as one bubble; the line
    between them still separates their paper. Letter counters and other small
    light islands are not regions (label 0). Returns None without clear contrast.

    >>> gray = np.full((40, 80), 250, np.uint8)
    >>> gray[:, 39:41] = 20
    >>> bubble = np.zeros((40, 80), bool)
    >>> bubble[5:35, 5:75] = True
    >>> sorted(np.unique(_paper_regions(gray, bubble)[bubble]).tolist())
    [0, 1, 2]
    """
    values = gray[bubble]
    if values.size < 64:
        return None
    dark, light = np.percentile(values, (2, 90))
    if light - dark < 80:
        return None
    paper = ((gray > (light + dark) / 2) & bubble).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
    minimum = max(64, .04 * values.size)
    keep = np.zeros(count, np.int32)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= minimum:
            keep[label] = keep.max() + 1
    return keep[labels]


def _split_by_regions(text: np.ndarray, regions: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Divide a text mask among the paper regions around its letters.

    Each pixel goes to the region whose paper lies nearest. A share under 15%
    of the text, such as letters touching the bubble rim, stays with its
    neighbour. One entry means the text sits in one region; none, in no region.

    >>> text = np.zeros((20, 40), bool)
    >>> text[4:16, 6:12] = text[4:16, 28:34] = True
    >>> regions = np.zeros((20, 40), np.int32)
    >>> regions[:, :19], regions[:, 21:] = 1, 2
    >>> [(region, int(part.sum())) for region, part in _split_by_regions(text, regions)]
    [(1, 72), (2, 72)]
    """
    total = int(np.count_nonzero(text))
    if not total:
        return []
    height, width = text.shape
    radius = max(2, round(min(height, width) * .05))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    near = cv2.dilate(text.astype(np.uint8), kernel).astype(bool)
    candidates = [region for region in np.unique(regions[near]) if region
                  and np.count_nonzero(near & (regions == region)) >= .01 * np.count_nonzero(near)]
    while len(candidates) > 1:
        distances = np.stack([cv2.distanceTransform((~(near & (regions == region))).astype(np.uint8),
                                                    cv2.DIST_L2, 3) for region in candidates])
        owner = distances.argmin(axis=0)
        shares = [np.count_nonzero(text & (owner == index)) for index in range(len(candidates))]
        if min(shares) >= .15 * total:
            return [(int(region), text & (owner == index)) for index, region in enumerate(candidates)]
        candidates.pop(int(np.argmin(shares)))
    return [(int(candidates[0]), text)] if candidates else []


def _fill_holes(region: np.ndarray) -> np.ndarray:
    filled = np.zeros(region.shape, np.uint8)
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 1, -1)
    return filled.astype(bool)


def _containing_bubble(text: np.ndarray, bubbles: List[int], native_masks: np.ndarray) -> Optional[int]:
    """The smallest bubble holding 90% of a native text mask."""
    foreground_y, foreground_x = np.nonzero(text)
    if not len(foreground_x):
        return None
    return next((candidate for candidate in bubbles if np.count_nonzero(
        native_masks[candidate, foreground_y, foreground_x]) >= .9 * len(foreground_x)), None)


class _Found:
    """One text or sound-effect instance: page box, its page mask cropped to the box, native mask."""

    def __init__(self, label: int, score: float, box: List[int], mask: np.ndarray, native: np.ndarray,
                 angle: float, vertical: bool) -> None:
        self.label, self.score, self.box = label, score, box
        self.mask, self.native = mask, native
        self.angle, self.vertical = angle, vertical

    def overlap(self, other: '_Found') -> int:
        x1, y1 = max(self.box[0], other.box[0]), max(self.box[1], other.box[1])
        x2, y2 = min(self.box[2], other.box[2]), min(self.box[3], other.box[3])
        if x2 <= x1 or y2 <= y1:
            return 0
        mine = self.mask[y1 - self.box[1]:y2 - self.box[1], x1 - self.box[0]:x2 - self.box[0]]
        theirs = other.mask[y1 - other.box[1]:y2 - other.box[1], x1 - other.box[0]:x2 - other.box[0]]
        return int(np.count_nonzero(mine & theirs))

    def size(self) -> int:
        return int(np.count_nonzero(self.mask))


def _merge_duplicates(found: List[_Found]) -> List[_Found]:
    """Join overlapping detections of the same lines and drop cross-type copies.

    The model can return a speech group together with each of its columns, or
    the same lettering as text and as a sound effect. Same-type instances that
    share half of the smaller one become their union; a text and a sound effect
    covering each other almost entirely keep the higher score.

    >>> def box(x1, x2, label=0, score=.5):
    ...     return _Found(label, score, [x1, 0, x2, 10], np.ones((10, x2 - x1), bool), np.zeros((4, 4), bool), 0., True)
    >>> [item.box for item in _merge_duplicates([box(0, 10), box(5, 10), box(20, 30)])]
    [[0, 0, 10, 10], [20, 0, 30, 10]]
    >>> [item.label for item in _merge_duplicates([box(0, 10, 0, .3), box(0, 10, 1, .4)])]
    [1]
    """
    merged = True
    while merged:
        merged = False
        for i, first in enumerate(found):
            for j in range(i + 1, len(found)):
                second = found[j]
                shared = first.overlap(second)
                if not shared:
                    continue
                if first.label != second.label:
                    if shared >= .8 * max(first.size(), second.size()):
                        found.pop(j if first.score >= second.score else i)
                        merged = True
                        break
                    continue
                if shared < .5 * min(first.size(), second.size()):
                    continue
                x1, y1 = min(first.box[0], second.box[0]), min(first.box[1], second.box[1])
                x2, y2 = max(first.box[2], second.box[2]), max(first.box[3], second.box[3])
                union = np.zeros((y2 - y1, x2 - x1), bool)
                for item in (first, second):
                    union[item.box[1] - y1:item.box[3] - y1, item.box[0] - x1:item.box[2] - x1] |= item.mask
                best = first if first.score >= second.score else second
                angle, vertical = _mask_angle(union, np.array([0, 0, x2 - x1, y2 - y1]))
                found[i] = _Found(first.label, best.score, [x1, y1, x2, y2], union,
                                  first.native | second.native, angle, vertical)
                found.pop(j)
                merged = True
                break
            if merged:
                break
    return found


def _native_part(found: _Found, part: np.ndarray, page_shape: Tuple[int, int]) -> np.ndarray:
    """The part of an instance's native mask whose page centres fall on ``part`` (a mask over its box)."""
    native = np.zeros_like(found.native)
    rows, columns = np.nonzero(found.native)
    page_height, page_width = page_shape
    y = ((rows + .5) * page_height / native.shape[0]).astype(int) - found.box[1]
    x = ((columns + .5) * page_width / native.shape[1]).astype(int) - found.box[0]
    inside = (y >= 0) & (x >= 0) & (y < part.shape[0]) & (x < part.shape[1])
    native[rows[inside], columns[inside]] = part[y[inside], x[inside]]
    return native


def _split_found(found: _Found, parts: List[np.ndarray], page_shape: Tuple[int, int]) -> List[_Found]:
    """New instances for parts of an instance's mask, each tightened to its own box."""
    result = []
    for part in parts:
        rows, columns = np.nonzero(part)
        top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
        mask = part[top:bottom, left:right]
        box = [found.box[0] + int(left), found.box[1] + int(top), found.box[0] + int(right), found.box[1] + int(bottom)]
        angle, vertical = _mask_angle(mask, np.array([0, 0, right - left, bottom - top]))
        result.append(_Found(found.label, found.score, box, mask, _native_part(found, part, page_shape), angle, vertical))
    return result


def _home_cells(homes: List[int], home_cell: Callable[[int], np.ndarray], members: List[_Found],
                page_size: Tuple[int, int]) -> List[np.ndarray]:
    """Give each member its home's cell; members sharing a home divide it."""
    cells: List[np.ndarray] = [np.empty(0)] * len(members)
    for home in set(homes):
        cell = home_cell(home)
        group = [index for index, value in enumerate(homes) if value == home]
        anchors = np.array([(np.array(members[i].box[:2]) + members[i].box[2:]) / 2 for i in group])
        for index, part in zip(group, partition_bubble(cell, page_size, anchors, [members[i].native for i in group])):
            cells[index] = part
    return cells


class _BubblePaper:
    """Paper regions of the detected bubbles, computed once per bubble on the page grid."""

    def __init__(self, gray: np.ndarray, project: Callable[[int], np.ndarray], native_masks: np.ndarray) -> None:
        self.gray, self.project, self.native_masks = gray, project, native_masks
        self.cache: Dict[int, Optional[Tuple[int, int, np.ndarray]]] = {}

    def regions(self, bubble: int) -> Optional[Tuple[int, int, np.ndarray]]:
        """(x0, y0, labels) over the bubble's page bounding box, or None."""
        if bubble not in self.cache:
            mask = self.project(bubble)
            y, x = np.nonzero(mask)
            result = None
            if len(x):
                x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
                labels = _paper_regions(self.gray[y0:y1, x0:x1], mask[y0:y1, x0:x1])
                if labels is not None and labels.max() >= 2:
                    result = (int(x0), int(y0), labels)
            self.cache[bubble] = result
        return self.cache[bubble]

    def _crop(self, bubble: int, box: List[int]) -> Optional[np.ndarray]:
        """The bubble's region labels over a page box (0 outside the bubble)."""
        found = self.regions(bubble)
        if found is None:
            return None
        x0, y0, labels = found
        crop = np.zeros((box[3] - box[1], box[2] - box[0]), np.int32)
        sx1, sy1 = max(box[0], x0), max(box[1], y0)
        sx2, sy2 = min(box[2], x0 + labels.shape[1]), min(box[3], y0 + labels.shape[0])
        if sx2 > sx1 and sy2 > sy1:
            crop[sy1 - box[1]:sy2 - box[1], sx1 - box[0]:sx2 - box[0]] = labels[sy1 - y0:sy2 - y0, sx1 - x0:sx2 - x0]
        return crop

    def split(self, found: _Found, bubbles: List[int]) -> List[_Found]:
        """Split text whose letters sit on the paper of different bubbles."""
        size = np.count_nonzero(found.native)
        candidates = [bubble for bubble in bubbles if size and np.count_nonzero(
            self.native_masks[bubble] & found.native) >= .1 * size]
        regions = np.zeros(found.mask.shape, np.int64)
        for number, bubble in enumerate(candidates):
            crop = self._crop(bubble, found.box)
            if crop is not None:
                # Smaller bubbles come first and keep the pixels they cover.
                regions = np.where((regions == 0) & (crop > 0), crop + (number + 1) * 1000, regions)
        parts = _split_by_regions(found.mask, regions)
        if len(parts) < 2:
            return [found]
        return _split_found(found, [part for _, part in parts], self.gray.shape)

    def cells(self, bubble: int, members: List[_Found], page_size: Tuple[int, int]) -> Optional[List[np.ndarray]]:
        """Layout cells following the paper regions when the members sit in different ones."""
        found = self.regions(bubble)
        if found is None:
            return None
        homes = []
        for member in members:
            crop = self._crop(bubble, member.box)
            values = crop[member.mask & (crop > 0)] if crop is not None else np.empty(0)
            if not values.size:
                return None
            homes.append(int(np.bincount(values).argmax()))
        if len(set(homes)) < 2:
            return None
        x0, y0, labels = found
        native_bubble = self.native_masks[bubble]
        height, width = native_bubble.shape
        page_height, page_width = self.gray.shape
        rows = ((np.arange(height) + .5) * page_height / height).astype(int) - y0
        columns = ((np.arange(width) + .5) * page_width / width).astype(int) - x0
        row_inside = (rows >= 0) & (rows < labels.shape[0])
        column_inside = (columns >= 0) & (columns < labels.shape[1])

        def home_cell(home: int) -> np.ndarray:
            filled = _fill_holes(labels == home)
            cell = np.zeros_like(native_bubble)
            cell[np.ix_(row_inside, column_inside)] = filled[np.ix_(rows[row_inside], columns[column_inside])]
            return cell & native_bubble

        return _home_cells(homes, home_cell, members, page_size)


def _runs_across(text: np.ndarray, parts: List[np.ndarray], vertical: bool) -> bool:
    """Whether a column (or line) of the text continues from one part into another.

    Letters are joined along the reading direction only, about a third of an
    em, so neighbouring columns stay apart while one column crossing a cut
    becomes a single piece with a real share in two parts.

    >>> text = np.zeros((40, 30), bool)
    >>> text[2:38, 4:12] = text[2:18, 18:26] = text[24:38, 18:26] = True
    >>> top = np.zeros_like(text)
    >>> top[:20] = text[:20]
    >>> _runs_across(text, [top, text & ~top], True)
    True
    >>> right = np.zeros_like(text)
    >>> right[:, 15:] = text[:, 15:]
    >>> _runs_across(text, [right, text & ~right], True)
    False
    """
    runs = _ink_runs(text, vertical)
    em = float(np.median(runs)) / .92 if len(runs) else min(text.shape) * .5
    reach = max(1, round(em / 3))
    kernel = np.ones((reach * 2 + 1, 1) if vertical else (1, reach * 2 + 1), np.uint8)
    count, pieces = cv2.connectedComponents(cv2.dilate(text.astype(np.uint8), kernel))
    pieces[~text] = 0
    shares = np.stack([np.bincount(pieces[part], minlength=count) for part in parts])[:, 1:]
    totals = shares.sum(axis=0)
    second = np.sort(shares, axis=0)[-2]
    return bool(np.any((totals > 0) & (second >= .2 * totals)))


class _BubbleLobes:
    """Bubbles joined at a neck that the detector found as one, per detected bubble.

    Their paper often runs together with no outline between them; the neck in
    the shared outline still tells them apart (see ``bubble_lobes``).
    """

    def __init__(self, native_masks: np.ndarray, page_size: Tuple[int, int]) -> None:
        self.native_masks, self.page_size = native_masks, page_size
        self.cache: Dict[int, List[np.ndarray]] = {}

    def outlines(self, bubble: int) -> List[np.ndarray]:
        if bubble not in self.cache:
            self.cache[bubble] = bubble_lobes(self.native_masks[bubble], self.page_size)
        return self.cache[bubble]

    def _labels(self, bubble: int, box: List[int]) -> Optional[np.ndarray]:
        """Lobe numbers (from 1) over a page box, or None for a bubble of one lobe."""
        outlines = self.outlines(bubble)
        if len(outlines) < 2:
            return None
        labels = np.zeros((box[3] - box[1], box[2] - box[0]), np.int32)
        for number, outline in enumerate(outlines, 1):
            cv2.fillPoly(labels, [np.round(outline - box[:2]).astype(np.int32)], number)
        return labels

    def split(self, found: _Found, bubble: int) -> List[_Found]:
        """Split text whose columns sit in different lobes; text running across the neck stays whole."""
        labels = self._labels(bubble, found.box)
        if labels is None:
            return [found]
        parts = [part for _, part in _split_by_regions(found.mask, labels)]
        if len(parts) < 2 or _runs_across(found.mask, parts, found.vertical):
            return [found]
        page_width, page_height = self.page_size
        return _split_found(found, parts, (page_height, page_width))

    def cells(self, bubble: int, members: List[_Found]) -> Optional[List[np.ndarray]]:
        """Layout cells within the members' lobes; None if one lobe or a member spans two."""
        labels_of = [self._labels(bubble, member.box) for member in members]
        if labels_of[0] is None:
            return None
        homes = []
        for member, labels in zip(members, labels_of):
            shares = np.bincount(labels[member.mask], minlength=len(self.outlines(bubble)) + 1)[1:]
            if not shares.any() or np.sort(shares)[-2] >= .2 * shares.sum():
                return None
            homes.append(int(np.argmax(shares)))
        native = self.native_masks[bubble]
        scale = np.array(self.page_size) / np.array(native.shape[::-1])

        def home_cell(home: int) -> np.ndarray:
            cell = np.zeros(native.shape, np.uint8)
            cv2.fillPoly(cell, [np.round(self.outlines(bubble)[home] / scale - .5).astype(np.int32)], 1)
            return cell.astype(bool) & native

        return _home_cells(homes, home_cell, members, self.page_size)


def _trace_members(parent: np.ndarray, members: list[tuple[TextBlock, _Found]],
                   page_size: tuple[int, int], cells: Optional[list[np.ndarray]] = None) -> None:
    """Give each block a layout outline bounded by the other members of its bubble."""
    cuts = [[] for _ in members]
    if cells is None:
        anchors = np.array([(np.array(b.xyxy[:2]) + b.xyxy[2:]) / 2 for b, _ in members])
        cells = partition_bubble(parent, page_size, anchors, [item.native for _, item in members], cuts=cuts)
    # Opposite sides of a known cut share its exact line. Paper, lobes and
    # nearest-letter assignments instead use the actual neighboring grid cells.
    edges = [{(tuple(start), tuple(end)) for start, end in lines} for lines in cuts]
    for i, ((block, item), cell) in enumerate(zip(members, cells)):
        others = [other for j, other in enumerate(cells) if j != i
                  and not any((end, start) in edges[j] for start, end in edges[i])]
        if others or cuts[i]:
            neighbor = np.logical_or.reduce(others) & ~cell if others else None
            shape = trace_bubble(cell, page_size, block.angle, item.native, neighbor_mask=neighbor, cuts=cuts[i])
        else:
            shape = trace_bubble(cell, page_size, block.angle, item.native)
        block.bubble_shape = shape
        block.bubble_layout = shape is not None


def _source_style(img: np.ndarray, box: Tuple[int, int, int, int], vertical: bool, in_bubble: bool,
                  text_mask: Optional[np.ndarray] = None, *, plain_panel: bool = False,
                  ) -> Tuple[float, Optional[List[int]], Optional[List[int]]]:
    """Measure source lettering in a text box: em size in pixels, ink colour and halo colour.

    The box holds two tones, the lettering and the paper under it. The paper is
    the tone of a plain surround (a bubble or a black band), otherwise the larger
    tone. Text outside a bubble whose paper differs from its surroundings has a
    halo. The em size comes from the column (or line) widths of the ink; with the
    detector's text mask for the box, only ink near the lettering counts, so
    speed lines or tone behind tightly set columns cannot merge them. Returns
    -1 and ``None`` colours for a box with too little contrast to tell.

    >>> page = np.full((60, 60, 3), 255, np.uint8)
    >>> page[10:50, 22:31] = 0
    >>> size, ink, halo = _source_style(page, (15, 5, 40, 55), True, True)
    >>> round(size), ink, halo
    (10, [0, 0, 0], None)
    """
    x1, y1, x2, y2 = box
    crop = np.ascontiguousarray(img[y1:y2, x1:x2])
    if min(crop.shape[:2]) < 4:
        return -1., None, None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, split = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    light = split > 0
    if light.all() or not light.any():
        return -1., None, None
    light_rgb, dark_rgb = np.median(crop[light], axis=0), np.median(crop[~light], axis=0)
    if float(light_rgb @ _LUMA - dark_rgb @ _LUMA) < 60:
        return -1., None, None
    height, width = img.shape[:2]
    pad = max(3, round(min(x2 - x1, y2 - y1) * .08))
    rx1, ry1, rx2, ry2 = max(x1 - pad, 0), max(y1 - pad, 0), min(x2 + pad, width), min(y2 + pad, height)
    ring = np.ones((ry2 - ry1, rx2 - rx1), bool)
    ring[y1 - ry1:y2 - ry1, x1 - rx1:x2 - rx1] = False
    surround = img[ry1:ry2, rx1:rx2][ring].astype(np.float64) @ _LUMA
    plain = surround.size > 0 and float(surround.std()) < 25
    around = float(np.median(surround)) if surround.size else 0.
    # A backing may end at the text box. In that case its outer ring can
    # be the opposite colour from the paper measured inside the box.
    if plain and not plain_panel:
        paper_light = abs(around - light_rgb @ _LUMA) < abs(around - dark_rgb @ _LUMA)
    else:
        paper_light = np.count_nonzero(light) >= light.size / 2
    ink, ink_rgb, paper_rgb = (~light, dark_rgb, light_rgb) if paper_light else (light, light_rgb, dark_rgb)
    halo = None
    if not in_bubble and not plain_panel and surround.size and (not plain or abs(around - paper_rgb @ _LUMA) > 60):
        halo = [int(round(c)) for c in paper_rgb]

    runs = np.empty(0, int)
    if text_mask is not None and text_mask.shape == ink.shape:
        # The mask hugs the strokes; two pixels restore the glyph edges it trims.
        near = cv2.dilate(text_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        runs = _ink_runs(ink & near, vertical)
    if not len(runs):
        runs = _ink_runs(ink, vertical)
    size = -1.
    if len(runs):
        # Ruby and stray marks form narrower runs than the body columns.
        body = runs[runs >= runs.max() * .6]
        # CJK ink spans about 0.92 em across a column or line.
        size = float(np.median(body)) / .92
    return size, [int(round(c)) for c in ink_rgb], halo


def _ink_runs(ink: np.ndarray, vertical: bool) -> np.ndarray:
    """Widths of the ink columns (vertical) or lines, ignoring slivers under three pixels."""
    counts = ink.sum(axis=0 if vertical else 1)
    occupied = counts >= max(2, ink.shape[0 if vertical else 1] * .03)
    edges = np.diff(np.concatenate(([0], occupied.astype(np.int8), [0])))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return runs[runs >= 3]


def _continuous_paper(rgb: np.ndarray, gray: np.ndarray, ink: np.ndarray, size: float) -> bool:
    """Compare the rim of letters with nearby open paper, locally across the box.

    A soft outline on scenery can pass a box-wide contrast test. Compare
    within small tiles so changes in the scenery don't cancel out the rim.
    Keep translucent panels with a minority of tiles over visible artwork.
    """
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    rim = (distance > 1) & (distance <= max(2.5, min(5., .16 * size)))
    clear = distance >= max(4., .35 * size)
    side = max(24, round(2.5 * size))
    colours, offsets = [], []
    for top in range(0, gray.shape[0], side):
        for left in range(0, gray.shape[1], side):
            tile = np.s_[top:top + side, left:left + side]
            far, near = clear[tile], rim[tile]
            if np.count_nonzero(far) < max(12, side * side * .025):
                continue
            colours.append(np.median(rgb[tile][far], axis=0))
            if np.count_nonzero(near) >= 10:
                offsets.append(float(np.median(gray[tile][near])) - float(np.median(gray[tile][far])))
    if not offsets:
        # Speed lines can join every column into one wide projection, so that
        # the expected strip of clear paper never fits inside the crop.
        # Compare the narrow rim to the widest gaps we can actually observe.
        gaps = gray[distance >= max(4., .6 * distance.max())]
        near = gray[rim]
        if gaps.size >= 12 and near.size >= 10 and np.median(near) > np.median(gaps) + 6:
            return False
    if offsets and abs(float(np.median(offsets))) > 6:
        return False
    if len(colours) >= 4:
        # A steady background must be visible well away from the letters.
        # Use RGB here: different colours can have identical luminance.
        delta = np.abs(colours - np.median(colours, axis=0)).max(axis=1)
        if np.count_nonzero(delta > 12) > len(delta) / 3:
            return False
    return True


def _panel_column_pitch(core: np.ndarray, size: float) -> float:
    """Horizontal distance between main column centres, excluding ruby and rules."""
    active = core.sum(axis=0) >= max(2, core.shape[0] * .03)
    spans = np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2)
    body = spans[(spans[:, 1] - spans[:, 0]) >= .6 * size]
    gaps = np.diff(body.mean(axis=1))
    gaps = gaps[(gaps >= .9 * size) & (gaps <= 3 * size)]
    return float(np.median(gaps)) if gaps.size else 0.


def _panel_edges(img: np.ndarray, box: List[int], core: np.ndarray, size: float,
                 threshold: float, inverted: bool) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Follow only accepted glyphs through the detection edge, before dilation."""
    x, y, u, v = box
    pad = panel_mask_padding(size)
    l, t = max(0, x - pad), max(0, y - pad)
    r, b = min(img.shape[1], u + pad), min(img.shape[0], v + pad)
    gray = cv2.cvtColor(img[t:b, l:r], cv2.COLOR_RGB2GRAY)
    dark = gray > threshold if inverted else gray <= threshold
    inside = np.s_[y - t:v - t, x - l:u - l]
    # Rejected components (rules, ornaments) cannot seed a continuation.
    dark[inside] = core
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    attached = np.zeros(len(stats), bool)
    attached[labels[inside][core != 0]] = True
    # If the edge meets a frame or the illustration, don't follow it.
    attached &= stats[:, 2:4].max(axis=1) <= 2.5 * size
    extended = attached[labels].astype(np.uint8)
    extended[inside] = core
    return [l, t, r, b], extended, 255 - gray if inverted else gray


def _panel_strokes(img: np.ndarray, block: TextBlock, text_mask: np.ndarray) -> Optional[np.ndarray]:
    """Return only the original box for callers that need a box-sized mask."""
    region = _panel_ink_region(img, block, text_mask)
    if region is None:
        return None
    (l, t, _, _), strokes, _ = region
    x, y, u, v = block.xyxy
    return strokes[y - t:v - t, x - l:u - l]


def _panel_ink_region(img: np.ndarray, block: TextBlock, text_mask: np.ndarray
                      ) -> Optional[Tuple[List[int], np.ndarray, float]]:
    """Find plain lettering on a continuous backing, independently of OCR length.

    Only use a narrow mask when the same paper is visible between the letters
    and away from them. A bright rim on scenery is not evidence of a panel.

    >>> page = np.full((60, 40, 3), 220, np.uint8)
    >>> page[8:48:8, 15:21] = 0
    >>> block = TextBlock(xyxy=[0, 0, 40, 60], label='text', src_is_vertical=True)
    >>> _panel_strokes(page, block, page[:, :, 0] == 0) is not None
    True
    """
    if (block.label != 'text' or block.bubble_layout or block.bubble_shape is not None
            or not block.src_is_vertical or abs(block.angle) > 2):
        return None
    x1, y1, x2, y2 = block.xyxy
    rgb = img[y1:y2, x1:x2]
    if min(rgb.shape[:2]) < 8 or text_mask.shape != rgb.shape[:2] or not text_mask.any():
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    threshold, split = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    # Work in dark-on-light coordinates for both polarities.
    inverted = np.count_nonzero(split) < split.size / 2
    if inverted:
        split, gray = 255 - split, 255 - gray
    ink = split == 0
    area = int(ink.sum())
    if not 0 < area < .36 * ink.size:
        return None
    paper = gray[~ink]
    level = float(np.median(paper))
    contrast = level - float(np.median(gray[ink]))
    if contrast < 80 or paper.std() > 22:
        return None
    widths = _ink_runs(ink, True)
    if not len(widths):
        return None
    size = float(np.median(widths[widths >= .6 * widths.max()]))
    # The instance prediction can miss small punctuation or ruby. Require
    # independent support for the text as a whole, then restore fine edges.
    radius = min(32, max(2, round(.22 * size)))
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
    near = cv2.dilate(text_mask.astype(np.uint8), kernel) != 0
    if np.count_nonzero(ink & ~near) > .06 * area:
        return None
    edge = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    field = ~edge
    if field.sum() < .12 * ink.size or not (edge & ~ink).any():
        return None
    if abs(float(np.median(gray[edge & ~ink])) - float(np.median(gray[field]))) > 18:
        return None
    if not _continuous_paper(rgb, gray, ink, size):
        return None
    # Do not erase rules, frame edges or isolated decoration on the backing.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    keep = stats[:, 2:4].max(axis=1) <= 2.5 * size
    # Touching glyphs can form tall components, but a narrow rule or a
    # rectangular frame must not qualify merely by crossing one glyph.
    overlap = np.bincount(labels[text_mask != 0], minlength=len(stats))
    keep |= ((stats[:, 2] >= .45 * size) & (stats[:, 2] <= 1.5 * size)
             & (overlap >= .6 * stats[:, 4]))
    keep[0] = False
    # A detector may omit an entire glyph. Allow one more character along
    # a supported column, without extending the mask into the next column.
    reach = min(ink.shape[0], round(1.5 * size))
    column = cv2.dilate(near.astype(np.uint8), np.ones((2 * reach + 1, 1), np.uint8))
    keep &= np.bincount(labels[column != 0], minlength=len(stats)) > 0
    core = keep[labels].astype(np.uint8)
    # A detached dot can lie just beyond a narrow instance prediction.
    # Recover only tiny ink fragments close to a confirmed stroke and on
    # a track occupied by lettering elsewhere. Don't bridge a blank gutter.
    tiny = (~keep) & (stats[:, 4] <= max(4, .055 * size ** 2))
    tiny[0] = False
    if tiny.any():
        radius = max(2, round(.55 * size))
        nearby = cv2.dilate(core, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2,
        ))
        track = core.sum(axis=0) >= max(2, .03 * core.shape[0])
        supported = (nearby != 0) & track[None, :]
        tiny &= np.bincount(labels[supported], minlength=len(stats)) == stats[:, 4]
        core[tiny[labels]] = 1
    if core.sum() < area * .9:
        return None
    pitch = _panel_column_pitch(core, size)
    box, core, gray = _panel_edges(img, block.xyxy, core, size, threshold, inverted)
    # Include antialiasing without recruiting disconnected dark artwork.
    tile = np.ones((3, 3), np.uint8)
    rejected = (gray <= (254 - threshold if inverted else threshold)) & (core == 0)
    fringe = (gray < level - .12 * contrast) & ~rejected
    core |= cv2.dilate(core, tile) & fringe
    # Sharpened scans have a pale fringe next to the dark antialiasing.
    # Limit its coverage to the immediate neighbours of the lettering.
    radius = 2 if size >= 20 else 1
    strokes = cv2.dilate(core, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2,
    )) * 255
    strokes[rejected] = 0
    # Speed lines can inflate the estimated column width and pass the
    # size-dependent ink test. Check the finished mask at a fixed radius.
    # A full rectangle is the fallback when no instance prediction exists.
    if not text_mask.all():
        l, t, _, _ = box
        support = np.zeros_like(strokes)
        support[y1 - t:y2 - t, x1 - l:x2 - l] = text_mask != 0
        near = cv2.dilate(support, np.ones((13, 13), np.uint8))
        if np.count_nonzero((strokes != 0) & (near == 0)) > .13 * np.count_nonzero(strokes):
            return None
    return box, strokes, pitch


def _apply_source_style(img: np.ndarray, blocks: List[TextBlock], multiplier: float,
                        text_masks: Optional[List[np.ndarray]] = None) -> None:
    """Give each block its source ink, halo and size; automatic layout caps fitting at that size.

    Bubble dialogue and free text (narration) are evened separately: sizes
    within a fifth of their page median take that median, as a page's dialogue
    normally shares one size while narration often differs; sound effects keep
    their own. Text that could not be measured (low contrast or slanted) takes
    the median too, so fitting never grows it without a limit.

    >>> page = np.full((60, 120, 3), 255, np.uint8)
    >>> page[10:50, 22:31] = page[10:50, 82:92] = 0
    >>> blocks = [TextBlock(xyxy=[15, 5, 40, 55], src_is_vertical=True, label='text'),
    ...           TextBlock(xyxy=[75, 5, 100, 55], src_is_vertical=True, label='text')]
    >>> _apply_source_style(page, blocks, 1.)
    >>> blocks[0]._detected_font_size == blocks[1]._detected_font_size > 0
    True
    """
    sizes = {}
    for index, block in enumerate(blocks):
        size, ink, halo = _source_style(
            img, tuple(block.xyxy), bool(block.src_is_vertical), bool(block.bubble_layout),
            text_masks[index] if text_masks else None, plain_panel=block.plain_text_panel,
        )
        if ink is not None:
            block.fg_colors = ink
            # Without a halo the stroke takes the ink colour, so the OCR stage's
            # contrast check leaves its width at zero.
            block.bg_colors = halo if halo is not None else ink
        if size > 0 and abs(block.angle) <= 8:
            sizes[id(block)] = size
    medians = {}
    for in_bubble in (False, True):
        group = [sizes[id(block)] for block in blocks if id(block) in sizes and block.label == 'text'
                 and bool(block.bubble_layout) == in_bubble]
        medians[in_bubble] = float(np.median(group)) if group else 0.
    for block in blocks:
        size = sizes.get(id(block))
        if block.plain_text_panel and size is not None:
            block.font_size = block._detected_font_size = size * min(1., multiplier)
            continue
        # A group with no measured size on the page borrows the other group's median.
        median = medians[bool(block.bubble_layout)] or medians[not block.bubble_layout]
        if block.label == 'text' and median > 0 and (size is None or median * .8 <= size <= median * 1.25):
            size = median
        if size is not None:
            block.font_size = block._detected_font_size = size * multiplier


@register_textdetectors('koharu')
class KoharuDetector(TextDetectorBase):
    """Load local Koharu weights only when the module worker requests them.

    >>> detector = KoharuDetector()
    >>> detector.name, detector.all_model_loaded()
    ('koharu', False)
    >>> detector.get_param_value('label')
    {'text': True, 'onomatopoeia': True}
    """

    dependencies = [
        'torch', 'torchvision', 'rfdetr==1.7.0', 'transformers>=5.1,<6', 'safetensors',
    ]
    download_file_list = [{
        'url': 'https://huggingface.co/mayocream/koharu-layout-highres/resolve/68077eb09401a46e548190ff2786bd405113ea8b/',
        'files': ['model.safetensors', 'config.json'],
        'sha256_pre_calculated': [
            '03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255',
            'ef4697d18fcdab4e9237e1e6890ea6e7efe4efa063f0088e3600e43fb72a7c29',
        ],
        'save_dir': 'data/models/koharu-layout-highres',
        'concatenate_url_filename': 1,
    }]
    _load_model_keys = {'model'}
    params = {
        'model path': {
            'type': 'selector',
            'options': ['data/models/koharu-layout-highres/model.safetensors'],
            'value': 'data/models/koharu-layout-highres/model.safetensors',
            'editable': True, 'path_selector': True,
            'path_filter': '*.safetensors', 'size': 'median',
            'display_name': 'Model path',
            'description': 'Default files download automatically. Custom weights need config.json in the same folder.',
        },
        'device': DEVICE_SELECTOR(not_supported=['xpu', 'privateuseone']),
        'detect size': {
            'type': 'selector', 'options': [768, 1152, 1536, 1920], 'value': 1152,
            'display_name': 'Detect size',
            'description': '1152 by default. Larger sizes may recover small text but use more memory.',
        },
        'text threshold': {
            'value': 0.25, 'display_name': 'Text threshold',
            'description': 'Minimum text confidence, from 0 to 1.',
        },
        'onomatopoeia threshold': {
            'value': 0.3, 'display_name': 'SFX threshold',
            'description': 'Minimum sound-effect confidence, from 0 to 1.',
        },
        'label': {
            'type': 'check_group', 'value': {'text': True, 'onomatopoeia': True},
            'display_name': 'Types',
            'description': (
                'text: dialogue/captions. onomatopoeia: sound effects. '
                'Unchecked types add no blocks or cleanup masks.'
            ),
        },
        'font size multiplier': {
            'value': 1.0, 'display_name': 'Font size multiplier',
            'description': 'Scales the measured source size. Auto layout fits translated text up to that size.',
        },
        'description': (
            'Best suited to conventional manga, with limited training on '
            'Western comics and CG artwork.'
        ),
    }

    def __init__(self, **params: object) -> None:
        self.params = deepcopy(self.params)
        self.model = None
        self.num_select = 160
        # Sanitize saved values before BaseModule's permissive type coercion.
        clean = {}
        for key, content in params.items():
            if key.startswith('__') or key == 'description':
                continue
            value = content.get('value', content) if isinstance(content, dict) else content
            if key == 'label' and isinstance(value, dict):
                labels = self.params['label']['value'].copy()
                for label, enabled in value.items():
                    if label in labels and isinstance(enabled, bool):
                        labels[label] = enabled
                    else:
                        self.logger.warning('Discard invalid Koharu label %r: %r', label, enabled)
                value = labels
            try:
                clean[key] = self._validate_param(key, value)
            except (ValueError, TypeError, OverflowError) as error:
                self.logger.warning('Discard invalid Koharu setting %r: %s', key, error)
        super().__init__(**clean)

    def _validate_param(self, key: str, value: object) -> object:
        if key not in self.params or key.startswith('__') or key == 'description':
            raise ValueError(f'Unknown setting: {key}')
        if key == 'label':
            if (not isinstance(value, dict) or set(value) != {'text', 'onomatopoeia'}
                    or any(not isinstance(enabled, bool) for enabled in value.values())):
                raise ValueError('Labels must specify true/false for text and onomatopoeia')
            return value.copy()
        if key in {'model path', 'device'}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{key} must be a non-empty string')
            if key == 'device' and value not in {'cpu', 'cuda', 'mps'}:
                raise ValueError('Device must be cpu, cuda or mps')
            return value
        if isinstance(value, bool):
            raise ValueError(f'{key} must be numeric')
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f'{key} must be finite')
        if key.endswith('threshold') and not 0 <= number <= 1:
            raise ValueError(f'{key} must be between 0 and 1')
        if key == 'font size multiplier' and number <= 0:
            raise ValueError('Font size multiplier must be positive')
        if key == 'detect size':
            if not number.is_integer():
                raise ValueError(f'{key} must be an integer')
            if int(number) not in self.params[key]['options']:
                raise ValueError('Detect size must be 768, 1152, 1536 or 1920')
            return int(number)
        return number

    def updateParam(self, param_key: str, param_content: object) -> None:
        try:
            value = self._validate_param(param_key, param_content)
        except (ValueError, TypeError, OverflowError) as error:
            # Settings edits arrive through Qt slots; reject without escaping into Qt.
            self.logger.warning('Rejected Koharu setting %r: %s', param_key, error)
            return
        if value == self.get_param_value(param_key):
            return
        self.set_param_value(param_key, value, convert_dtype=False)
        if param_key in {'model path', 'device'}:
            # The existing module worker owns the next load, never the settings UI.
            self.unload_model()

    def _load_model(self) -> None:
        if self.model is not None:
            return
        path = Path(self.get_param_value('model path'))
        config_path = path.with_name('config.json')
        if not path.is_file() or not config_path.is_file():
            raise FileNotFoundError(
                'Koharu needs model.safetensors and config.json together. '
                f'Check Model path (currently {path}), or select the default path '
                'and reload Koharu to download its files automatically.'
            )
        with config_path.open(encoding='utf-8') as handle:
            config = json.load(handle)
        if (not isinstance(config, dict) or config.get('architecture') != 'RFDETRSeg2XLarge'
                or config.get('classes') != {'0': 'text', '1': 'onomatopoeia', '2': 'bubble', '3': 'panel'}):
            raise ValueError('Expected a Koharu RFDETRSeg2XLarge config with text, onomatopoeia, bubble and panel classes')
        resolution, num_select = config.get('resolution'), config.get('num_select')
        if type(resolution) is not int or resolution <= 0 or resolution % 24:
            raise ValueError('Koharu config resolution must be a positive multiple of 24')
        if type(num_select) is not int or not 1 <= num_select <= 1500:
            raise ValueError('Koharu config num_select must be between 1 and 1500')
        try:
            from rfdetr import RFDETRSeg2XLarge
            from safetensors.torch import load_file
        except ImportError as error:
            raise ImportError(
                'Koharu requires Python 3.10+, rfdetr==1.7.0, transformers>=5.1,<6 '
                'and safetensors. Install its optional dependencies in the module settings.'
            ) from error
        # Keep checkpoint positional embeddings at their trained size even when
        # inference is smaller; pretrain_weights=None prevents unrelated downloads.
        model = RFDETRSeg2XLarge(
            pretrain_weights=None, resolution=resolution,
            positional_encoding_size=resolution // 12,
            num_classes=4, num_select=num_select, device='cpu',
        ).model.model
        model.load_state_dict(load_file(str(path)), strict=True)
        model = model.to(self.get_param_value('device')).eval()
        self.num_select = num_select
        self.model = model

    def _detect(
        self, img: np.ndarray, proj: Optional[ProjImgTrans] = None,
    ) -> Tuple[np.ndarray, List[TextBlock]]:
        import torch
        import torch.nn.functional as F

        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8 or not all(img.shape[:2]):
            raise ValueError('Koharu expects a non-empty RGB uint8 image')
        if not any(self.get_param_value('label').values()):
            return np.zeros(img.shape[:2], np.uint8), []
        size = self.get_param_value('detect size')
        with torch.inference_mode():
            pixels = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0)
            pixels = pixels.to(device=self.get_param_value('device'), dtype=torch.float32) / 255
            # Match Koharu's bilinear RGB resize and ImageNet normalization.
            pixels = F.interpolate(pixels, (size, size), mode='bilinear', align_corners=False)
            mean = pixels.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = pixels.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            output = self.model((pixels - mean) / std)
            mask, blocks, text_masks = self._postprocess(output, img.shape[:2], img)
        right_to_left = any(block.vertical for block in blocks)
        panels = text_panels(img, [block.xyxy for block in blocks], right_to_left)
        if panels is not None:
            # Page-wide ordering interleaves side-by-side panels and splits
            # one speaker's lines; translation reads blocks in this order.
            masks = {id(block): text_mask for block, text_mask in zip(blocks, text_masks)}
            blocks = [block for indices in panels
                      for block in sort_regions([blocks[index] for index in indices], right_to_left)]
            text_masks = [masks[id(block)] for block in blocks]
        lettering = []
        overlays = []
        for block, text_mask in zip(blocks, text_masks):
            region = _panel_ink_region(img, block, text_mask)
            if region is not None:
                box, strokes, block.panel_column_pitch = region
                block.plain_text_panel = True
                lettering.append((block.xyxy, box, strokes))
                continue
            overlay = _overlay_ink_region(img, block, text_mask)
            if overlay is not None:
                overlays.append((block, overlay))
                lettering.append((block.xyxy, overlay.box, overlay.mask))
        # Keep the original page medians for all ordinary blocks. Apply the
        # separately measured ink and rim only to confirmed overlays.
        multiplier = self.get_param_value('font size multiplier')
        _apply_source_style(img, blocks, multiplier, text_masks)
        for block, overlay in overlays:
            block.overlay_columns = overlay.columns
            block.overlay_marks = overlay.marks
            block.font_size = block._detected_font_size = overlay.size * min(1., multiplier)
            block.set_font_colors(overlay.fill, overlay.outline)
            block.stroke_width = overlay.stroke
        if not lettering:
            return self._refine_mask(mask), blocks

        # Remove precise instances before page-scale dilation can join columns.
        # Two fragments of the same paragraph may overlap in the gutter.
        margin = 2 * self._mask_radius(mask)
        ordinary = mask.copy()
        for (x1, y1, x2, y2), _, _ in lettering:
            ordinary[max(0, y1 - margin):y2 + margin, max(0, x1 - margin):x2 + margin] = 0
        for block in blocks:
            if not block.uses_stroke_mask:
                x1, y1, x2, y2 = block.xyxy
                # Restore neighbouring instances, never another panel's raw mask.
                x1, y1 = max(0, x1 - 2), max(0, y1 - 2)
                ordinary[y1:y2 + 2, x1:x2 + 2] = mask[y1:y2 + 2, x1:x2 + 2]
        refined = self._refine_mask(ordinary)
        for _, (x1, y1, x2, y2), strokes in lettering:
            refined[y1:y2, x1:x2] |= strokes
        return refined, blocks

    def _postprocess(
        self, output: Dict[str, 'torch.Tensor'], image_shape: Tuple[int, int],
        img: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[TextBlock], List[np.ndarray]]:
        """Select query/class pairs before projecting masks, as in Koharu's processor.

        Also returns each block's text mask cropped to its box, for measuring the
        source lettering. With the page image, text whose letters sit on the
        paper of two bubbles is split, and bubbles found as one are laid out by
        the paper regions their outlines separate. Bubbles joined at a neck are
        told apart by their outline alone: text with columns in both lobes is
        split, and each block is laid out in its own lobe. Overlapping
        detections of the same lines become one block either way.

        >>> import torch
        >>> output = {'pred_logits': torch.full((1, 300, 5), -20.),
        ...           'pred_boxes': torch.zeros(1, 300, 4),
        ...           'pred_masks': torch.zeros(1, 300, 1, 1)}
        >>> mask, blocks, text_masks = KoharuDetector()._postprocess(output, (4, 6))
        >>> mask.shape, bool(mask.any()), blocks, text_masks
        ((4, 6), False, [], [])
        """
        import torch
        import torch.nn.functional as F

        height, width = image_shape
        mask = np.zeros(image_shape, np.uint8)
        logits = output['pred_logits'][0]
        scores, indexes = logits.sigmoid().flatten().topk(self.num_select)
        labels = indexes % logits.shape[-1]
        queries = indexes // logits.shape[-1]
        enabled = self.get_param_value('label')
        thresholds = scores.new_tensor([
            self.get_param_value('text threshold') if enabled['text'] else float('inf'),
            self.get_param_value('onomatopoeia threshold') if enabled['onomatopoeia'] else float('inf'),
            .5, float('inf'), float('inf'),
        ])
        keep = scores > thresholds[labels]
        queries = queries[keep]
        labels = labels[keep].cpu().tolist()
        class_scores = logits.sigmoid()[queries].cpu().numpy()
        sound_queries = {query for query, label in zip(queries.tolist(), labels) if label == 1}
        boxes = output['pred_boxes'][0, queries]
        boxes = torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), dim=-1)
        boxes = (boxes * boxes.new_tensor([width, height, width, height])).cpu().numpy()
        # Transfer native masks once; projecting one at a time avoids an N-by-page allocation.
        masks = output['pred_masks'][0, queries].cpu()
        native_masks = masks.numpy() > 0
        mask_scale = np.array([native_masks.shape[2] / width, native_masks.shape[1] / height])
        bubbles = sorted((i for i, label in enumerate(labels) if label == 2),
                         key=lambda i: np.count_nonzero(native_masks[i]))
        kept_scores = scores[keep].cpu().numpy()
        multiplier = self.get_param_value('font size multiplier')
        paper = None
        if img is not None and bubbles:

            def project(bubble: int) -> np.ndarray:
                return F.interpolate(masks[bubble][None, None], image_shape, mode='bilinear',
                                     align_corners=False)[0, 0].numpy() > 0

            paper = _BubblePaper(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), project, native_masks)
        lobes = _BubbleLobes(native_masks, (width, height))
        found: List[_Found] = []
        for index, (label, box, instance) in enumerate(zip(labels, boxes, masks)):
            if label == 2:
                continue
            if not np.isfinite(box).all():
                raise ValueError('Koharu returned non-finite box coordinates')
            x1, y1 = np.maximum(np.floor(box[:2]), 0).astype(int)
            x2, y2 = np.minimum(np.ceil(box[2:]), [width, height]).astype(int)
            if x2 <= x1 or y2 <= y1:
                continue
            # Keep cells intersecting the text box; outliers must not guide bubble layout.
            mx1, my1 = np.floor(np.array([x1, y1]) * mask_scale).astype(int)
            mx2, my2 = np.ceil(np.array([x2, y2]) * mask_scale).astype(int)
            text_mask = native_masks[index]
            text_mask[:my1] = text_mask[my2:] = False
            text_mask[:, :mx1] = text_mask[:, mx2:] = False
            bubble = _containing_bubble(text_mask, bubbles, native_masks)
            if label == 0 and bubble is None and class_scores[index, 1] >= .8 * class_scores[index, 0]:
                # Koharu labels some free sound effects (slanted or outlined lettering) as text
                # while scoring them nearly as high as sound effects; they follow the sound
                # effect setting. Bubble text keeps its label: voiced sounds there are speech.
                if not enabled['onomatopoeia'] or queries[index].item() in sound_queries:
                    continue
                label = 1
            projected = F.interpolate(instance[None, None], image_shape, mode='bilinear', align_corners=False)
            foreground = projected[0, 0].numpy() > 0
            mask[foreground] = 255
            angle, vertical = _mask_angle(foreground, box)
            item = _Found(label, float(kept_scores[index]), [int(x1), int(y1), int(x2), int(y2)],
                          foreground[y1:y2, x1:x2].copy(), text_mask, angle, vertical)
            found.extend(paper.split(item, bubbles) if paper is not None and label == 0 else [item])
        blocks = []
        text_masks = {}
        associations = {i: [] for i in bubbles}
        items = []
        for item in _merge_duplicates(found):
            bubble = _containing_bubble(item.native, bubbles, native_masks)
            parts = lobes.split(item, bubble) if bubble is not None and item.label == 0 else [item]
            items.extend((part, bubble) for part in parts)
        for item, bubble in items:
            x1, y1, x2, y2 = item.box
            block = TextBlock(
                xyxy=[x1, y1, x2, y2], src_is_vertical=item.vertical,
                label=('text', 'onomatopoeia')[item.label],
            )
            block.set_lines_by_xywh([x1, y1, x2 - x1, y2 - y1], angle=-item.angle)
            block.vertical = item.vertical
            examine_textblk(block, width, height)
            # Keep half-degree precision after the integer line-geometry estimates.
            block.angle = item.angle
            # The OCR crop is a region, not a measured source line. Keep a
            # numeric fallback; _apply_source_style replaces it with the
            # measured lettering size when the box has legible contrast.
            block.font_size = max(1., min(x2 - x1, y2 - y1) * .25) * multiplier
            block._detected_font_size = -1
            blocks.append(block)
            text_masks[id(block)] = item.mask
            if bubble is not None:
                associations[bubble].append((block, item))
        for bubble, members in associations.items():
            if not members:
                continue
            found_members = [item for _, item in members]
            cells = None
            if paper is not None and len(members) > 1:
                cells = paper.cells(bubble, found_members, (width, height))
            if cells is None:
                cells = lobes.cells(bubble, found_members)
            _trace_members(native_masks[bubble], members, (width, height), cells)
        blocks = sort_regions(blocks)
        return mask, blocks, [text_masks[id(block)] for block in blocks]

    @staticmethod
    def _mask_radius(mask: np.ndarray) -> int:
        return ink_radius(mask.shape)

    def _refine_mask(self, mask: np.ndarray) -> np.ndarray:
        """Clean the union of enabled instances without changing detection geometry.

        >>> detector = KoharuDetector()
        >>> mask = np.zeros((16, 16), np.uint8)
        >>> mask[8, 8] = 255
        >>> cleaned = detector._refine_mask(mask)
        >>> int(np.count_nonzero(cleaned)), int(np.count_nonzero(mask))
        (5, 1)
        """
        return refine_ink(mask, self._mask_radius(mask))
