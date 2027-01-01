"""Check existing repairs and resolve lost ink in overlapping selections."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Sequence

import cv2
import numpy as np

from ballontranslator.modules.inpaint.base import stroke_mask_region
from ballontranslator.modules.textdetector.hand_drawn import covered_blocks
from ballontranslator.utils.erase_mask import unpack_mask
from ballontranslator.utils.textblock import TextBlock

from .selected_detection import _coincides, _redrawn, restrict_mask

if TYPE_CHECKING:
    from .selected_run import SelectionRun
    from .text_engine.item import TextBlkItem


class PartialRepair(NamedTuple):
    """Only paint cut or missing strokes. Already clean strokes may still be shared."""
    box: list[int]
    paint: np.ndarray
    shared: np.ndarray


def _intersects(a: Sequence[int], b: Sequence[int]) -> bool:
    return (min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]))


def blockers(run: SelectionRun, index: int, rect: Sequence[int], target: TextBlock,
             *, translated: list[int] | None = None) -> list[int]:
    """Exclude full redraws, kept artwork and other selections from partial release."""
    partial = []
    for j, old in enumerate(run.page):
        if (j == index or j in run.indices or j in run.skipped or old.keep_original
                or not _intersects(target.xyxy, old.xyxy)):
            continue
        if not _redrawn(rect, target, old):
            partial.append(j)
        elif translated is not None and str(old.translation or '').strip():
            # Fitting can expand a partial translation to the whole bubble.
            # Full redraws need no ink override, but both texts remain visible.
            translated.append(j)
    return partial


def _area(box: Sequence[int], bounds: Sequence[int]) -> tuple[slice, slice]:
    x, y = box[:2]
    l, t, r, b = bounds
    return np.s_[max(0, t - y):max(0, b - y), max(0, l - x):max(0, r - x)]


def _line_ink(source: TextBlock, box: list[int], mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use detected lines, not the much larger editable balloon, as stroke seeds."""
    inside = np.zeros_like(mask)
    for line in source.lines:
        points = np.asarray(line, np.int32).reshape(-1, 2)
        if len(points) >= 3:
            cv2.fillConvexPoly(inside, points - np.int32(box[:2]), 1)
    for bounds in source.overlay_columns + source.overlay_marks:
        inside[_area(box, bounds)] = 1
    bubble = np.ones_like(mask, bool)
    if source.bubble_shape is not None:
        from ballontranslator.utils.bubble_shape import bubble_path
        from qtpy.QtCore import QRectF
        from qtpy.QtGui import QTransform

        frame = QRectF(*source.bubble_shape.frame)
        center = frame.center()
        transform = QTransform().translate(center.x(), center.y()).rotate(source.angle)
        transform.translate(-center.x(), -center.y())
        shape = bubble_path(source.bubble_shape.nodes, frame)
        points = transform.map(shape).toFillPolygon()
        polygon = np.int32([(p.x() - box[0], p.y() - box[1]) for p in points])
        if len(polygon) >= 3:
            bubble = np.zeros_like(mask)
            cv2.fillPoly(bubble, [polygon], 1)
            bubble = bubble.astype(bool)
    return inside.astype(bool) & bubble, bubble


def _conflict(i: int, j: int) -> ValueError:
    return ValueError(f'第 {i + 1} 框与第 {j + 1} 框重叠，无法分清原字。本次未应用。'
                      '请调整新框范围，只框住要翻译的原字。')


def _written(run: SelectionRun, box: list[int], active: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Separate registered repairs on the target from manual work and adjacent text."""
    x, y, r, b = box
    project = run.project
    original = project.img_array[y:b, x:r]
    image = project.inpainted_array[y:b, x:r]
    changed = image != original
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    saved = project.mask_array[y:b, x:r] > 0
    done = saved & changed
    recorded = np.zeros_like(done)
    protected = np.zeros_like(done)
    for j, old in enumerate(run.page):
        record = old.erase_mask
        if not record:
            continue
        _, l, t, w, h, _ = record
        bounds = [l, t, l + w, t + h]
        if _intersects(box, bounds):
            here = _area(box, bounds)
            ink = unpack_mask(record)[_area(bounds, box)] > 0
            done[here] |= ink & (saved[here] | changed[here])
            # A missing mask must not authorize a repaint over changed artwork.
            owners = recorded if j in active else protected
            owners[here] |= ink & saved[here]
    return done, recorded & ~protected


def _record_bounds(run: SelectionRun, box: list[int], active: list[int],
                   rect: Sequence[int], shape: tuple[int, ...]) -> list[int]:
    """Include a prior crop's overhanging ink only within the new drawing."""
    x, y, r, b = box
    for j in active:
        record = run.page[j].erase_mask
        if not record:
            continue
        _, l, t, w, h, _ = record
        bounds = [max(0, l, rect[0]), max(0, t, rect[1]),
                  min(shape[1], l + w, rect[2]), min(shape[0], t + h, rect[3])]
        if _intersects(box, bounds):
            x, y = min(x, bounds[0]), min(y, bounds[1])
            r, b = max(r, bounds[2]), max(b, bounds[3])
    return [x, y, r, b]


def brushed_original(run: SelectionRun, index: int) -> bool:
    """Verify a legacy brush repair without giving its pixels to the text box."""
    project = run.project
    # Detection can shrink the new box to just one letter. Inspect the whole
    # saved source, including any portion the brush might have missed.
    h, w = project.img_array.shape[:2]
    x, y, r, b = np.clip(run.drawn[index], 0, [w, h, w, h]).astype(int)
    area = np.s_[y:b, x:r]
    saved = project.mask_array[area] != 0
    if not saved.any():
        return False

    def detail(image: np.ndarray) -> np.ndarray:
        crop = image[area].reshape(b - y, r - x, -1)[:, :, :3]
        paper = np.median(crop, axis=(0, 1)).astype(np.int16)
        return np.any(np.abs(crop - paper) > 12, axis=2)

    # A filled mask alone says nothing about what was actually removed.
    # Require visible source ink, coverage and a clean current background.
    ink = detail(project.img_array)
    return bool(ink.any() and saved[ink].all() and not detail(project.inpainted_array).any())


def _has_detail(run: SelectionRun, rect: Sequence[int], old: TextBlock) -> bool:
    """If neither detector can isolate the ink, never guess across a visible overlap."""
    l, t, r, b = old.xyxy
    x, y, u, v = rect
    image = run.project.img_array
    h, w = image.shape[:2]
    left, top, right, bottom = max(0, x, l), max(0, y, t), min(w, u, r), min(h, v, b)
    if left >= right or top >= bottom:
        return False
    # Estimate the paper from the overlap alone. Two pixels of context let
    # a clipped stroke continue out of the strip, without treating lettering
    # wholly outside it or isolated JPEG specks as a conflict.
    x0, y0 = max(0, left - 2), max(0, top - 2)
    crop = image[y0:bottom + 2, x0:right + 2]
    strip = np.s_[top - y0:bottom - y0, left - x0:right - x0]
    channels = crop.reshape(*crop.shape[:2], -1)[:, :, :3]
    paper = np.median(channels[strip], axis=(0, 1)).astype(np.int16)
    ink = np.any(np.abs(channels - paper) > 12, axis=2)
    if not ink[strip].any():
        return False
    _, labels = cv2.connectedComponents(ink.view(np.uint8))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return bool((sizes[labels[strip]] >= 3).any())


def _neighbour(old: TextBlock, target: TextBlock | None, candidates: Sequence[TextBlock]) -> bool:
    """An existing separate balloon keeps the original rectangular protection.

    Fitting expands xyxy to the balloon. The saved lettering still identifies
    its own detection, even where that balloon grazes another text column.
    """
    if not len(old.lines):
        return False
    points = np.asarray(old.lines).reshape(-1, 2)
    original = [*points.min(axis=0), *points.max(axis=0)]
    return any(b is not target and _coincides(original, b.xyxy) and _intersects(old.xyxy, b.xyxy)
               for b in candidates)


def _check_missed_neighbours(run: SelectionRun, i: int, neighbours: set[int]) -> None:
    """Stop only if a known neighbour would clip interior ink of a missed sentence."""
    image = run.project.img_array
    x, y, r, b = run.hand_regions[i]
    bounds = [max(0, x), max(0, y), min(image.shape[1], r), min(image.shape[0], b)]
    x, y, r, b = bounds
    if x >= r or y >= b:
        return
    crop = image[y:b, x:r].reshape(b - y, r - x, -1)[:, :, :3]
    paper = np.median(crop, axis=(0, 1)).astype(np.int16)
    contrast = np.abs(crop - paper).max(axis=2)
    # A rim or panel rule crosses the hand boundary. Label the entire crop
    # before clipping to a frame or removing registered ink: either cut can
    # turn a continuous rule into an apparently self-contained stroke.
    ink = contrast > np.clip(contrast.max() // 2, 12, 64)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.view(np.uint8))
    left, top, width, height, area = stats.T
    inside = ((left > 0) & (top > 0) & (left + width < r - x) & (top + height < b - y)
              & (area >= 8))
    inside[0] = False
    strokes = inside[labels]
    for j in sorted(neighbours):
        record = run.page[j].erase_mask
        if record:
            _, l, t, w, h, _ = record
            box = [l, t, l + w, t + h]
            if _intersects(bounds, box):
                strokes[_area(bounds, box)] &= unpack_mask(record)[_area(box, bounds)] == 0
    for j in sorted(neighbours):
        if strokes[_area(bounds, run.page[j].xyxy)].any():
            raise ValueError(f'第 {i + 1} 框与第 {j + 1} 框重叠，本次未应用。'
                             '若新框圈住了整个气泡，请先缩到原字周围。'
                             f'若邻框挡字，请把第 {j + 1} 框靠近原字的一边往回拉，或移开第 {j + 1} 框，'
                             f'再选第 {i + 1} 框重试。')


def _partial(run: SelectionRun, i: int, peers: list[int]) -> PartialRepair | None:
    source, candidates, fresh = run.redraw_sources[i]
    rect = run.hand_regions[i]
    if source is None:
        # An unmatched detection inside the drawing could be the target
        # itself. Only separately identified lettering proves a neighbour.
        covered = {id(b) for b in covered_blocks(rect, candidates)}
        candidates = [b for b in candidates if id(b) not in covered]
    neighbours = {j for j in peers if _neighbour(run.page[j], source, candidates)}
    if source is None and neighbours:
        _check_missed_neighbours(run, i, neighbours)
    if len(neighbours) == len(peers):
        return None
    peers = [j for j in peers if j not in neighbours]
    if source is None or fresh is None:
        for j in peers:
            if _has_detail(run, rect, run.page[j]):
                raise _conflict(i, j)
        return None

    # Inspect strokes *before* either of the two rectangular neighbour clips.
    # Neither a page detector nor a local retry supplies a private target mask.
    if source.uses_stroke_mask:
        box, local = stroke_mask_region(fresh, source, [])
    else:
        box = np.clip(source.xyxy, 0, fresh.shape[1::-1] * 2).astype(int).tolist()
        x, y, r, b = box
        local = fresh[y:b, x:r]
    x, y = box[:2]
    local = restrict_mask(local, x, y, source, rect, [])
    if not local.any():
        for j in peers:
            if _has_detail(run, rect, run.page[j]):
                raise _conflict(i, j)
        return None

    active = [j for j in peers if local[_area(box, run.page[j].xyxy)].any()]
    if not active:
        return None

    # The tighter second detection may cut through an already repaired
    # punctuation mark. Allow only recorded, detected ink connected to the
    # original lines. Never expand into blank margins or unowned brush work.
    original = box
    box = _record_bounds(run, original, active, rect, fresh.shape)
    done, recorded = _written(run, box, active)
    if box != original:
        x, y, r, b = box
        extended = np.zeros_like(recorded, np.uint8)
        region = _area(box, rect)
        extended[region] = np.where(recorded[region], fresh[y:b, x:r][region], 0)
        extended[_area(box, original)] = local
        local = extended
    blocked = np.zeros_like(local, bool)
    for j in active:
        blocked[_area(box, run.page[j].xyxy)] = True

    # Explicit neighbouring lettering, including small marks outside its box,
    # wins over even a well matched redraw. Never release the surrounding ROI.
    other_ink = np.zeros_like(blocked)
    for other in candidates:
        if other is not source:
            for region in [other.xyxy, *other.overlay_columns, *other.overlay_marks]:
                other_ink[_area(box, region)] = True
    core, bubble = _line_ink(source, box, local)
    blocked &= local > 0
    # The detector also returns neighbours omitted by manual selection.
    # Conflicting source ink must never be painted because of a clipped box.
    if (blocked & other_ink & core & ~done).any():
        raise _conflict(i, active[0])
    for j, other in enumerate(run.page):
        if j == i:
            continue
        if other.keep_original and other.kept_mask and j not in run.skipped:
            _, x, y, width, height, _ = other.kept_mask
            held = [x, y, x + width, y + height]
            if _intersects(box, held):
                other_ink[_area(box, held)] |= unpack_mask(other.kept_mask)[_area(held, box)] != 0
            continue
        for region in other.overlay_columns + other.overlay_marks:
            area = _area(box, region)
            # A short, coaxial saved column can be the very same text.
            if j in active and region in other.overlay_columns and any(
                    _intersects(region, col) and
                    abs(region[0] + region[2] - col[0] - col[2]) <= (col[2] - col[0]) / 2
                    for col in source.overlay_columns):
                continue
            other_ink[area] = True
        if j in neighbours or other.keep_original or j in run.skipped:
            other_ink[_area(box, other.xyxy)] = True
        if j in run.skipped and other._bounding_rect is not None:
            l, t, w, h = other._bounding_rect
            other_ink[_area(box, (int(l), int(t), int(l + w), int(t + h)))] = True
    if not (blocked & core & ~other_ink).any():
        if not core.any() and (blocked & ~other_ink & ~done).any():
            raise _conflict(i, active[0])
        return None

    # A small self-contained caption within a larger detection can be a
    # separate word missed by the detector. No continuous line ties its
    # detached strokes to this source. Do not silently absorb it.
    for j in active:
        old = run.page[j]
        l, t, r, b = old.xyxy
        if (x < l and y < t and r < box[2] and b < box[3]
                and (r - l) * 2 <= box[2] - x and (b - t) * 2 <= box[3] - y
                and (old.get_text().strip() or str(old.translation or '').strip())):
            region = _area(box, old.xyxy)
            piece = local[region]
            if (not piece[[0, -1], :].any() and not piece[:, [0, -1]].any()
                    and ((piece > 0) & ~done[region] & ~other_ink[region]).any()):
                raise _conflict(i, j)

    # Preserve the ordinary result outside the blocked part (e.g. detached
    # ruby). Only extend connected strokes *inside* this balloon. Never use
    # foreground outside it as a bridge to a second speech balloon.
    # Exclude manual repairs *before* labelling, so they cannot bridge two
    # strokes and trigger a repaint of an otherwise intact component.
    allowed = (local > 0) & bubble & ~other_ink & (~done | recorded)
    count, labels = cv2.connectedComponents(allowed.view(np.uint8))
    seeded = np.zeros(count, bool)
    inside = _area(box, original)
    seeded[labels[inside][core[inside]]] = True
    seeded[0] = False
    own = seeded[labels]
    shared = own & recorded
    # The first repair can continue a partial letter into the erased area.
    # Paint the entire connected piece if any of it is unfinished.
    cut = np.zeros(count, bool)
    cut[labels[allowed & ~done]] = True
    cut[0] = False
    repaint = shared & cut[labels]
    local[(blocked & ~own) | other_ink | (done & ~repaint)] = 0
    run.redraw_peers.setdefault(i, []).extend(active)
    return PartialRepair(box, local, shared)


def partial_repairs(run: SelectionRun) -> dict[int, PartialRepair]:
    """Decide against the same pre-edit page for all successful hand selections.

    >>> callable(partial_repairs)
    True
    """
    repairs = {}
    selected = {}
    for i in run.indices:
        if i not in run.redraw_sources:
            continue
        source = run.redraw_sources[i][0]
        if source is not None:
            if id(source) in selected:
                raise _conflict(i, selected[id(source)])
            selected[id(source)] = i
        else:
            source = run.page[i]
        translated = []
        peers = blockers(run, i, run.hand_regions[i], source, translated=translated)
        if translated:
            run.redraw_peers[i] = translated
        if not peers:
            continue
        repair = _partial(run, i, peers)
        if repair is not None:
            box, mask, shared = repair
            for j in run.indices:
                if j == i or j not in run.redraw_sources:
                    continue
                other, _, fresh = run.redraw_sources[j]
                if other is None or fresh is None or not _intersects(box, other.xyxy):
                    continue
                x, y, r, b = box
                common = ((mask > 0) | shared) & (fresh[y:b, x:r] > 0)
                if (common[_area(box, other.xyxy)] > 0).any():
                    raise _conflict(i, j)
            repairs[id(run.page[i])] = repair
    return repairs


def _touches(first: TextBlkItem, second: TextBlkItem) -> bool:
    """Render only the common area without handles. Layout overflow can be empty
    even on a full balloon, and the two editable rectangles often overlap.
    """
    from qtpy.QtGui import QImage, QPainter
    from qtpy.QtWidgets import QGraphicsTextItem, QStyleOptionGraphicsItem

    from .misc import pixmap2ndarray

    area = first.sceneBoundingRect().intersected(second.sceneBoundingRect()).toAlignedRect()
    if area.isEmpty() or not first.isVisible() or not second.isVisible():
        return False
    scale = min(1., 1024. / max(area.width(), area.height()))
    image = QImage(max(1, round(area.width() * scale)), max(1, round(area.height() * scale)),
                   QImage.Format.Format_ARGB32_Premultiplied)

    if image.isNull():
        return True

    def lettering(item: TextBlkItem) -> np.ndarray:
        image.fill(0)
        painter = QPainter(image)
        try:
            painter.scale(scale, scale)
            painter.translate(-area.x(), -area.y())
            painter.setWorldTransform(item.sceneTransform(), True)
            option = QStyleOptionGraphicsItem()
            option.exposedRect = item.boundingRect()

            def paint(p, opt, widget) -> None:
                QGraphicsTextItem.paint(item, p, opt, widget)

            item.geometry_controller.paint_item(painter, option, None, paint)
        finally:
            painter.end()
        return pixmap2ndarray(image)[:, :, 3] > 0

    return bool((lettering(first) & lettering(second)).any())


def overlapping_translations(pairs: Sequence[tuple[TextBlkItem, TextBlkItem]]) -> str:
    """Check after fitting and report frame numbers in the current page order."""
    numbers = {old.idx + 1 for new, old in pairs if old.toPlainText().strip() and _touches(new, old)}
    return '、'.join(map(str, sorted(numbers)))
