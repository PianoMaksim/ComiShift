"""Raster profiles and measured fitting for the existing Qt text layouts."""

from copy import deepcopy
from dataclasses import dataclass
import math
import re
from typing import Callable, Iterator, Optional, Sequence, TYPE_CHECKING
import unicodedata

import cv2
import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, QTextBoundaryFinder
from qtpy.QtGui import QImage, QPainter, QTextBlock, QTextLine, QTransform

from ballontranslator.utils.bubble_shape import BubbleShape, bubble_path
from ballontranslator.utils.fontformat import FontFormat, LineSpacingType, pt2px, px2pt
from ballontranslator.utils.logger import logger as LOGGER
from ballontranslator.utils.textblock import TextBlock, dialogue_groups
from .annotations import MAX_LINE_SPACING
from .rendering.glyph import glyph_geometry
from .rendering.indexing import _grapheme_ranges, _utf16_slice

if TYPE_CHECKING:
    from .item import TextBlkItem
    from .layout import SceneTextLayout


class BubbleProfile:
    """One bounded raster per path, retained only by the live document layout.

    Resizes and font searches reuse normalized scanline intervals. Taking the
    intersection across an ink band excludes tails, holes and narrow necks.

    >>> callable(BubbleProfile.band)
    True
    """

    def __init__(self, shape: BubbleShape) -> None:
        self.shape = shape
        path = bubble_path(shape.nodes)
        # The raster is normalized and never exceeds 512 squared pixels,
        # independent of page resolution. Leave one sample of safety at edges.
        side = 512
        image = QImage(side, side, QImage.Format.Format_Grayscale8)
        image.fill(0)
        painter = QPainter(image)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(Qt.GlobalColor.white)
        painter.scale(side, side)
        painter.drawPath(path)
        painter.end()
        bits = image.constBits()
        if hasattr(bits, 'setsize'):
            bits.setsize(image.sizeInBytes())
        mask = np.frombuffer(bits, np.uint8).reshape(side, image.bytesPerLine())[:, :side] != 0
        self.intervals = []
        for raster in (mask, mask.T):
            # Use the widest continuous span, even when a tail or partition
            # puts the frame center outside the usable part of the bubble.
            counts = np.count_nonzero(raster, axis=1)
            left = raster.argmax(axis=1)
            right = side - raster[:, ::-1].argmax(axis=1)
            split = np.flatnonzero((counts > 0) & (right - left > counts))
            left += 1
            right -= 1
            left[counts == 0], right[counts == 0] = side, 0
            if len(split):
                # Rectangles/ellipses need no run extraction. Only concave
                # scanlines can contain multiple candidate spans.
                rows, edges = np.nonzero(np.diff(raster[split], axis=1, prepend=False, append=False))
                rows, starts, ends = rows[::2], edges[::2], edges[1::2]
                widths = ends - starts
                widest = np.zeros(len(split), np.intp)
                np.maximum.at(widest, rows, widths)
                selected = widths == widest[rows]
                left[split[rows[selected]]] = starts[selected] + 1
                right[split[rows[selected]]] = ends[selected] - 1
            self.intervals.append((left / side, right / side))

    def band(self, start: float, end: float, vertical: bool = False) -> tuple[float, float]:
        if start < 0 or end > 1 or start >= end:
            return .5, .5
        left, right = self.intervals[int(vertical)]
        first = max(0, math.floor(start * len(left)))
        last = min(len(left), max(first + 1, math.ceil(end * len(left))))
        return float(left[first:last].max()), float(right[first:last].min())


@dataclass(frozen=True)
class FitResult:
    font_size: float
    overflow: bool
    below_readability_floor: bool


@dataclass(frozen=True)
class FlowUnit:
    end: int
    advance: float
    trailing: float
    breakable: bool
    mandatory: bool
    penalty: float


def _flow_break_penalty(before: str, after: str) -> float:
    """Prefer sentence pauses and keep short English function words attached.

    >>> _flow_break_penalty('Stop! ', 'Now') < _flow_break_penalty('the ', 'book')
    True
    """
    before, after = before.rstrip(), after.lstrip()
    if before.endswith(('.', '!', '?', '…', '‼', '⁇', '⁈', '⁉', '。', '！', '？')):
        return 0.
    if before.endswith((',', ';', ':', '—', '–', '，', '、')):
        return 20.
    if re.match(r'[A-Za-z]*', after)[0].lower() in {
        'and', 'but', 'or', 'so', 'because', 'although', 'while', 'then',
    }:
        return 40.
    # These words have at most four letters; one extra rejects longer tokens
    # without backtracking through a long mixed-script prefix.
    if re.search(r'[A-Za-z]*$', before[-5:])[0].lower() in {
        'a', 'an', 'the', 'to', 'of', 'for', 'in', 'on', 'at', 'with', 'from',
    }:
        return 300.
    return 100.


def measure_flow_units(layout: 'SceneTextLayout', vertical: bool) -> list[FlowUnit]:
    """Reuse Qt's first layout pass; never reshape text in a second model."""
    # shortcut: Ruby and bidi keep Qt wrapping; balance them when their shaped
    # base/reading units and visual-order spans can be measured without loss.
    if any(layout._ruby_metrics):
        return []
    units = []
    block = layout.document().firstBlock()
    while block.isValid():
        text = block.text()
        if any(unicodedata.bidirectional(char) in ('R', 'AL', 'AN') for char in text):
            return []
        finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Line, text)
        legal = set()
        while (end := finder.toNextBoundary()) >= 0:
            legal.add(end)
        ranges = _grapheme_ranges(text)
        range_index = 0
        text_layout = block.layout()
        first_unit = len(units)
        for number in range(text_layout.lineCount()):
            line = text_layout.lineAt(number)
            end = line.textStart() + line.textLength()
            if line.textLength() == 0:
                units.append(FlowUnit(block.position() + end, 0., 0., True, True, 0.))
                continue
            if vertical:
                offsets = layout.line_spaces_lst[block.blockNumber()][number][2]
                cfmt = layout.get_char_fontfmt(block.blockNumber(), line.textStart())
                record = layout._line_record(block, number)
                trailing = (max(0., cfmt.tbr.height() * (cfmt.letter_spacing - 1.))
                            if cfmt is not None and 'text_combine_height' not in record else 0.)
                pieces = [(line.textStart(), end, max(0., offsets[-1] - offsets[0]), trailing)]
            else:
                pieces = []
                while range_index < len(ranges) and ranges[range_index][0] < end:
                    start, stop = ranges[range_index]
                    range_index += 1
                    advance = abs(layout._cursor_x(line, stop) - layout._cursor_x(line, start))
                    pieces.append((start, stop, advance, 0.))
            for start, stop, advance, trailing in pieces:
                content = _utf16_slice(text, start, stop - start)
                if not vertical and content.isspace():
                    if content == ' ':
                        cfmt = layout.get_char_fontfmt(block.blockNumber(), start)
                        if cfmt is not None:
                            # Qt clips hanging word separators at soft wraps;
                            # balancing may put that separator inside another line.
                            advance = max(0., float(cfmt.font_metrics.horizontalAdvance(' ')))
                    trailing = advance
                final = stop >= block.length() - 1 or '\u2028' in content
                breakable = stop in legal or final
                # English opportunities follow spaces; score the surrounding phrase,
                # not the final whitespace grapheme of the measured unit.
                penalty = (_flow_break_penalty(_utf16_slice(text, 0, stop),
                                               _utf16_slice(text, stop, block.length() - 1 - stop))
                           if breakable else 0.)
                unit = FlowUnit(block.position() + stop, advance, trailing,
                                breakable, final, penalty)
                if units and not units[-1].breakable and not units[-1].mandatory:
                    previous = units.pop()
                    unit = FlowUnit(unit.end, previous.advance + unit.advance, unit.trailing,
                                    unit.breakable, unit.mandatory, unit.penalty)
                units.append(unit)
                if len(units) > 1024:
                    return []
        if len(units) == first_unit:
            units.append(FlowUnit(block.position(), 0., 0., True, True, 0.))
        block = block.next()
    return units


def balanced_flow_breaks(units: list[FlowUnit], widths: list[float]) -> Optional[list[int]]:
    """Choose legal breaks that fill every planned line, preserving paragraphs.

    >>> units = [FlowUnit(i + 1, 10., 0., True, i == 5, 0.) for i in range(6)]
    >>> balanced_flow_breaks(units, [40., 40.])
    [3, 6]
    """
    size, count = len(units), len(widths)
    # Bound work for unusually long editing documents; Qt remains the fallback.
    if not count <= size <= 1024 or min(widths) < 1.:
        return None
    # Even removing every trailing gap cannot make this plan large enough.
    if sum(unit.advance - unit.trailing for unit in units) > sum(widths) + .1 * count:
        return None
    costs = np.full(size + 1, np.inf)
    costs[0] = 0.
    previous = np.full((count, size + 1), -1, np.int32)
    for row, width in enumerate(widths):
        following = np.full(size + 1, np.inf)
        last = size - (count - row - 1)
        for start in np.flatnonzero(np.isfinite(costs)):
            advance = 0.
            for end in range(start + 1, last + 1):
                unit = units[end - 1]
                advance += unit.advance
                visible = advance - unit.trailing
                if visible > width + .1:
                    break
                if unit.breakable:
                    cost = costs[start] + ((width - visible) / width) ** 2 * 1000. + unit.penalty
                    if cost < following[end]:
                        following[end] = cost
                        previous[row, end] = start
                if unit.mandatory:
                    break
        costs = following
    if not np.isfinite(costs[size]):
        return None
    ends = []
    end = size
    for row in range(count - 1, -1, -1):
        ends.append(units[end - 1].end)
        end = int(previous[row, end])
    return ends[::-1]


def overlay_flow_passes(layout: 'SceneTextLayout') -> Iterator[None]:
    """Wrap within each original column independently, keeping paragraph breaks editable.

    >>> callable(overlay_flow_passes)
    True
    """
    frame = QRectF(0, 0, layout.available_width, layout.available_height)
    inset = math.ceil(layout.max_font_size(to_px=True) * layout.fontformat.stroke_width / 2)
    layout.flow_slots = []
    for column in layout.overlay_columns:
        inner = column.intersected(frame).adjusted(inset, inset, -inset, -inset)
        layout.flow_slots.append(QRectF(inner.left(), inner.top(), max(0., inner.width()), max(0., inner.height())))
    layout.flow_line = 0
    layout.flow_actual_ends = []
    yield
    if layout.flow_overflow or layout.flow_line < 2:
        return
    # Use Qt's measured cell advances, including punctuation and combined
    # digits. A shorter translation need not fill every source column.
    units = measure_flow_units(layout, vertical=True)
    widths = [slot.height() for slot in layout.flow_slots[:layout.flow_line]]
    breaks = balanced_flow_breaks(units, widths)
    if breaks and breaks != layout.flow_actual_ends:
        layout.flow_line = 0
        layout.flow_actual_ends = []
        layout.flow_breaks = breaks
        yield


def _placed_lines(item: 'TextBlkItem') -> Iterator[tuple[QTextBlock, QTextLine, QPointF, QTransform]]:
    """Each laid-out line of an item, with its offset and orientation for glyph geometry."""
    layout = item.layout
    block = item.document().firstBlock()
    while block.isValid():
        text_layout = block.layout()
        for index in range(text_layout.lineCount()):
            if item.fontformat.vertical:
                placement = layout.vertical_line_placement(block, index)
                if placement is not None:
                    yield (block, *placement)
            else:
                yield block, text_layout.lineAt(index), QPointF(), QTransform()
        block = block.next()


def _line_ink(line: QTextLine, offset: QPointF, orientation: QTransform) -> QRectF:
    return glyph_geometry(line, line.textStart(), line.textLength(), offset, orientation, 0.).bounds


def _ink_area(item: 'TextBlkItem') -> float:
    """Area of the rectangle around all of an item's glyphs."""
    bounds = QRectF()
    for _, line, offset, orientation in _placed_lines(item):
        bounds = bounds.united(_line_ink(line, offset, orientation))
    return bounds.width() * bounds.height()


def _ink_fits(item: 'TextBlkItem', rect: QRectF) -> bool:
    layout = item.layout
    if layout.flow_overflow or layout.shrink_width > rect.width() + .1:
        return False
    if not item.fontformat.vertical and layout.shrink_height > rect.height():
        return False
    padding = layout.effectPadding()
    # Font metrics and raw glyph paths can disagree by a fractional pixel at
    # the baseline; this must not reject every size in an otherwise roomy box.
    frame = QRectF(padding, padding, rect.width(), rect.height()).adjusted(-.5, -.5, .5, .5)
    finders: dict[int, QTextBoundaryFinder] = {}
    for block, line, offset, orientation in _placed_lines(item):
        if not item.fontformat.vertical and layout.flow_profile is None and block.layout().lineCount() > 1:
            # Qt's editable fallback can split a long word anywhere. That
            # must not let automatic sizing claim a larger font fits.
            finder = finders.setdefault(block.blockNumber(), QTextBoundaryFinder(
                QTextBoundaryFinder.BoundaryType.Line, block.text()))
            finder.setPosition(line.textStart() + line.textLength())
            if not finder.isAtBoundary():
                return False
        ink = _line_ink(line, offset, orientation)
        if ink.isEmpty():
            continue
        if not frame.contains(ink):
            return False
        if layout.flow_profile is not None:
            local = ink.translated(-padding, -padding)
            if item.fontformat.vertical:
                low, high = layout.flow_profile.band(local.left() / rect.width(), local.right() / rect.width(), vertical=True)
                first, last, extent = local.top(), local.bottom(), rect.height()
            else:
                low, high = layout.flow_profile.band(local.top() / rect.height(), local.bottom() / rect.height())
                first, last, extent = local.left(), local.right(), rect.width()
            if first < low * extent - .1 or last > high * extent + .1:
                return False
    annotations = layout.annotation_ink_bounds()
    return annotations.isEmpty() or frame.contains(annotations)


def _panel_break_cost(item: 'TextBlkItem') -> int:
    """Penalize soft wraps before punctuation, especially a column of its own."""
    block = item.document().firstBlock()
    cost = 0
    while block.isValid():
        layout = block.layout()
        text = block.text()
        previous = None
        for index in range(layout.lineCount()):
            line = layout.lineAt(index)
            if index and line.x() != previous:
                char = _utf16_slice(text, line.textStart(), 1)
                if char and char in '，、。！？：；”’）》】」』〉〕…':
                    cost += 1
                    if index == layout.lineCount() - 1:
                        cost += 2
            previous = line.x()
        block = block.next()
    return cost


def _panel_spacing_base(item: 'TextBlkItem') -> Optional[float]:
    """Start a fresh automatic fit without carrying a previous expansion into sizing."""
    block = item.blk
    if not (block.uses_panel_layout and block.vertical and block.panel_column_pitch > 0
            and not item.isEditing()):
        return None
    spacing, mode = item.line_spacing_values()
    paragraph = item.document().firstBlock()
    while paragraph.isValid():
        value, kind = item.layout.block_line_spacing(paragraph)
        if kind != mode or not math.isclose(value, spacing):
            return None  # Preserve individually formatted paragraphs.
        paragraph = paragraph.next()
    return min(spacing, FontFormat.line_spacing)


def _panel_spacing(trial: 'TextBlkItem', rect: QRectF) -> float:
    """Try the source column pitch in the spare width after size and punctuation settle.

    Qt advances by the actual column width, which differs from the nominal em.
    The first column stays put. Only the remaining advances can grow.
    """
    spacing, mode = trial.line_spacing_values()
    columns = set()
    block = trial.document().firstBlock()
    while block.isValid():
        layout = block.layout()
        columns.update(layout.lineAt(i).x() for i in range(layout.lineCount()))
        block = block.next()
    if len(columns) < 2:
        return spacing
    advances = len(columns) - 1
    pitch = (max(columns) - min(columns)) / advances
    extra = min(trial.blk.panel_column_pitch - pitch,
                (rect.width() - trial.layout.shrink_width) / advances)
    if extra <= .05:
        return spacing
    increment = spacing * extra / pitch if mode == LineSpacingType.Proportional else extra / 10.
    candidate = min(MAX_LINE_SPACING, spacing + increment)
    # Annotation margins and Qt rounding can leave less room than estimated.
    for _ in range(4):
        trial.setLineSpacing(candidate)
        if trial.absBoundingRect(qrect=True) != rect:
            trial.setRect(rect, repaint=False)
        if _ink_fits(trial, rect):
            return candidate
        candidate = (spacing + candidate) / 2
    return spacing


def _source_area(block: TextBlock) -> float:
    """Area of the smallest rectangle, at any angle, around the detected source lines.

    The lines keep the detection while the editable box moves and resizes.

    >>> _source_area(TextBlock(lines=[[[0, 0], [10, 0], [10, 4], [0, 4]], [[0, 6], [10, 6], [10, 10], [0, 10]]]))
    100.0
    >>> _source_area(TextBlock())
    0.0
    """
    if not block.lines:
        return 0.
    points = np.concatenate([np.asarray(line, np.float32).reshape(-1, 2) for line in block.lines])
    if len(points) < 3:
        return 0.
    _, (width, height), _ = cv2.minAreaRect(points)
    return float(width * height)


# Under automatic sizing a translation keeps the measured source size; one
# that covers clearly less than the source lettering grows towards its area,
# by at most half again, while it still fits.
SPARSE_AREA, GROWTH_LIMIT = .75, 1.5


def _largest_fit(measure: Callable[[float], bool], maximum: float, minimum: float) -> Optional[float]:
    """Try the requested size first, then refine the first usable interval.

    A tapered shape can change line breaks discontinuously, so sample several
    sizes before refining. Return None when even the smallest probe fails.

    >>> 19.9 <= _largest_fit(lambda size: size <= 20, 40, 10) <= 20
    True
    >>> _largest_fit(lambda size: False, 10, 10) is None
    True
    """
    high = maximum
    for size in np.geomspace(maximum, minimum, 1 if maximum == minimum else 9):
        low = float(size)
        if measure(low):
            for _ in range(10):
                if high - low < .1:
                    break
                mid = (low + high) / 2
                if measure(mid):
                    low = mid
                else:
                    high = mid
            return low
        high = low
    return None


def fit_text_in_shape(item: 'TextBlkItem', *, auto_size: bool, use_bubble_frame: bool = False,
                      bounding_rect: Optional[QRectF] = None, ceiling: Optional[float] = None) -> FitResult:
    """Fit or lay out text in its flow area without rewriting text.

    Automatic sizing probes detached Qt layouts. Coarse descending probes avoid
    assuming monotonic fits in tapered bubbles, then refine the final interval.
    Sizing starts from the measured source size; a short translation that fits
    there grows until it covers about the source text's box (see SPARSE_AREA).

    >>> FitResult(8, False, True).below_readability_floor
    True
    """
    from .item import TextBlkItem

    block = item.blk
    rect = QRectF(*block.bubble_shape.frame) if use_bubble_frame and block.bubble_layout else (
        QRectF(bounding_rect) if bounding_rect is not None else item.absBoundingRect(qrect=True)
    )
    original_size = item.layout.max_font_size(to_px=True)
    panel_spacing = None
    if auto_size:
        block = deepcopy(block)
        block.rich_text = item.toHtml()
        block.translation = item.toPlainText()
        block._bounding_rect = list(rect.getRect())
        scratch = TextBlkItem(block, item.idx)
        scratch.repainting = True
        scratch.repaint_on_changed = False
        current_size = max(scratch.layout.max_font_size(to_px=True), .5)

        def measure(size: float) -> bool:
            nonlocal current_size
            if abs(size - current_size) > .001:
                scratch.setRelFontSize(size / current_size)
                current_size = max(scratch.layout.max_font_size(to_px=True), .5)
            if scratch.absBoundingRect(qrect=True) != rect:
                scratch.setRect(rect, repaint=False)
            return _ink_fits(scratch, rect)

        try:
            panel_spacing = _panel_spacing_base(item)
            if panel_spacing is not None and panel_spacing != scratch.fontformat.line_spacing:
                scratch.setLineSpacing(panel_spacing)
            limit = max(.5, rect.height() if block.vertical else rect.width())
            if ceiling is not None:
                limit = min(limit, max(.5, ceiling))
            source = block._detected_font_size
            scene_text = block.vertical and (block.uses_overlay_layout or block.has_light_scene_text)
            if (block.uses_panel_layout or scene_text) and source > 0:
                # setRelFontSize rounds to hundredths of a point. Round the cap
                # down so a short translation cannot outgrow the source.
                limit = min(limit, max(.5, pt2px(math.floor(px2pt(source) * 100) / 100)))
            # Translated lettering starts from the measured source size and
            # shrinks when the text needs more room.
            maximum = min(limit, source) if source > 0 else limit
            minimum = min(9., maximum)
            chosen = _largest_fit(measure, maximum, minimum) or minimum
            area = _source_area(block)
            # Only a translation that fits at the source size itself may grow.
            if source > 0 and maximum == source and chosen >= source and area and limit > source:
                measure(chosen)
                if _ink_area(scratch) < SPARSE_AREA * area:

                    def covers(size: float) -> bool:
                        return measure(size) and _ink_area(scratch) <= area

                    low, high = chosen, min(limit, source * GROWTH_LIMIT)
                    if covers(high):
                        low = high
                    for _ in range(10):
                        if high - low < .1:
                            break
                        mid = (low + high) / 2
                        if covers(mid):
                            low = mid
                        else:
                            high = mid
                    chosen = low
            measure(chosen)
            if block.uses_panel_layout and block.vertical:
                # Try nearby sizes on Qt's actual columns. Do not insert hard
                # breaks into the translation or change paragraph identities.
                best = _panel_break_cost(scratch)
                initial = chosen
                for step in range(1, 7):
                    trial = initial * (1 - .015 * step)
                    if not best or trial < minimum:
                        break
                    if measure(trial) and (cost := _panel_break_cost(scratch)) < best:
                        chosen, best = trial, cost
                measure(chosen)
                if panel_spacing is not None:
                    panel_spacing = _panel_spacing(scratch, rect)
            chosen = current_size
        finally:
            scratch.geometry_controller.release_render_resources()
            scratch.deleteLater()

    item.layout.set_flow_shape(block.bubble_shape if block.bubble_layout else None, block)
    was_repainting = item.repaint_on_changed
    item.repaint_on_changed = False
    try:
        if auto_size and original_size > 0:
            item.setRelFontSize(chosen / original_size)
        if panel_spacing is not None and panel_spacing != item.fontformat.line_spacing:
            item.setLineSpacing(panel_spacing)
        item.setRect(rect, repaint=False)
    finally:
        item.repaint_on_changed = was_repainting
    item.repaint_background()
    actual = item.layout.max_font_size(to_px=True)
    item.fontformat.font_size = item.minFontSize()
    # Qt rounds rich-text sizes independently; diagnose the applied layout.
    result = FitResult(actual, not _ink_fits(item, rect), actual < 9 - .1)
    if result.overflow:
        LOGGER.warning('Text block %s does not fit its flow area at %.1f px.', item.idx, actual)
    elif result.below_readability_floor:
        LOGGER.warning('Koharu text block %s fitted below 9 px (%.1f px).', item.idx, actual)
    return result


def copy_as_saved(item: 'TextBlkItem') -> 'TextBlkItem':
    """A detached item built the same way as reopening the saved page."""
    from .item import TextBlkItem

    block = deepcopy(item.blk)
    block.rich_text = item.toHtml()
    block.translation = item.toPlainText()
    block._bounding_rect = item.absBoundingRect()
    block.angle = item.rotation()
    block.fontformat.merge(item.get_fontformat())
    return TextBlkItem(block, item.idx)


def apply_text_size(item: 'TextBlkItem', size: float) -> None:
    """Scale rich text proportionally without moving its frame or OCR region."""
    frame = item.absBoundingRect(qrect=True)
    item.setRelFontSize(size / item.layout.max_font_size(to_px=True))
    item.setRect(frame, repaint=False, update_blk_rect=False)
    item.fontformat.font_size = item.minFontSize()
    item.repaint_background()


def fitting_text_size(item: 'TextBlkItem', target: float, *, exact: bool) -> Optional[float]:
    """Verify a size in the existing frame, both live and after rich-text reload.

    Probe fresh copies so Qt's per-span rounding matches one real resize and a
    rejected request never alters document history. A common-size request may
    settle for a smaller size.

    >>> callable(fitting_text_size)
    True
    """
    frame = item.absBoundingRect(qrect=True)
    if target <= 0 or not math.isfinite(target) or frame.isEmpty():
        return None

    def fits(size: float) -> bool:
        trial = copy_as_saved(item)
        try:
            trial.repainting = True
            trial.repaint_on_changed = False
            trial.setRect(frame, repaint=False, update_blk_rect=False)
            apply_text_size(trial, size)
            if not _ink_fits(trial, frame):
                return False
            reopened = copy_as_saved(trial)
            try:
                bounds = reopened.absBoundingRect(qrect=True)
                # Opening rounds both frame edges to page pixels, as in reframe trials.
                return (bounds.width() <= frame.width() + 2 and bounds.height() <= frame.height() + 2
                        and _ink_fits(reopened, bounds))
            finally:
                reopened.geometry_controller.release_render_resources()
                reopened.deleteLater()
        finally:
            trial.geometry_controller.release_render_resources()
            trial.deleteLater()

    if fits(target):
        return target
    if exact:
        return None
    minimum = min(target, 9.)
    current = item.layout.max_font_size(to_px=True)
    if current < target and _ink_fits(item, frame):
        minimum = current

    # Keep one detached layout for intermediate measurements on a tight frame.
    # Re-check the result in one resize from the original, as repeated resizing
    # can round mixed rich-text spans differently.
    trial = copy_as_saved(item)
    try:
        trial.repainting = True
        trial.repaint_on_changed = False
        trial.setRect(frame, repaint=False, update_blk_rect=False)

        def probe(size: float) -> bool:
            if size == target:
                return False
            trial.setRelFontSize(size / trial.layout.max_font_size(to_px=True))
            trial.setRect(frame, repaint=False, update_blk_rect=False)
            return _ink_fits(trial, frame)

        candidate = _largest_fit(probe, target, minimum)
    finally:
        trial.geometry_controller.release_render_resources()
        trial.deleteLater()
    if candidate is not None and minimum == current and candidate <= current + .01:
        return current
    return _largest_fit(fits, candidate or target, minimum)


def even_bubble_sizes(items: Sequence['TextBlkItem'], *, include_measured_rectangles: bool = False) -> None:
    """Share growth across the page and match the size within joined dialogue.

    A long translation can shrink its own joined group below the source size.
    Separate bubbles and rectangles only give up their extra growth.

    >>> even_bubble_sizes([])
    """
    groups: dict[tuple[bool, float], list[tuple['TextBlkItem', float]]] = {}
    for item in items:
        block = item.blk
        source = block._detected_font_size
        # Only the selection pipeline can vouch for a newly measured
        # rectangle with no detector provenance. Page behaviour is unchanged.
        measured = include_measured_rectangles and block.det_model is None and block.label == 'text'
        if (not (block.det_model == 'koharu' or block.bubble_layout or measured) or source <= 0
                or block.uses_panel_layout or (block.vertical and (block.uses_overlay_layout or block.has_light_scene_text))
                or block.label == 'onomatopoeia' or not item.toPlainText().strip()):
            continue
        key = item.fontformat.vertical, round(source, 1)
        groups.setdefault(key, []).append((item, item.layout.max_font_size(to_px=True)))
    for group in groups.values():
        if len(group) < 2:
            continue
        smallest = min(size for _, size in group)
        # Group *after* separating sizes and directions. An emphatic bubble
        # between two ordinary ones must not join them through its outline.
        labels = dialogue_groups([item.blk for item, _ in group])
        joined: dict[int, list[tuple['TextBlkItem', float]]] = {}
        for label, member in zip(labels, group):
            joined.setdefault(label, []).append(member)
        for members in joined.values():
            target = min(min(size, max(smallest, item.blk._detected_font_size)) for item, size in members)
            shrink = [item for item, size in members if size > target + .05]
            # Reflow can add a column even when shrinking. Check the whole
            # joined group before committing any of its changes.
            if all(fitting_text_size(item, target, exact=True) is not None for item in shrink):
                for item in shrink:
                    apply_text_size(item, target)
