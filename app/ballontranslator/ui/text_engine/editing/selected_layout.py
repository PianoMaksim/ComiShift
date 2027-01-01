"""Fit newly translated manual boxes using the page pipeline's detected lettering."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING, Sequence

from qtpy.QtCore import QRectF
from qtpy.QtGui import QColor, QFont, QTextCursor, QTextDocumentFragment

from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import FontFormat
from ballontranslator.utils.logger import logger
from ballontranslator.utils.textblock import TextBlock

from ...drawing_commands import CommandSequence, QUndoCommand, RunBlkTransCommand
from ..bubble_layout import copy_as_saved, even_bubble_sizes, fit_text_in_shape
from ..item import TextBlkItem
from ..pipeline_formatting import apply_auto_tate_chu_yoko, apply_pipeline_format, light_ink_effects

if TYPE_CHECKING:
    from ...mainwindow import MainWindow
    from ...selected_run import SelectionRun


# Keep the live block and its FontFormat: the panel and the page both hold
# references. Text, history, pixels and recovered marks belong to the enclosing
# RunBlkTransCommand. Never keep a page image or the detector cache in undo.
_MEASUREMENTS = (
    'xyxy', 'lines', 'angle', 'src_is_vertical', '_detected_font_size',
    'det_model', 'label', 'bubble_shape', 'bubble_layout', 'plain_text_panel',
    'panel_column_pitch', 'overlay_columns', 'overlay_marks', 'overlay_layout_scale', 'text_layout_version',
)


@dataclass
class _Layout:
    """The part of a selection layout that Qt's document history cannot replay."""

    frame: QRectF
    font: QFont
    style: FontFormat
    measurements: dict

    @classmethod
    def capture(cls, item: TextBlkItem, frame: QRectF) -> _Layout:
        return cls(frame, item.document().defaultFont(), item.fontformat.deepcopy(),
                   {name: deepcopy(getattr(item.blk, name)) for name in _MEASUREMENTS})

    def apply(self, item: TextBlkItem) -> None:
        """Replay without creating an edit that would truncate later document redo."""
        fmt = self.style
        was_repainting = item.repainting
        item.repainting = True
        try:
            for name, value in self.measurements.items():
                setattr(item.blk, name, deepcopy(value))
            item.setVertical(fmt.vertical, sync_document_formats=False)
            item.setAlignment(fmt.alignment, repaint_background=False)
            item.setVerticalAlignment(fmt.vertical_alignment, repaint_background=False)
            item.set_text_effects(fmt.text_effects)
            item.set_text_transform(fmt.text_transform)
            item.stroke_qcolor = QColor(*fmt.stroke_color())
            item.fontformat.merge(fmt)
            item.document().setDefaultFont(self.font)
            item.layout.line_spacing = fmt.line_spacing
            item.layout.linespacing_type = fmt.line_spacing_type
            item.layout.set_flow_shape(item.blk.bubble_shape if item.blk.bubble_layout else None, item.blk)
            item.setRotation(item.blk.angle)
            item.setRect(self.frame, repaint=False, update_blk_rect=False)
            item.blk._bounding_rect = item.absBoundingRect()
        finally:
            item.repainting = was_repainting
        item.repaint_background()


class _MatchedLayout(QUndoCommand):
    """Transfer the measured document as one native edit per selected item.

    Replacing HTML or plain text would clear the document history, including
    the preceding text insertion. A fragment retains automatic upright digits,
    paragraph spacing and the exact sizes from the page fitter.

    >>> callable(_MatchedLayout.undo)
    True
    """

    def __init__(self, item: TextBlkItem, frame: QRectF, fitted: TextBlkItem) -> None:
        super().__init__()
        self.item = item
        self.before = _Layout.capture(item, frame)
        self.after = _Layout.capture(fitted, fitted.absBoundingRect(qrect=True))
        self.first = True
        cursor = QTextCursor(item.document())
        source = fitted.document()
        replaying = item.in_redo_undo
        item.in_redo_undo = True
        cursor.beginEditBlock()
        try:
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertFragment(QTextDocumentFragment(source))
            cursor.movePosition(QTextCursor.MoveOperation.Start)
            cursor.setBlockFormat(source.firstBlock().blockFormat())
            cursor.setBlockCharFormat(source.firstBlock().charFormat())
        finally:
            cursor.endEditBlock()
            item.in_redo_undo = replaying
            item.updateUndoSteps()
        self.after.apply(item)

    def redo(self) -> None:
        if self.first:
            self.first = False
            return
        self.item.redo()
        self.after.apply(self.item)
        # The preceding text command has just published the unformatted text.
        self.item.blk.rich_text = self.item.toHtml()

    def undo(self) -> None:
        self.item.undo()
        self.before.apply(self.item)


def _keep(stack: ExitStack, item: TextBlkItem) -> TextBlkItem:
    stack.callback(item.deleteLater)
    stack.callback(item.geometry_controller.release_render_resources)
    return item


def _clip(rects: list[list[int]], frame: QRectF) -> list[list[int]]:
    """Clip absolute column and mark coordinates without moving them.

    >>> _clip([[15, 4, 24, 27], [4, 2, 8, 8]], QRectF(10, 5, 20, 20))
    [[15, 5, 24, 25]]
    """
    result = []
    for x, y, u, v in rects:
        x, y = max(x, round(frame.left())), max(y, round(frame.top()))
        u, v = min(u, round(frame.right())), min(v, round(frame.bottom()))
        if x < u and y < v:
            result.append([x, y, u, v])
    return result


def _fit(window: MainWindow, stack: ExitStack, item: TextBlkItem, frame: QRectF,
         source: TextBlock) -> TextBlkItem:
    """Measure on a detached item, never on the detector's cached block."""
    block = deepcopy(source)
    block.translation = item.toPlainText()
    block.rich_text = ''
    window.postprocess_translations([block])
    apply_pipeline_format(block, window.textPanel.formatpanel.global_format,
                          enable_detect=True, enable_ocr=True)
    effects = light_ink_effects(block, window.canvas.imgtrans_proj.img_array, source.xyxy, source.bg_colors)
    if effects is not None:
        block.fontformat.text_effects = effects
    if pcfg.auto_tate_chu_yoko.enabled:
        apply_auto_tate_chu_yoko([block], pcfg.auto_tate_chu_yoko)
    if not block.font_family or not block.font_family.strip():
        block.font_family = window.textPanel.formatpanel.familybox.currentText()

    if block.bubble_layout:
        # Match the logical rectangle saved after the page's detection stage.
        x, y, w, h = block._bounding_rect or block.bubble_shape.frame
        area = QRectF(round(x), round(y), ceil(w), ceil(h))
    else:
        x1, y1, x2, y2 = block.xyxy
        region = block._bounding_rect or (block.bounding_rect() if block.lines else [x1, y1, x2 - x1, y2 - y1])
        # A rotated block's unrotated layout and the detector may round their
        # edges on opposite sides of a pixel. Never clip an exact manual fit.
        area = frame.intersected(QRectF(*region))
        if abs(area.width() - frame.width()) <= 1 and abs(area.height() - frame.height()) <= 1:
            area = frame
        if area.isEmpty():
            area = frame
        # The column slots are relative to the frame origin; keep the source
        # columns and emphasis marks in absolute page coordinates.
        block.xyxy = [int(area.left()), int(area.top()), int(area.right()), int(area.bottom())]
        if block.overlay_columns:
            block.overlay_columns = _clip(block.overlay_columns, area)
            block.overlay_marks = _clip(block.overlay_marks, frame) if block.overlay_columns else []
    block._bounding_rect = list(area.getRect())
    trial = _keep(stack, TextBlkItem(block, item.idx))
    auto_size = pcfg.let_autolayout_flag and pcfg.let_fntsize_flag == 0
    fit = fit_text_in_shape(trial, auto_size=auto_size, bounding_rect=area)
    if not block.bubble_layout and fit.overflow:
        # Very tight manual selections may need a size below the standard
        # readability floor. Never expand the selection into adjacent artwork.
        ceiling = fit.font_size * .85
        while fit.overflow and ceiling >= 1:
            fit = fit_text_in_shape(trial, auto_size=True, bounding_rect=area, ceiling=ceiling)
            ceiling *= .85
    if block.bubble_layout:
        # The page's lettering frame can be much larger than its OCR area.
        block.xyxy = list(source.xyxy)
    return trial


def selected_layout_command(window: MainWindow, drawn: Sequence[tuple[TextBlkItem, QRectF]],
                            run: SelectionRun, command: RunBlkTransCommand) -> QUndoCommand | None:
    """Fit trusted first translations and keep the operation one canvas edit.

    >>> callable(selected_layout_command)
    True
    """
    if not drawn:
        return None
    manager = window.st_manager
    initial = [(item, frame, item.document().firstBlock().charFormat()) for item, frame in drawn]
    steps = []
    unmatched = []
    fitted = {}
    with ExitStack() as stack:
        for item, frame in drawn:
            source = run.layout_sources.get(item.idx)
            if source is None:
                unmatched.append((item, frame))
                continue
            try:
                fitted[item.idx] = _fit(window, stack, item, frame, source)
            except (ArithmeticError, RuntimeError, ValueError) as error:
                # A degenerate detection must not strand the preceding native
                # text edit outside the canvas history.
                logger.warning('Cannot fit detected box %s, retaining the drawn frame: %s', item.idx, error)
                unmatched.append((item, frame))
        if fitted and pcfg.let_autolayout_flag and pcfg.let_fntsize_flag == 0:
            # The normal grouping pass can shrink every member. Give it only
            # copies of translated neighbours with matching measured sizes.
            sizes = {(i.fontformat.vertical, round(i.blk._detected_font_size, 1))
                     for i in fitted.values() if i.blk._detected_font_size > 0 and not i.blk.uses_stroke_mask}
            peers = [_keep(stack, copy_as_saved(i)) for i in manager.textblk_item_list
                     if i.idx not in fitted and (i.fontformat.vertical, round(i.blk._detected_font_size, 1)) in sizes
                     and i.toPlainText().strip()]
            even_bubble_sizes([*peers, *fitted.values()], include_measured_rectangles=True)
        for item, frame in drawn:
            if item.idx in fitted:
                steps.append(_MatchedLayout(item, frame, fitted[item.idx]))
    if unmatched:
        layout = manager.page_layout_command(unmatched, run.styled_drawn)
        layout.on_restore = command.sync_text
        steps.append(layout)
    command.drawn_states = [
        (item, frame, before, item.document().firstBlock().charFormat())
        for item, frame, before in initial
    ]
    command.drawn_panel = manager.formatpanel
    return CommandSequence(steps, after_redo=command.sync_drawn_panel)
