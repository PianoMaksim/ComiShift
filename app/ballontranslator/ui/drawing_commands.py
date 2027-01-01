from qtpy.QtCore import Signal, Qt, QPointF, QSize, QLineF, QRectF, QPoint
from qtpy.QtGui import QPen, QColor, QCursor, QPainter, QPixmap, QBrush, QFontMetrics, QImage, QTextCursor
try:
    from qtpy.QtWidgets import QUndoCommand
except:
    from qtpy.QtGui import QUndoCommand

from typing import Callable, Optional, Sequence, Union, Tuple, List
from uuid import uuid4
import numpy as np
from ballontranslator.utils.logger import logger
from ballontranslator.utils.erase_mask import union_masks

from .image_edit import ImageEditMode, PixmapItem, DrawingLayer, StrokeImgItem
from .canvas import Canvas, TextBlkItem
from .pixel_history import PageEdit
from .text_engine.editing.widgets import TransPairWidget


class StrokeItemUndoCommand(QUndoCommand):
    def __init__(
        self, target_layer: DrawingLayer, rect: tuple[int, int, int, int],
        qimg: QImage, erasing: bool = False,
    ) -> None:
        super().__init__()
        self.qimg = qimg
        self.x = rect[0]
        self.y = rect[1]
        self.target_layer = target_layer
        self.key = uuid4().hex
        if erasing:
            self.compose_mode = QPainter.CompositionMode.CompositionMode_DestinationOut
        else:
            self.compose_mode = QPainter.CompositionMode.CompositionMode_SourceOver
        
    def undo(self) -> None:
        if self.qimg is not None:
            self.target_layer.removeQImage(self.key)

    def redo(self) -> None:
        if self.qimg is not None:
            self.target_layer.addQImage(self.x, self.y, self.qimg, self.compose_mode, self.key)


class InpaintUndoCommand(QUndoCommand):
    def __init__(self, canvas: Canvas, inpainted: np.ndarray, mask: np.ndarray, inpaint_rect: List[int], merge_existing_mask=False):
        super().__init__()
        self.canvas = canvas
        if merge_existing_mask:
            x, y, r, b = inpaint_rect
            mask = np.bitwise_or(mask, canvas.imgtrans_proj.mask_array[y:b, x:r])
        self.page_edits = (PageEdit(inpaint_rect, inpainted, mask),)

    def redo(self) -> None:
        self.page_edits[0].toggle(self.canvas.imgtrans_proj, getattr(self.canvas, 'text_undo_stack', None))
        self.canvas.updateLayers()

    def undo(self) -> None:
        self.redo()


class RunBlkTransCommand(QUndoCommand):
    def __init__(self, canvas: Canvas, blkitems: List[TextBlkItem], transpairw_list: List[TransPairWidget],
                 mode: int, results=None, history=None) -> None:
        super().__init__()
        self.op_counter = -1
        self.blkitems = blkitems
        self.transpairw_list = transpairw_list
        self.history = history
        self.refresh_context = None
        self.edited = []
        self.erase_records = []
        self.drawn_states = []
        self.drawn_panel = None
        # Only a committed translation or repair overrides the automatic choice.
        # Kept lettering can be smaller than its editing frame. Fitting and
        # resetting the frame can also shift the columns and emphasis marks.
        self.original_items = [
            (item, list(item.blk.xyxy), item.blk.overlay_columns, item.blk.overlay_marks)
            for item in blkitems if mode != 0 and item.blk.keep_original
        ]
        if results is None:
            results = [item.blk for item in blkitems]
        if mode < 3:
            for item, pair, result in zip(blkitems, transpairw_list, results):
                if mode != 0:
                    self._replace(pair.e_trans, result.translation)
                    self._replace(item, result.translation)
                if mode >= 0:
                    self._replace(pair.e_source, result.get_text())

        self.canvas = canvas
        self.mode = mode
        if mode > 1:
            self.page_edits = []
            self.recovered_marks = []
            for item, result in zip(self.blkitems, results):
                inpainted_dict = result.region_inpaint_dict
                result.region_inpaint_dict = None
                before = item.blk.erase_mask
                record = (result.erase_mask if inpainted_dict is None
                          else inpainted_dict.get('erase_mask') or None)
                if record is not None and record != before:
                    self.erase_records.append((item, before, union_masks((before, record))))
                if inpainted_dict is not None:
                    # A rebuilt mask may carry detached dots that an older
                    # project didn't know about. Replay both as one edit.
                    if 'overlay_marks' in inpainted_dict:
                        self.recovered_marks.append((item, item.blk.overlay_marks, inpainted_dict['overlay_marks']))
                    self.page_edits.append(PageEdit(
                        inpainted_dict['inpaint_rect'], inpainted_dict['inpainted'], inpainted_dict['mask'],
                    ))

    def _replace(self, editor, value):
        # A no-op must not consume an earlier user edit on undo.
        if editor.toPlainText() == value:
            return
        editor.in_redo_undo = True
        cursor = editor.textCursor()
        cursor.beginEditBlock()
        try:
            editor.setPlainTextAndKeepUndoStack(value)
        finally:
            cursor.endEditBlock()
            editor.in_redo_undo = False
            editor.updateUndoSteps()
        self.edited.append(editor)

    def sync_text(self):
        if self.mode < 3:
            for item, pair in zip(self.blkitems, self.transpairw_list):
                source = pair.e_source.toPlainText()
                if item.blk.get_text() != source:
                    item.blk.text = [source]
                if self.mode != 0:
                    item.blk.translation = item.toPlainText()
                    item.blk.rich_text = item.toHtml() if item.blk.translation else ''

    def _sync(self, redo: bool) -> None:
        # Qt does not undo the first paragraph's insertion format. In a
        # newly drawn box, fitting the translation can shrink that format.
        for item, frame, before, after in self.drawn_states:
            fmt = after if redo else before
            if item.document().firstBlock().charFormat() != fmt:
                item.in_redo_undo = True
                try:
                    QTextCursor(item.document()).setBlockCharFormat(fmt)
                finally:
                    item.in_redo_undo = False
                    item.updateUndoSteps()
            # Undoing layout first can enlarge a small frame while the long
            # translation is still present. Restore it after undoing the text.
            if not redo:
                item.setRect(frame)
        self.sync_text()
        # Two frames may share already clean ink without a pixel edit.
        for item, before, after in self.erase_records:
            item.blk.erase_mask = after if redo else before
        for item, area, columns, marks in self.original_items:
            item.blk.keep_original = not redo
            if not redo:
                item.blk.xyxy = list(area)
                item.blk.overlay_columns = columns
                item.blk.overlay_marks = marks
        if self.history is not None:
            self.history.apply(self.canvas.imgtrans_proj, redo)
            if self.refresh_context is not None:
                self.refresh_context()

    def redo(self) -> None:

        if self.mode > 1 and self.page_edits:
            self.canvas.draw_undo_stack.resetClean()
            for edit in self.page_edits:
                edit.toggle(self.canvas.imgtrans_proj, self.canvas.draw_undo_stack)
            for item, _, marks in self.recovered_marks:
                item.blk.overlay_marks = marks
            self.canvas.updateLayers()

        if self.op_counter < 0:
            self.op_counter += 1
        else:
            for editor in self.edited:
                editor.redo()
        self._sync(True)

    def undo(self) -> None:

        if self.mode > 1 and self.page_edits:
            self.canvas.draw_undo_stack.resetClean()
            for edit in reversed(self.page_edits):
                edit.toggle(self.canvas.imgtrans_proj, self.canvas.draw_undo_stack)
            for item, marks, _ in self.recovered_marks:
                item.blk.overlay_marks = marks
            self.canvas.updateLayers()

        for editor in reversed(self.edited):
            editor.undo()
        self._sync(False)
        self.sync_drawn_panel()

    def sync_drawn_panel(self) -> None:
        # Deselecting writes the panel's active format back to its owner.
        # Refresh only after both the document and layout have been restored.
        if self.drawn_panel is not None:
            owner = self.drawn_panel.textblk_item
            if any(owner is item for item, *_ in self.drawn_states):
                self.drawn_panel.set_textblk_item(owner)


class CommandSequence(QUndoCommand):
    """Several commands as one step of history: redone in order, undone in reverse.

    >>> class Note(QUndoCommand):
    ...     def __init__(self, name: str) -> None:
    ...         super().__init__()
    ...         self.name = name
    ...     def redo(self) -> None:
    ...         print('redo', self.name)
    ...     def undo(self) -> None:
    ...         print('undo', self.name)
    >>> both = CommandSequence((Note('text'), Note('layout')))
    >>> both.redo()
    redo text
    redo layout
    >>> both.undo()
    undo layout
    undo text
    """

    def __init__(self, commands: Sequence[QUndoCommand], *,
                 after_redo: Optional[Callable[[], None]] = None) -> None:
        super().__init__()
        self.commands = tuple(commands)
        self.page_edits = tuple(edit for command in self.commands
                                for edit in getattr(command, 'page_edits', ()))
        self.after_redo = after_redo

    def redo(self) -> None:
        for command in self.commands:
            command.redo()
        if self.after_redo is not None:
            self.after_redo()

    def undo(self) -> None:
        for command in reversed(self.commands):
            command.undo()
