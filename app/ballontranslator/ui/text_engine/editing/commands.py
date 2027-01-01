from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Callable, List, NamedTuple, Optional, Sequence, Tuple, Union

from qtpy.QtGui import QFont, QTextCharFormat, QTextCursor, QTextDocument
from qtpy.QtCore import QPointF, QRectF
try:
    from qtpy.QtWidgets import QUndoCommand
except:
    from qtpy.QtGui import QUndoCommand

from ..item import TextBlkItem, TextBlock
from ..annotations import insert_plain_text, prepare_ruby_insertion
from ..rendering.indexing import _utf16_boundaries
from .widgets import TransTextEdit, SourceTextEdit
from ballontranslator.utils.fontformat import (
    FontFormat,
    FontWeight,
    TextTransformStack,
)
from ballontranslator.utils.text_effects import TextEffectStack
from ballontranslator.utils.text_alpha_mask import TextAlphaMask
from ballontranslator.utils.bubble_shape import BubbleShape
from ...misc import doc_replace, doc_replace_no_shift
from ..shape_control import TextBlkShapeControl
from ...page_search_widget import PageSearchWidget, Matched
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.original_text import non_japanese
from ballontranslator.utils.text_processing import capitalize_sentences

if TYPE_CHECKING:
    from ..formatting.panel import FontFormatPanel


def propagate_user_edit(
    target_edit: Union[TransTextEdit, TextBlkItem],
    pos: int,
    removed: int,
    added_text: str,
    joint_previous: bool = False,
) -> None:
    """Replay one raw Qt UTF-16 edit in the paired document.

    Glyph clusters do not affect document positions, and the source-provided
    removal count avoids Python code-point length inference for supplementary
    characters.

    >>> callable(propagate_user_edit)
    True
    """
    cursor = target_edit.textCursor()
    cursor.setPosition(pos)
    if joint_previous:
        cursor.joinPreviousEditBlock()
    else:
        cursor.beginEditBlock()
    if removed > 0:
        # Some Qt document replacements include the terminal paragraph
        # separator in charsRemoved. It is not cursor-selectable.
        selection_end = min(
            pos + removed,
            target_edit.document().characterCount() - 1,
        )
        cursor.setPosition(
            selection_end,
            QTextCursor.MoveMode.KeepAnchor,
        )
    # During focus loss the paired editor may already have focus. Replaying
    # the edit must not publish it again as a new user action.
    in_redo_undo = target_edit.in_redo_undo
    target_edit.in_redo_undo = True
    try:
        if isinstance(target_edit, TextBlkItem):
            prepare_ruby_insertion(cursor, added_text)
            insert_plain_text(
                cursor, added_text, vertical=target_edit.fontformat.vertical,
            )
        else:
            cursor.insertText(added_text)
        cursor.endEditBlock()
        target_edit.old_undo_steps = target_edit.document().availableUndoSteps()
    finally:
        target_edit.in_redo_undo = in_redo_undo


def _replace_changed_text(
    document: QTextDocument,
    before: str,
    after: str,
) -> bool:
    """Replace only changed spans in one document edit block.

    >>> document = QTextDocument('hELLO world')
    >>> _replace_changed_text(document, 'hELLO world', 'Hello world')
    True
    >>> document.toPlainText()
    'Hello world'
    >>> _replace_changed_text(document, 'Hello world', 'Hello world')
    False
    """
    if before == after:
        return False
    if document.toPlainText() != before:
        raise ValueError('document text changed before replacement')

    if len(before) == len(after):
        replacements = [
            (index, index + 1, index, index + 1)
            for index, (old, new) in enumerate(zip(before, after))
            if old != new
        ]
    else:
        replacements = [
            (old_start, old_end, new_start, new_end)
            for tag, old_start, old_end, new_start, new_end
            in SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
            if tag != 'equal'
        ]

    boundaries = _utf16_boundaries(before)
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    try:
        for old_start, old_end, new_start, new_end in reversed(replacements):
            formats = []
            for index in range(old_start, old_end):
                format_cursor = QTextCursor(document)
                format_cursor.setPosition(boundaries[index])
                format_cursor.setPosition(
                    boundaries[index + 1],
                    QTextCursor.MoveMode.KeepAnchor,
                )
                formats.append(QTextCharFormat(format_cursor.charFormat()))

            cursor.setPosition(boundaries[old_start])
            cursor.setPosition(
                boundaries[old_end],
                QTextCursor.MoveMode.KeepAnchor,
            )
            insertion_format = QTextCharFormat(cursor.charFormat())
            cursor.removeSelectedText()
            for index, character in enumerate(after[new_start:new_end]):
                char_format = (
                    formats[min(index, len(formats) - 1)]
                    if formats
                    else insertion_format
                )
                cursor.insertText(character, char_format)
    finally:
        cursor.endEditBlock()
    return True


BubbleShapeState = Tuple[Optional[BubbleShape], bool, Tuple[float, float, float, float]]


class SetBubbleShapeCommand(QUndoCommand):
    """Restore constraint activation, cubic nodes and logical frame together."""

    def __init__(self, items: Sequence[TextBlkItem], before: Sequence[BubbleShapeState],
                 after: Sequence[BubbleShapeState], *, reframe: bool = False) -> None:
        super().__init__()
        self.items, self.before, self.after = tuple(items), tuple(before), tuple(after)
        self.reframed = [(item, item.blk.overlay_layout_scale) for item in items
                         if reframe and item.blk.overlay_columns]
        if len(self.items) != len(self.before) or len(self.items) != len(self.after):
            raise ValueError('bubble edit state must match its targets')

    def _apply(self, states: Sequence[BubbleShapeState]) -> None:
        for item, (shape, enabled, rect) in zip(self.items, states):
            item.set_bubble_shape(shape, enabled, QRectF(*rect))

    def redo(self) -> None:
        for item, _ in self.reframed:
            item.blk.overlay_layout_scale = None
        self._apply(self.after)

    def undo(self) -> None:
        for item, scale in self.reframed:
            item.blk.overlay_layout_scale = scale
        self._apply(self.before)


class SetTextTransformCommand(QUndoCommand):
    """Atomically apply complete transform state to one or more items."""

    def __init__(
        self,
        items: Sequence[TextBlkItem],
        before: Sequence[TextTransformStack],
        after: Sequence[TextTransformStack],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        self.items = tuple(items)
        if len(self.items) != len(before) or len(self.items) != len(after):
            raise ValueError("items, before, and after must have the same length")
        self.before = tuple(before)
        self.after = tuple(after)
        self.refresh_callback = refresh_callback

    @classmethod
    def create(
        cls,
        items: Sequence[TextBlkItem],
        before: Sequence[TextTransformStack],
        after: Sequence[TextTransformStack],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> Optional["SetTextTransformCommand"]:
        """Build a command, or return ``None`` for an unchanged state."""
        command = cls(items, before, after, refresh_callback)
        return None if command.before == command.after else command

    def _apply(self, states: Sequence[TextTransformStack]) -> None:
        for item, state in zip(self.items, states):
            item.set_text_transform(state, preview=False)
        if self.refresh_callback is not None:
            self.refresh_callback()

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class SetTextEffectStackCommand(QUndoCommand):
    """Atomically replace complete effect state on selected text items.

    >>> SetTextEffectStackCommand.create([], [], []) is None
    True
    """

    def __init__(
        self,
        items: Sequence[TextBlkItem],
        before: Sequence[TextEffectStack],
        after: Sequence[TextEffectStack],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        self.items = tuple(items)
        if len(self.items) != len(before) or len(self.items) != len(after):
            raise ValueError("items, before, and after must have the same length")
        self.before = tuple(before)
        self.after = tuple(after)
        self.refresh_callback = refresh_callback

    @classmethod
    def create(
        cls,
        items: Sequence[TextBlkItem],
        before: Sequence[TextEffectStack],
        after: Sequence[TextEffectStack],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> Optional["SetTextEffectStackCommand"]:
        command = cls(items, before, after, refresh_callback)
        return None if command.before == command.after else command

    def _apply(self, states: Sequence[TextEffectStack]) -> None:
        for item, state in zip(self.items, states):
            item.set_text_effects(state, preview=False)
        if self.refresh_callback is not None:
            self.refresh_callback()

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class SetTextAlphaMaskCommand(QUndoCommand):
    """Replace one TextBlock-owned mask without touching document history.

    >>> hasattr(SetTextAlphaMaskCommand, 'create')
    True
    """

    def __init__(
        self,
        item: TextBlkItem,
        before: Optional[TextAlphaMask],
        after: Optional[TextAlphaMask],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()
        if before is not None and not isinstance(before, TextAlphaMask):
            raise TypeError('before mask requires TextAlphaMask or None')
        if after is not None and not isinstance(after, TextAlphaMask):
            raise TypeError('after mask requires TextAlphaMask or None')
        self.item = item
        self.before = before
        self.after = after
        self.refresh_callback = refresh_callback

    @classmethod
    def create(
        cls,
        item: TextBlkItem,
        before: Optional[TextAlphaMask],
        after: Optional[TextAlphaMask],
        refresh_callback: Optional[Callable[[], None]] = None,
    ) -> Optional["SetTextAlphaMaskCommand"]:
        if before == after:
            return None
        return cls(item, before, after, refresh_callback)

    def _apply(self, mask: Optional[TextAlphaMask]) -> None:
        self.item.set_text_alpha_mask(mask, preview=False)
        if self.refresh_callback is not None:
            self.refresh_callback()

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class MoveBlkItemsCommand(QUndoCommand):
    def __init__(
        self,
        items: List[TextBlkItem],
        before_positions: Optional[Sequence[QPointF]] = None,
        after_positions: Optional[Sequence[QPointF]] = None,
    ):
        super(MoveBlkItemsCommand, self).__init__()
        self.items = list(items)
        self.old_pos_lst: List[QPointF] = []
        self.new_pos_lst: List[QPointF] = []
        if before_positions is not None and len(before_positions) != len(self.items):
            raise ValueError('items and before_positions must have the same length')
        if after_positions is not None and len(after_positions) != len(self.items):
            raise ValueError('items and after_positions must have the same length')
        for index, item in enumerate(self.items):
            logical = item.logical_position()
            logical_offset = logical - item.pos()
            before = (
                QPointF(before_positions[index])
                if before_positions is not None
                else item._old_pos + logical_offset
            )
            after = (
                QPointF(after_positions[index])
                if after_positions is not None
                else logical
            )
            self.old_pos_lst.append(before)
            self.new_pos_lst.append(after)
            item._old_pos = item.pos()
        if self.old_pos_lst == self.new_pos_lst:
            self.setObsolete(True)

    def _apply(self, positions: Sequence[QPointF]):
        for item, position in zip(self.items, positions):
            item.set_logical_position(position)
            item._old_pos = item.pos()

    def redo(self):
        self._apply(self.new_pos_lst)

    def undo(self):
        self._apply(self.old_pos_lst)


class MoveByKeyCommand(QUndoCommand):
    def __init__(
        self,
        blkitems: List[TextBlkItem],
        direction: QPointF,
    ) -> None:
        super().__init__()
        self.blkitems = blkitems
        self.direction = direction
        self.ori_pos_list = []
        self.end_pos_list = []
        for blk in blkitems:
            pos = blk.logical_position()
            self.ori_pos_list.append(pos)
            self.end_pos_list.append(pos + direction)

    def undo(self):
        for blk, pos in zip(self.blkitems, self.ori_pos_list):
            blk.set_logical_position(pos)
            blk._old_pos = blk.pos()

    def redo(self):
        for blk, pos in zip(self.blkitems, self.end_pos_list):
            blk.set_logical_position(pos)
            blk._old_pos = blk.pos()

    def mergeWith(self, other: QUndoCommand) -> bool:
        canmerge = (
            self.blkitems == other.blkitems
            and self.direction == other.direction
        )
        if canmerge:
            self.end_pos_list = other.end_pos_list
        return canmerge

    def id(self):
        return 1


class _StyleState(NamedTuple):
    fmt: FontFormat
    rect: QRectF
    area: tuple[int, ...]
    defaults: tuple[QFont, QTextCharFormat]

    @classmethod
    def capture(cls, item: TextBlkItem, fmt: FontFormat) -> '_StyleState':
        doc = item.document()
        return cls(fmt, item.absBoundingRect(qrect=True), tuple(item.blk.xyxy),
                   (doc.defaultFont(), doc.firstBlock().charFormat()))


class ApplyFontformatCommand(QUndoCommand):
    """Keep whole-style edits in the canvas item's native rich-text history.

    >>> callable(ApplyFontformatCommand.undo)
    True
    """

    def __init__(
        self,
        items: List[TextBlkItem],
        trans_widget_lst: List[TransTextEdit],
        fontformat: FontFormat,
        formatpanel: Optional['FontFormatPanel'] = None,
    ) -> None:
        super().__init__()
        self.formatpanel = formatpanel
        self.targets = tuple(zip(items, trans_widget_lst))
        self.before = [_StyleState.capture(item, item.get_fontformat()) for item in items]
        self.new_fmt = fontformat.deepcopy()
        self.after: list[_StyleState] = []
        self.changed: list[bool] = []

    def redo(self) -> None:
        if self.after:
            self._restore(self.after, redo=True)
            return
        for item, edit in self.targets:
            # Qt merges adjacent typing across focus changes. Mark a merge
            # boundary in the plain editor without consuming its undo history.
            # Project save state belongs to the canvas stack.
            edit.document().setModified(False)
            doc = item.document()
            steps = doc.availableUndoSteps()
            blocked = item.block_change_signal
            item.block_change_signal = True
            cursor = QTextCursor(doc)
            cursor.beginEditBlock()
            try:
                item.set_fontformat(self.new_fmt, set_char_format=True)
            finally:
                cursor.endEditBlock()
                item.block_change_signal = blocked
                item.updateUndoSteps()
            self.changed.append(item.old_undo_steps != steps)
            self.after.append(_StyleState.capture(item, self.new_fmt))

    def _restore(self, states: Sequence[_StyleState], *, redo: bool) -> None:
        for (item, edit), state, changed in zip(self.targets, states, self.changed):
            edit.document().setModified(False)
            blocked = item.block_change_signal
            item.block_change_signal = True
            try:
                if changed:
                    if redo:
                        item.document().redo()
                    else:
                        item.document().undo()
                item.set_fontformat(state.fmt, document_defaults=state.defaults)
                item.setRect(state.rect)
                item.blk.xyxy = list(state.area)
            finally:
                item.block_change_signal = blocked
                item.updateUndoSteps()

        # Deselecting writes the panel's copy back to its current owner.
        # Refresh that copy only when this command restored that same item.
        panel = self.formatpanel
        if panel is not None and not panel.global_mode():
            owner = panel.textblk_item
            if any(owner is item for item, _ in self.targets):
                panel.set_textblk_item(owner)

    def undo(self) -> None:
        self._restore(self.before, redo=False)

    
class ReshapeItemCommand(QUndoCommand):
    def __init__(self, item: TextBlkItem):
        super(ReshapeItemCommand, self).__init__()
        self.item = item
        self._old_rect = item._old_rect
        self._new_rect = item.absBoundingRect(qrect=True)
        self._new_overlay_scale = item.blk.overlay_layout_scale
        self._old_overlay_scale = getattr(item, '_old_overlay_scale', self._new_overlay_scale)
        self.idx = -1

    def redo(self):
        if self.idx < 0:
            self.idx += 1
            return
        self.item.set_overlay_layout_scale(self._new_overlay_scale)
        self.item.setRect(self._new_rect)

    def undo(self) -> None:
        self.item.set_overlay_layout_scale(self._old_overlay_scale)
        self.item.setRect(self._old_rect)

    def mergeWith(self, command: QUndoCommand):
        item = command.item
        if self.item != item:
            return False
        self._new_rect = item.absBoundingRect(qrect=True)
        self._new_overlay_scale = item.blk.overlay_layout_scale
        return True


class RotateItemCommand(QUndoCommand):
    """Commit a shared angle and restore each block's starting angle on undo."""

    def __init__(self, before: Sequence[Tuple[TextBlkItem, float]], angle: float) -> None:
        super().__init__()
        self.before = tuple(before)
        self.angle = angle

    def redo(self) -> None:
        for item, _ in self.before:
            item.setAngle(self.angle)

    def undo(self) -> None:
        for item, original in self.before:
            item.setAngle(original)


class _LayoutState(NamedTuple):
    rect: QRectF
    font_size: float
    frgb: tuple[float, ...]
    font_weight: FontWeight
    vertical: bool
    source_vertical: Optional[bool]
    alignment: int
    vertical_alignment: int
    line_spacing: float
    line_spacing_type: int

    @classmethod
    def capture(cls, item: TextBlkItem) -> '_LayoutState':
        fmt = item.fontformat
        return cls(item.absBoundingRect(qrect=True), fmt.font_size, tuple(fmt.frgb), fmt.font_weight, fmt.vertical,
                   item.blk.src_is_vertical, fmt.alignment, fmt.vertical_alignment,
                   fmt.line_spacing, fmt.line_spacing_type)


class AutoLayoutCommand(QUndoCommand):
    """Group layout edits in native document history and restore their frames.

    >>> callable(AutoLayoutCommand.undo)
    True
    """

    def __init__(self, items: Sequence[TextBlkItem], editors: Sequence[TransTextEdit],
                 layout: Callable[[TextBlkItem], Optional[bool]], *, update_blk_rect: bool = True,
                 on_restore: Optional[Callable[[], None]] = None) -> None:
        super().__init__()
        self.update_blk_rect = update_blk_rect
        self.on_restore = on_restore
        self.items, self.editors = tuple(items), tuple(editors)
        self.before = [_LayoutState.capture(item) for item in items]
        self.after: list[_LayoutState] = []
        self.changed: list[tuple[bool, bool]] = []
        for item, editor in zip(self.items, self.editors):
            old_steps = (item.document().availableUndoSteps(), editor.document().availableUndoSteps())
            replaying = item.in_redo_undo, editor.in_redo_undo
            item.in_redo_undo = editor.in_redo_undo = True
            cursors = QTextCursor(item.document()), QTextCursor(editor.document())
            for cursor in cursors:
                cursor.beginEditBlock()
            try:
                layout(item)
            finally:
                for cursor in cursors:
                    cursor.endEditBlock()
                item.in_redo_undo, editor.in_redo_undo = replaying
                item.updateUndoSteps()
                editor.updateUndoSteps()
            self.changed.append((item.old_undo_steps != old_steps[0], editor.old_undo_steps != old_steps[1]))
            self.after.append(_LayoutState.capture(item))
        self.initial_redo = True

    def _restore(self, states: Sequence[_LayoutState], redo: bool) -> None:
        for item, editor, state, changes in zip(self.items, self.editors, states, self.changed):
            replaying = item.in_redo_undo, editor.in_redo_undo
            item.in_redo_undo = editor.in_redo_undo = True
            try:
                item.fontformat.font_size = state.font_size
                item.fontformat.frgb = list(state.frgb)
                item.fontformat.font_weight = state.font_weight
                # Qt restores paragraph formats, but unformatted paragraphs
                # and the next fit also read the item-wide spacing defaults.
                item.layout.line_spacing = item.fontformat.line_spacing = state.line_spacing
                item.layout.linespacing_type = item.fontformat.line_spacing_type = state.line_spacing_type
                for target, changed in zip((item, editor), changes):
                    if changed:
                        if redo:
                            target.document().redo()
                        else:
                            target.document().undo()
                # Layout of a new, hand-drawn box can also change writing mode and
                # alignment. These are item settings outside Qt's document history.
                if item.fontformat.vertical != state.vertical:
                    item.setVertical(state.vertical, sync_document_formats=False)
                item.blk.src_is_vertical = state.source_vertical
                if item.fontformat.alignment != state.alignment:
                    item.setAlignment(state.alignment, repaint_background=False)
                if item.fontformat.vertical_alignment != state.vertical_alignment:
                    item.setVerticalAlignment(state.vertical_alignment, repaint_background=False)
                # A manual resize can change the layout frame without rewriting the OCR area.
                item.setRect(state.rect, update_blk_rect=self.update_blk_rect)
                if not self.update_blk_rect:
                    item.blk._bounding_rect = item.absBoundingRect()
            finally:
                item.in_redo_undo, editor.in_redo_undo = replaying
                item.updateUndoSteps()
                editor.updateUndoSteps()
        if self.on_restore is not None:
            self.on_restore()

    def redo(self) -> None:
        if self.initial_redo:
            self.initial_redo = False
            return
        self._restore(self.after, True)

    def undo(self) -> None:
        self._restore(self.before, False)


class ReframeCommand(QUndoCommand):
    """One history step for a redrawn frame: its wrapping geometry, then its fitted text.

    Both parts are applied before the push; the push's redo only repeats the
    geometry and lets the layout command skip its first redo. The detected
    area follows the frame except on overlays, whose source coordinates are
    needed for repair. Undo restores the old area supplied in ``areas``.

    >>> ReframeCommand.__mro__[1].__name__
    'QUndoCommand'
    """

    def __init__(self, geometry: SetBubbleShapeCommand, layout: AutoLayoutCommand,
                 areas: Sequence[list[int]]) -> None:
        super().__init__()
        self.geometry, self.layout = geometry, layout
        self.areas = [list(area) for area in areas]

    def redo(self) -> None:
        self.geometry.redo()
        self.layout.redo()

    def undo(self) -> None:
        self.layout.undo()
        self.geometry.undo()
        # Setting the old frame back made the area follow that frame instead.
        for item, area in zip(self.geometry.items, self.areas):
            item.blk.xyxy = list(area)


class SqueezeCommand(QUndoCommand):
    def __init__(self, blkitem_lst: List[TextBlkItem], ctrl: TextBlkShapeControl):
        super(SqueezeCommand, self).__init__()
        self.blkitem_lst = blkitem_lst
        self.old_rect_lst = []
        self.ctrl = ctrl
        for item in blkitem_lst:
            self.old_rect_lst.append(item.absBoundingRect(qrect=True))
    
    def redo(self):
        for blk in self.blkitem_lst:
            blk.squeezeBoundingRect()

    def undo(self):
        for blk, rect in zip(self.blkitem_lst, self.old_rect_lst):
            blk.setRect(rect, repaint=True)
            if blk.under_ctrl:
                self.ctrl.updateBoundingRect()

class TextItemEditCommand(QUndoCommand):
    def __init__(self, blkitem: TextBlkItem, trans_edit: TransTextEdit, num_steps: int, formatpanel=None):
        super(TextItemEditCommand, self).__init__()
        self.op_counter = 0
        self.edit = trans_edit
        self.blkitem = blkitem
        self.num_steps = num_steps
        self.is_formatting = blkitem.is_formatting
        self.old_ffmt_values = self.new_ffmt_values = None
        if blkitem.is_formatting and blkitem.old_ffmt_values is not None:
            self.old_ffmt_values = blkitem.old_ffmt_values.copy()
            self.new_ffmt_values = self.old_ffmt_values.copy()
            for k in self.new_ffmt_values:
                self.new_ffmt_values[k] = getattr(blkitem.fontformat, k)
        self.formatpanel = formatpanel

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return
        
        self.blkitem.repaint_on_changed = False
        if self.new_ffmt_values is not None:
            for k, v in self.new_ffmt_values.items():
                self.blkitem.fontformat[k] = v
        self.blkitem.redo()
        self.blkitem.repaint_on_changed = True
        if self.num_steps > 0:
            self.blkitem.repaint_background()

        if self.is_formatting and self.blkitem == self.formatpanel.textblk_item:
            multi_size = not self.blkitem.isEditing() and self.blkitem.isMultiFontSize()
            self.formatpanel.set_active_format(self.blkitem.get_fontformat(), multi_size)

        if self.edit is not None and not self.is_formatting:
            self.edit.redo()

    def undo(self):
        self.blkitem.repaint_on_changed = False
        if self.old_ffmt_values is not None:
            for k, v in self.old_ffmt_values.items():
                self.blkitem.fontformat[k] = v
        self.blkitem.undo()
        self.blkitem.repaint_on_changed = True
        if self.num_steps > 0:
            self.blkitem.repaint_background()

        if self.is_formatting and self.blkitem == self.formatpanel.textblk_item:
            multi_size = not self.blkitem.isEditing() and self.blkitem.isMultiFontSize()
            self.formatpanel.set_active_format(self.blkitem.get_fontformat(), multi_size)

        if self.edit is not None and not self.is_formatting:
            self.edit.undo()


class TextEditCommand(QUndoCommand):
    def __init__(self, edit: Union[SourceTextEdit, TransTextEdit], num_steps: int, blkitem: TextBlkItem) -> None:
        super().__init__()
        # TODO: remove it for transtextedit
        self.edit = edit
        self.blkitem = blkitem
        self.op_counter = 0
        self.num_steps = num_steps

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return
        self.edit.redo()
        if self.blkitem is not None:
            self.blkitem.redo()

    def undo(self):
        self.edit.undo()
        if self.blkitem is not None:
            self.blkitem.undo()


class PageReplaceOneCommand(QUndoCommand):
    def __init__(self, se: PageSearchWidget, parent=None):
        super(PageReplaceOneCommand, self).__init__(parent)
        self.op_counter = 0
        self.sw = se
        self.reptxt = self.sw.replace_editor.toPlainText()
        self.sel_start = self.sw.current_cursor.selectionStart()
        self.oritxt = self.sw.current_cursor.selectedText()
        self.ori_len = len(self.oritxt)
        self.edit: Union[SourceTextEdit, TransTextEdit] = self.sw.current_edit
        self.edit_is_src = type(self.edit) == SourceTextEdit
        self.blkitem = self.sw.textblk_item_list[self.sw.current_edit.idx]

        if self.sw.current_edit is not None and self.sw.isVisible():
            move = self.sw.move_cursor(1)
            if move == 0:
                self.sw.result_pos = min(self.sw.counter_sum - 1, self.sw.result_pos + 1)
            else:
                self.sw.result_pos = 0

        if not self.edit_is_src:
            cursor = self.blkitem.textCursor()
            cursor.setPosition(self.sel_start)
            cursor.setPosition(self.sel_start+self.ori_len, QTextCursor.MoveMode.KeepAnchor)
            cursor.beginEditBlock()
            cursor.insertText(self.reptxt)
            cursor.endEditBlock()

        self.rep_cursor = self.edit.textCursor()
        self.rep_cursor.setPosition(self.sel_start)
        self.rep_cursor.setPosition(self.sel_start+self.ori_len, QTextCursor.MoveMode.KeepAnchor)
        self.rep_cursor.insertText(self.reptxt)
        self.edit.updateUndoSteps()

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return

        if self.sw.current_edit is not None and self.sw.isVisible():
            move = self.sw.move_cursor(1)
            if move == 0:
                self.sw.result_pos = min(self.sw.counter_sum - 1, self.sw.result_pos + 1)
            else:
                self.sw.result_pos = 0

        if not self.edit_is_src:
            self.blkitem.redo()
        self.edit.redo()

    def undo(self):
        if not self.edit_is_src:
            self.blkitem.undo()
        self.sw.update_cursor_on_insert = False
        self.edit.undo()
        self.sw.update_cursor_on_insert = True
        if self.sw.current_edit is not None and self.sw.isVisible():
            move = self.sw.move_cursor(-1)
            if move == 0:
                self.sw.result_pos = max(self.sw.result_pos - 1, 0)
            else:
                self.sw.result_pos = self.sw.counter_sum - 1
            self.sw.updateCounterText()


class PageReplaceAllCommand(QUndoCommand):

    def __init__(self, search_widget: PageSearchWidget) -> None:
        super().__init__()
        self.op_counter = 0
        self.sw = search_widget

        self.rstedit_list: List[SourceTextEdit] = []
        self.blkitem_list: List[TextBlkItem] = []
        curpos_list: List[List[Matched]] = []
        for edit, highlighter in zip(self.sw.search_rstedit_list, self.sw.highlighter_list):
            self.rstedit_list.append(edit)
            curpos_list.append(list(highlighter.matched_map.values()))

        replace = self.sw.replace_editor.toPlainText()
        for edit, curpos_lst in zip(self.rstedit_list, curpos_list):
            redo_blk = type(edit) == TransTextEdit
            if redo_blk:
                blkitem = self.sw.textblk_item_list[edit.idx]
                self.blkitem_list.append(blkitem)
            span_list = [[matched.start, matched.end] for matched in curpos_lst]
            sel_list = doc_replace(edit.document(), span_list, replace)
            if redo_blk:
                doc_replace_no_shift(blkitem.document(), sel_list, replace)
                blkitem.updateUndoSteps()

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return

        for edit in self.rstedit_list:
            edit.redo()
        for blkitem in self.blkitem_list:
            blkitem.redo()

    def undo(self):
        for edit in self.rstedit_list:
            edit.undo()
        for blkitem in self.blkitem_list:
            blkitem.undo()


class GlobalRepalceAllCommand(QUndoCommand):
    def __init__(self, sceneitem_list: dict, background_list: dict, target_text: str, proj: ProjImgTrans) -> None:
        super().__init__()
        self._first_redo = True
        self.proj = proj
        self.trans_list = sceneitem_list['trans']
        self.src_list = sceneitem_list['src']
        self.btrans_list = background_list['trans']
        self.bsrc_list = background_list['src']

        for trans_dict in self.trans_list:
            edit: TransTextEdit = trans_dict['edit']
            item: TextBlkItem = trans_dict['item']
            matched_map = trans_dict['matched_map']
            doc_replace_no_shift(edit.document(), matched_map, target_text)
            doc_replace_no_shift(item.document(), matched_map, target_text)
            edit.updateUndoSteps()
            item.updateUndoSteps()

        for src_dict in self.src_list:
            edit: SourceTextEdit = src_dict['edit']
            # A focused source editor must not add a second, local undo step
            # for this project-wide command.
            replaying = edit.in_redo_undo
            edit.in_redo_undo = True
            try:
                edit.setPlainTextAndKeepUndoStack(src_dict['replace'])
                edit.updateUndoSteps()
            finally:
                edit.in_redo_undo = replaying

    @staticmethod
    def _replace_source(block: TextBlock, change: dict, text) -> None:
        change['ori_keep'] = block.keep_original
        block.text = text
        if block.keep_original and not non_japanese(block.get_text()):
            block.keep_original = False

    def redo(self) -> None:
        # The scene documents already contain the first edit and its Qt undo step.
        if not self._first_redo:
            for trans_dict in self.trans_list:
                trans_dict['edit'].redo()
                trans_dict['item'].redo()
        # A save between undo and redo may have committed a manual source
        # edit. Restore that exact OCR representation on the next undo.
        for src_dict in self.src_list:
            block = src_dict['blk']
            src_dict['ori'] = block.text
            if not self._first_redo:
                src_dict['edit'].redo()
            text = block.text if block.get_text() == src_dict['replace'] else [src_dict['replace']]
            self._replace_source(block, src_dict, text)
        self._first_redo = False

        for trans_dict in self.btrans_list:
            blk: TextBlock = self.proj.pages[trans_dict['pagename']][trans_dict['idx']]
            blk.translation = trans_dict['replace']
            blk.rich_text = trans_dict['replace_html']

        for src_dict in self.bsrc_list:
            blk: TextBlock = self.proj.pages[src_dict['pagename']][src_dict['idx']]
            self._replace_source(blk, src_dict, src_dict['replace'])

    def undo(self) -> None:
        for trans_dict in self.trans_list:
            edit: TransTextEdit = trans_dict['edit']
            item: TextBlkItem = trans_dict['item']
            edit.undo()
            item.undo()

        for src_dict in self.src_list:
            edit: SourceTextEdit = src_dict['edit']
            edit.undo()
            src_dict['blk'].text = src_dict['ori']
            src_dict['blk'].keep_original = src_dict['ori_keep']

        for trans_dict in self.btrans_list:
            blk: TextBlock = self.proj.pages[trans_dict['pagename']][trans_dict['idx']]
            blk.translation = trans_dict['ori']
            blk.rich_text = trans_dict['ori_html']

        for src_dict in self.bsrc_list:
            blk: TextBlock = self.proj.pages[src_dict['pagename']][src_dict['idx']]
            blk.text = src_dict['ori']
            blk.keep_original = src_dict['ori_keep']


class CapitalizeTextItemsCommand(QUndoCommand):
    """Capitalize selected item documents and their paired editors together."""

    def __init__(
        self,
        changes: Sequence[tuple[TextBlkItem, TransTextEdit, str, str]],
    ) -> None:
        super().__init__()
        self.changes = tuple(changes)
        self._first_redo = True

    @classmethod
    def create(
        cls,
        items: Sequence[TextBlkItem],
        edits: Sequence[TransTextEdit],
    ) -> Optional['CapitalizeTextItemsCommand']:
        """Build one command for changed synchronized pairs, or no command."""
        if len(items) != len(edits):
            raise ValueError('items and edits must have the same length')

        changes = []
        for item, edit in zip(items, edits):
            before = item.toPlainText()
            if edit.toPlainText() != before:
                return None
            after = capitalize_sentences(before)
            if after != before:
                changes.append((item, edit, before, after))
        return cls(changes) if changes else None

    @staticmethod
    def _repaint_once(item: TextBlkItem, callback: Callable[[], object]) -> None:
        repaint_on_changed = item.repaint_on_changed
        item.repaint_on_changed = False
        try:
            callback()
        finally:
            item.repaint_on_changed = repaint_on_changed
        item.repaint_background()

    def _apply_first_redo(self) -> None:
        for item, edit, before, after in self.changes:
            item_in_history = item.in_redo_undo
            edit_in_history = edit.in_redo_undo
            item.in_redo_undo = True
            edit.in_redo_undo = True
            try:
                self._repaint_once(
                    item,
                    lambda: _replace_changed_text(
                        item.document(),
                        before,
                        after,
                    ),
                )
                _replace_changed_text(edit.document(), before, after)
            finally:
                item.in_redo_undo = item_in_history
                edit.in_redo_undo = edit_in_history
            item.updateUndoSteps()
            edit.updateUndoSteps()

    def _step_history(self, operation: str) -> None:
        for item, edit, _before, _after in self.changes:
            self._repaint_once(item, getattr(item, operation))
            getattr(edit, operation)()

    def redo(self) -> None:
        if self._first_redo:
            self._first_redo = False
            self._apply_first_redo()
            return
        self._step_history('redo')

    def undo(self) -> None:
        self._step_history('undo')


class MultiPasteCommand(QUndoCommand):
    def __init__(self, text_list: Union[str, List], blkitems: List[TextBlkItem], etrans: List[TransTextEdit]) -> None:
        super().__init__()
        self.op_counter = -1
        self.blkitems = blkitems
        self.etrans = etrans

        if len(blkitems) > 0:
            if isinstance(text_list, str):
                text_list = [text_list] * len(blkitems)

        for blkitem, etran, text in zip(self.blkitems, self.etrans, text_list):
            etran.setPlainTextAndKeepUndoStack(text)
            cursor = QTextCursor(blkitem.document())
            cursor.select(QTextCursor.SelectionType.Document)
            insert_plain_text(cursor, text, vertical=blkitem.fontformat.vertical)

    def redo(self):
        if self.op_counter == 0:
            self.op_counter += 1
            return
        for blkitem, etran in zip(self.blkitems, self.etrans):
            blkitem.redo()
            etran.redo()

    def undo(self):
        for blkitem, etran in zip(self.blkitems, self.etrans):
            blkitem.undo()
            etran.undo()
