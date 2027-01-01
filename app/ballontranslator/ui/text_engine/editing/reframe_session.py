"""Canvas-owned drawing of a new frame for one existing text item."""

from typing import Optional, TYPE_CHECKING

from qtpy.QtCore import QObject, QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QCursor, QPen
from qtpy.QtWidgets import QGraphicsRectItem, QGraphicsSceneMouseEvent

from ..item import TextBlkItem
from ..shape_control import CONTROL_ITEM_DATA_KEY

if TYPE_CHECKING:
    from ...canvas import Canvas

# Frames smaller than this, in page pixels, are taken as a stray click.
MIN_FRAME_SIZE = 4.
# What the 重新框选 button says while waiting for a frame, and after one the text did not fit.
REFRAME_HINT = '在图上拖出新框（Esc 取消）'
REFRAME_TOO_SMALL = '框太小，放不下，请画大一些（Esc 取消）'


class TextItemReframeSession(QObject):
    """Let the user drag out a new frame for one item, then publish it.

    The item is left untouched here: ``drawn`` carries the item and the frame,
    in the coordinates of the item's parent layer, to whoever lays it out.
    A left-button drag draws; Escape or the right button cancels.

    >>> TextItemReframeSession.__name__
    'TextItemReframeSession'
    """

    drawn = Signal(object, QRectF)
    active_changed = Signal(bool)

    def __init__(self, canvas: "Canvas") -> None:
        super().__init__(canvas)
        self.canvas = canvas
        self.item: Optional[TextBlkItem] = None
        self._origin: Optional[QPointF] = None
        self._preview: Optional[QGraphicsRectItem] = None
        self._swallow_button: Optional[Qt.MouseButton] = None
        self._restore_cursor: Optional[QCursor] = None
        self.hint = REFRAME_HINT

    @property
    def active(self) -> bool:
        return self.item is not None

    def start(self, item: TextBlkItem, hint: str = REFRAME_HINT) -> bool:
        canvas = self.canvas
        if (
            self.active
            or not canvas.textEditMode()
            or canvas.creating_textblock
            or canvas.path_reorder_active
            or canvas.text_move_session.active
            or item.scene() is not canvas
        ):
            return False
        if item.isEditing():
            item.endEdit(keep_focus=False)
        canvas.alpha_mask_edit_session.deactivate()
        self.item = item
        self.hint = hint
        preview = QGraphicsRectItem(canvas.textLayer)
        # The item turns about the centre of its frame: show where the turned text will lie.
        preview.setRotation(item.rotation())
        pen = QPen(QColor(30, 147, 229), 1.5, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        preview.setPen(pen)
        preview.setData(CONTROL_ITEM_DATA_KEY, True)
        preview.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        preview.setZValue(200)
        preview.hide()
        self._preview = preview
        viewport = canvas.gv.viewport()
        self._restore_cursor = QCursor(viewport.cursor())
        viewport.setCursor(Qt.CursorShape.CrossCursor)
        self.active_changed.emit(True)
        return True

    def _end(self) -> None:
        self.item = None
        self._origin = None
        if self._preview is not None:
            self._preview.setParentItem(None)
            if self._preview.scene() is not None:
                self._preview.scene().removeItem(self._preview)
            self._preview = None
        if self._restore_cursor is not None:
            self.canvas.gv.viewport().setCursor(self._restore_cursor)
            self._restore_cursor = None
        self.active_changed.emit(False)

    def cancel(self) -> None:
        if self.active:
            self._end()

    def handle_escape(self) -> bool:
        if not self.active:
            return False
        self.cancel()
        return True

    def _page_point(self, event: QGraphicsSceneMouseEvent) -> QPointF:
        return self.canvas.textLayer.mapFromScene(event.scenePos())

    def handle_mouse_press(self, event: QGraphicsSceneMouseEvent) -> bool:
        if not self.active:
            return False
        button = event.button()
        if button == Qt.MouseButton.LeftButton:
            self._origin = self._page_point(event)
            self._show_frame(QRectF(self._origin, self._origin))
            self._preview.show()
        elif button == Qt.MouseButton.RightButton:
            # Keep the release so cancelling cannot also open the context menu.
            self.cancel()
            self._swallow_button = button
        elif button == Qt.MouseButton.MiddleButton:
            # Panning stays available while choosing where to draw.
            return False
        return True

    def handle_mouse_move(self, event: QGraphicsSceneMouseEvent) -> bool:
        if self._origin is None:
            return False
        self._show_frame(QRectF(self._origin, self._page_point(event)).normalized())
        return True

    def _show_frame(self, frame: QRectF) -> None:
        self._preview.setRect(frame)
        self._preview.setTransformOriginPoint(frame.center())

    def handle_mouse_release(self, event: QGraphicsSceneMouseEvent) -> bool:
        if self._swallow_button is not None:
            if event.button() == self._swallow_button:
                self._swallow_button = None
            return True
        if not self.active:
            return False
        if event.button() != Qt.MouseButton.LeftButton or self._origin is None:
            return event.button() != Qt.MouseButton.MiddleButton
        frame = QRectF(self._origin, self._page_point(event)).normalized()
        self._origin = None
        if frame.width() < MIN_FRAME_SIZE or frame.height() < MIN_FRAME_SIZE:
            # A click without a drag: keep waiting for a frame.
            self._preview.hide()
            return True
        item = self.item
        self._end()
        self.drawn.emit(item, frame)
        return True
