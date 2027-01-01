"""The open page's original image beside the editor canvas, for comparing while editing."""

from typing import Optional

import numpy as np
from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QHideEvent, QPainter, QPixmap, QResizeEvent, QShowEvent, QWheelEvent
from qtpy.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QLabel, QVBoxLayout, QWidget

from .canvas import Canvas
from .custom_widget import Widget
from .misc import ndarray2pixmap


class ReferenceView(QGraphicsView):
    """The view of the original page. Ctrl with the wheel asks for a zoom step instead of scrolling."""

    # True asks to zoom in, False to zoom out.
    zoom_step = Signal(bool)
    resized = Signal()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.zoom_step.emit(event.angleDelta().y() > 0)
            return
        super().wheelEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.resized.emit()


class ReferencePane(Widget):
    """Shows the open page's original image at the canvas's zoom and place.

    The canvas leads: its zoom, scrolling and page changes show here at once.
    Scrolling or dragging the original moves the canvas the same way, so both
    always show the same part of the page. While hidden the pane holds no image.

    >>> ReferencePane.__name__
    'ReferencePane'
    """

    def __init__(self, canvas: Canvas, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName('ReferencePane')
        self.canvas = canvas
        # The page image on show; pages are told apart by their array.
        self.shown: Optional[np.ndarray] = None
        # One side is being moved to match the other: its own scrolling must not move the other back.
        self.moving = False

        self.scene = QGraphicsScene(self)
        self.page = QGraphicsPixmapItem()
        self.page.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene.addItem(self.page)
        self.view = ReferenceView(self.scene, self)
        self.view.setObjectName('ReferenceView')
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        for policy in (self.view.setHorizontalScrollBarPolicy, self.view.setVerticalScrollBarPolicy):
            policy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.caption = QLabel('原图', self.view)
        self.caption.setObjectName('ReferenceCaption')
        self.caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.caption.move(8, 8)
        self.setMinimumWidth(120)
        self.setToolTip('这一页的原图，和右边的画布一起缩放、移动。在这里滚动或拖动，画布也跟着走。')

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)

        gv = canvas.gv
        for bar in (gv.horizontalScrollBar(), gv.verticalScrollBar()):
            bar.valueChanged.connect(self.follow_canvas)
            bar.rangeChanged.connect(self.follow_canvas)
        gv.view_resized.connect(self.follow_canvas)
        canvas.scalefactor_changed.connect(self.follow_canvas)
        canvas.sceneRectChanged.connect(self.follow_canvas)
        canvas.image_layers_updated.connect(self.show_page)
        for bar in (self.view.horizontalScrollBar(), self.view.verticalScrollBar()):
            bar.valueChanged.connect(self.lead_canvas)
        self.view.resized.connect(self.follow_canvas)
        self.view.zoom_step.connect(self.on_zoom_step)

    def show_page(self) -> None:
        """Show the open page's original; a page already on show is left alone."""
        project = self.canvas.imgtrans_proj
        image = project.img_array if self.isVisible() and project is not None and project.img_valid else None
        if image is not self.shown:
            self.shown = image
            self.page.setPixmap(QPixmap() if image is None else ndarray2pixmap(image))
        self.follow_canvas()

    def follow_canvas(self, *_: object) -> None:
        """Take the canvas's zoom and show the part of the page that is in the middle of the canvas."""
        if self.moving or self.shown is None:
            return
        self.moving = True
        try:
            self.page.setScale(self.canvas.scale_factor)
            # The canvas's own scene size, so that both views scroll over the same range.
            if self.scene.sceneRect() != self.canvas.sceneRect():
                self.scene.setSceneRect(self.canvas.sceneRect())
            gv = self.canvas.gv
            self.view.centerOn(gv.mapToScene(gv.viewport().rect().center()))
        finally:
            self.moving = False

    def lead_canvas(self, *_: object) -> None:
        """Move only the axis the user scrolled; unequal views clamp their centres differently."""
        if self.moving or self.shown is None:
            return
        self.moving = True
        try:
            gv = self.canvas.gv
            position = self.view.mapToScene(self.view.viewport().rect().center())
            delta = gv.mapFromScene(position) - gv.viewport().rect().center()
            if self.sender() is self.view.horizontalScrollBar():
                bar = gv.horizontalScrollBar()
                bar.setValue(bar.value() + (-delta.x() if gv.isRightToLeft() else delta.x()))
            else:
                bar = gv.verticalScrollBar()
                bar.setValue(bar.value() + delta.y())
        finally:
            self.moving = False

    def on_zoom_step(self, zoom_in: bool) -> None:
        if zoom_in:
            self.canvas.scaleUp()
        else:
            self.canvas.scaleDown()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.show_page()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        self.show_page()
