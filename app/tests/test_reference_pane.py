import os
import unittest
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QWheelEvent
from qtpy.QtWidgets import QApplication, QGraphicsView, QHBoxLayout, QWidget

from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.reference_pane import ReferencePane
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


def open_page(canvas: Canvas, width: int, height: int) -> None:
    """Put a blank page of this size on the canvas, as a page change does."""
    project = canvas.imgtrans_proj
    project.img_array = np.full((height, width, 3), 240, np.uint8)
    project.inpainted_array = project.img_array.copy()
    project.mask_array = np.zeros((height, width), np.uint8)
    canvas.updateCanvas()


def middle(view: QGraphicsView) -> QPointF:
    """The scene point in the middle of a view."""
    return view.mapToScene(view.viewport().rect().center())


class ReferencePaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.canvas = Canvas()
        self.canvas.imgtrans_proj = ProjImgTrans()
        self.pane = ReferencePane(self.canvas)
        self.window = QWidget()
        layout = QHBoxLayout(self.window)
        layout.addWidget(self.pane)
        layout.addWidget(self.canvas.gv)
        # Equal views, so that both can show the same part of the page right up to its edges.
        for view in (self.pane, self.canvas.gv):
            view.setFixedSize(300, 300)
        self.window.show()
        open_page(self.canvas, 400, 600)
        self.app.processEvents()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        self.canvas.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def assert_same_place(self) -> None:
        canvas, original = middle(self.canvas.gv), middle(self.pane.view)
        self.assertAlmostEqual(canvas.x(), original.x(), delta=1.5)
        self.assertAlmostEqual(canvas.y(), original.y(), delta=1.5)

    def wheel(self, delta: int, modifiers: Qt.KeyboardModifier) -> None:
        port = self.pane.view.viewport()
        spot = QPointF(port.rect().center())
        QApplication.sendEvent(port, QWheelEvent(
            spot, QPointF(port.mapToGlobal(spot.toPoint())), QPoint(0, 0), QPoint(0, delta),
            Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False))
        self.app.processEvents()

    def test_original_shows_at_the_canvas_zoom_and_place_and_moves_it_in_turn(self) -> None:
        pane, canvas = self.pane, self.canvas
        picture = pane.page.pixmap()
        self.assertEqual((picture.width(), picture.height()), (400, 600))
        self.assertEqual(pane.page.scale(), canvas.scale_factor)

        canvas.scaleImage(2)
        self.assertEqual(pane.page.scale(), 2)
        self.assertEqual(pane.scene.sceneRect(), canvas.sceneRect())
        across, down = canvas.gv.horizontalScrollBar(), canvas.gv.verticalScrollBar()
        across.setValue(across.maximum())
        down.setValue(down.maximum() // 2)
        self.assertGreater(down.value(), 0)
        self.assert_same_place()

        # Scrolling the original takes the canvas along.
        pane.view.verticalScrollBar().setValue(0)
        pane.view.horizontalScrollBar().setValue(0)
        self.assertEqual((across.value(), down.value()), (0, 0))
        self.assert_same_place()

    def test_wheel_over_the_original_scrolls_and_with_ctrl_zooms_both(self) -> None:
        self.canvas.scaleImage(2)
        self.canvas.gv.verticalScrollBar().setValue(400)
        self.wheel(120, Qt.KeyboardModifier.NoModifier)
        self.assertLess(self.canvas.gv.verticalScrollBar().value(), 400)
        self.assert_same_place()

        self.wheel(120, Qt.KeyboardModifier.ControlModifier)
        self.assertGreater(self.canvas.scale_factor, 2)
        self.assertEqual(self.pane.page.scale(), self.canvas.scale_factor)
        self.wheel(-120, Qt.KeyboardModifier.ControlModifier)
        self.wheel(-120, Qt.KeyboardModifier.ControlModifier)
        self.assertLess(self.canvas.scale_factor, 2)
        self.assertEqual(self.pane.page.scale(), self.canvas.scale_factor)

    def test_unequal_views_scroll_only_the_axis_the_user_moves(self) -> None:
        self.pane.setFixedSize(620, 460)
        self.canvas.gv.setFixedSize(260, 280)
        open_page(self.canvas, 1000, 1200)
        self.canvas.scaleImage(2)
        self.app.processEvents()
        gv, view = self.canvas.gv, self.pane.view
        x, y = gv.horizontalScrollBar(), gv.verticalScrollBar()

        # At the left edge the wider original cannot centre on the canvas centre.
        x.setValue(x.minimum())
        y.setValue(y.maximum() // 2)
        before = (x.value(), y.value())
        self.wheel(-120, Qt.KeyboardModifier.NoModifier)
        self.assertGreater(y.value(), before[1])
        self.assertEqual(x.value(), before[0])
        self.assertAlmostEqual(middle(gv).y(), middle(view).y(), delta=1)

        # Horizontal scrolling has the same boundary at the top of a taller original.
        y.setValue(y.minimum())
        x.setValue(x.maximum() // 2)
        before = (x.value(), y.value())
        view.horizontalScrollBar().setValue(view.horizontalScrollBar().value() + 40)
        self.assertGreater(x.value(), before[0])
        self.assertEqual(y.value(), before[1])
        self.assertAlmostEqual(middle(gv).x(), middle(view).x(), delta=1)

    def test_picture_changes_with_the_page_only(self) -> None:
        shown = self.pane.page.pixmap().cacheKey()
        # Inpainting and the opacity sliders refresh the canvas layers of the same page.
        self.canvas.updateLayers()
        self.assertEqual(self.pane.page.pixmap().cacheKey(), shown)

        open_page(self.canvas, 500, 300)
        picture = self.pane.page.pixmap()
        self.assertEqual((picture.width(), picture.height()), (500, 300))
        self.assertEqual(self.pane.scene.sceneRect(), self.canvas.sceneRect())

    def test_entry_fits_the_whole_page_in_both_visible_views(self) -> None:
        self.canvas.gv.setFixedSize(570, 440)
        self.pane.setFixedSize(320, 520)
        host = SimpleNamespace(canvas=self.canvas, imgtrans_proj=self.canvas.imgtrans_proj,
                               referencePane=self.pane)
        for width, height in ((450, 1100), (1100, 450), (200, 200)):
            with self.subTest(page=(width, height)):
                open_page(self.canvas, width, height)
                self.app.processEvents()
                MainWindow.fit_start_zoom(host)
                scale = self.canvas.scale_factor
                self.assertEqual(self.pane.page.scale(), scale)
                self.assertLessEqual(scale, .72)
                for view in (self.canvas.gv, self.pane.view):
                    self.assertLessEqual((width + 1) * scale, view.viewport().width() * .9)
                    self.assertLessEqual((height + 1) * scale, view.viewport().height() * .9)
                if width == height:
                    self.assertAlmostEqual(scale, .72)

        # Tall strips stay readable and use vertical scrolling, including exactly 3:1.
        open_page(self.canvas, 450, 1350)
        MainWindow.fit_start_zoom(host)
        self.assertGreater(self.canvas.scale_factor, .6)
        self.assertLessEqual(451 * self.canvas.scale_factor, self.pane.view.viewport().width() * .9)
        self.assertGreater(self.canvas.sceneRect().height(), self.canvas.gv.viewport().height())

        # Hiding a narrow reference gives a wide page the full canvas on the next visit.
        open_page(self.canvas, 1100, 450)
        MainWindow.fit_start_zoom(host)
        paired_scale = self.canvas.scale_factor
        self.pane.hide()
        self.app.processEvents()
        MainWindow.fit_start_zoom(host)
        self.assertGreater(self.canvas.scale_factor, paired_scale)
        self.canvas.scaleImage(1.5)
        manual_scale = self.canvas.scale_factor
        open_page(self.canvas, 450, 1100)
        self.assertEqual(self.canvas.scale_factor, manual_scale)

    def test_hidden_pane_holds_no_image_and_catches_up_when_shown(self) -> None:
        pane, canvas = self.pane, self.canvas
        pane.hide()
        self.assertIsNone(pane.shown)
        self.assertTrue(pane.page.pixmap().isNull())
        canvas.scaleImage(2)
        open_page(canvas, 500, 300)
        canvas.gv.verticalScrollBar().setValue(canvas.gv.verticalScrollBar().maximum())
        self.assertTrue(pane.page.pixmap().isNull())

        pane.show()
        self.app.processEvents()
        self.assertEqual(pane.page.pixmap().width(), 500)
        self.assertEqual(pane.page.scale(), 2)
        self.assert_same_place()


class StartScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def note_scale(self) -> None:
        self.told.append(self.canvas.scale_factor)

    def test_page_opened_before_the_view_shows_takes_the_start_zoom(self) -> None:
        self.canvas = canvas = Canvas()
        self.addCleanup(canvas.deleteLater)
        canvas.imgtrans_proj = ProjImgTrans()
        self.told = []
        canvas.scalefactor_changed.connect(self.note_scale)
        canvas.set_start_scale(.8)
        self.assertEqual(self.told, [.8])

        self.assertFalse(canvas.gv.isVisible())
        open_page(canvas, 400, 600)
        self.assertEqual(canvas.scale_factor, .8)
        # The scene is the page at 80%, within the pixel its outline adds.
        self.assertAlmostEqual(canvas.sceneRect().width(), 400 * .8, delta=1)
        self.assertAlmostEqual(canvas.sceneRect().height(), 600 * .8, delta=1)


if __name__ == '__main__':
    unittest.main()
