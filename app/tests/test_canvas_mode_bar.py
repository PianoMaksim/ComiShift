import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QHBoxLayout, QWidget

from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.drawingpanel import DrawingPanel
from ballontranslator.ui.image_edit import ImageEditMode, PenShape
from ballontranslator.ui.mainwindowbars import CanvasModeBar
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class CanvasModeBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = QWidget()
        self.bar = CanvasModeBar(self.window)
        QHBoxLayout(self.window).addWidget(self.bar)
        self.window.show()
        self.entered = []
        self.bar.textedit_checkchanged.connect(self.on_text)
        self.bar.paintmode_checkchanged.connect(self.on_paint)

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def on_text(self) -> None:
        self.entered.append('text')

    def on_paint(self) -> None:
        self.entered.append('paint')

    def click(self, button) -> None:
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.app.processEvents()

    def test_exactly_one_mode_is_on_and_shows_its_own_options(self) -> None:
        bar = self.bar
        with patch.object(pcfg, 'imgtrans_textedit', False), patch.object(pcfg, 'imgtrans_paintmode', False):
            self.click(bar.texteditChecker)
            self.assertEqual(self.entered, ['text'])
            self.assertTrue(pcfg.imgtrans_textedit)
            self.assertTrue(bar.textblockChecker.isVisible())
            self.assertFalse(bar.editingLayerSlider.isVisible() or bar.originalSlider.isVisible())

            self.click(bar.paintChecker)
            self.assertEqual(self.entered, ['text', 'paint'])
            self.assertFalse(bar.texteditChecker.isChecked())
            self.assertEqual((pcfg.imgtrans_paintmode, pcfg.imgtrans_textedit), (True, False))
            self.assertFalse(bar.textblockChecker.isVisible())
            self.assertTrue(bar.editingLayerSlider.isVisible() and bar.originalSlider.isVisible())

            # Choosing the active mode again (button or T/P shortcut) changes nothing.
            self.click(bar.paintChecker)
            bar.paintChecker.click()
            self.assertTrue(bar.paintChecker.isChecked())
            self.assertEqual(self.entered, ['text', 'paint'])


class DrawToolStripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.old_config = pcfg.drawpanel.copy()
        self.canvas = Canvas()
        project = ProjImgTrans()
        project.img_array = np.full((80, 80, 3), 240, np.uint8)
        project.inpainted_array = project.img_array.copy()
        project.mask_array = np.zeros((80, 80), np.uint8)
        self.canvas.imgtrans_proj = project
        self.panel = DrawingPanel(self.canvas)
        self.panel.module_manager = Mock()
        self.window = QWidget()
        layout = QHBoxLayout(self.window)
        layout.addWidget(self.panel.toolStrip)
        layout.addWidget(self.canvas.gv)
        layout.addWidget(self.panel)
        self.window.show()
        self.canvas.updateCanvas()
        self.canvas.setPaintMode(True)
        self.panel.setCurrentToolByName('hand')
        self.app.processEvents()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        self.canvas.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        pcfg.drawpanel = self.old_config

    def checked(self) -> str:
        return self.panel.toolStrip.group.checkedButton().property('tool')

    def click(self, key: str) -> None:
        QTest.mouseClick(self.panel.toolStrip.buttons[key], Qt.MouseButton.LeftButton)
        self.app.processEvents()

    def test_strip_selects_tools_and_follows_the_panel(self) -> None:
        panel = self.panel
        self.assertEqual(self.checked(), 'hand')

        self.click('wand')
        self.assertIs(panel.currentTool, panel.inpaintTool)
        self.assertTrue(panel.inpaintConfigPanel.is_magic_wand())
        self.assertEqual(self.canvas.image_edit_mode, ImageEditMode.InpaintTool)
        self.assertEqual(self.checked(), 'wand')

        # 修复画笔 leaves the wand for the round brush.
        self.click('inpaint')
        self.assertIs(panel.currentTool, panel.inpaintTool)
        self.assertEqual(panel.inpaintConfigPanel.shape, PenShape.Circle)
        self.assertEqual(self.checked(), 'inpaint')

        self.click('pen')
        self.assertIs(panel.currentTool, panel.penTool)
        self.assertEqual(self.checked(), 'pen')

        # Shortcuts and the panel's own tool type move the strip too.
        panel.setCurrentToolByName('rect')
        self.assertEqual(self.checked(), 'rect')
        panel.setCurrentToolByName('inpaint')
        panel.inpaintConfigPanel.shapeCombobox.setCurrentIndex(PenShape.MagicWand)
        self.assertEqual(self.checked(), 'wand')

    def test_shortcut_keys_show_on_the_strip(self) -> None:
        self.panel.setShortcutTip('inpaint', 'J')
        self.assertEqual(self.panel.toolStrip.buttons['inpaint'].text(), '修复画笔  J')
        self.assertEqual(self.panel.toolStrip.buttons['wand'].text(), '魔棒')


if __name__ == '__main__':
    unittest.main()
