import copy
import gc
import os
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QWidget

from ballontranslator.modules import (
    GET_VALID_INPAINTERS, GET_VALID_OCR, GET_VALID_TEXTDETECTORS,
    GET_VALID_TRANSLATORS,
)
from ballontranslator.ui.llm_modality import (
    LLM_MODALITY_IMAGE, LLM_MODALITY_TEXT, LLM_MODALITY_VISION,
)
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.module_manager import ModuleManager
from ballontranslator.ui.module_parse_widgets import ModuleParamDialog
from ballontranslator.ui.module_tool_button import ModuleSelectionWidget
from ballontranslator.ui.run_pipeline_dialog import RunPipelineDialog
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class SelectionWindow(QWidget):
    """Exercise the real window routing without starting inference workers."""

    on_run_module_selected = MainWindow.on_run_module_selected
    on_module_selection_changed = MainWindow.on_module_selection_changed
    setTranslatorSelectionFromMetadata = MainWindow.setTranslatorSelectionFromMetadata
    on_trans_src_changed = MainWindow.on_trans_src_changed
    on_trans_tgt_changed = MainWindow.on_trans_tgt_changed

    def __init__(self) -> None:
        super().__init__()
        MainWindow.validateModuleSelections(self)
        self.imgtrans_proj = ProjImgTrans()
        self.module_manager = ModuleManager(self.imgtrans_proj, self)
        self.module_manager.translate_thread = SimpleNamespace(translator=None)
        self.drawingPanel = SimpleNamespace(setInpainter=Mock())
        self.show_module_param_dialog = Mock()
        self.bottomBar = SimpleNamespace()
        for attr, role, modality, options, setter in (
            ('textdet_selector', 'textdetector', '', GET_VALID_TEXTDETECTORS(), self.module_manager.selectTextDetector),
            ('ocr_selector', 'ocr', LLM_MODALITY_VISION, GET_VALID_OCR(), self.module_manager.selectOCR),
            ('trans_selector', 'translator', LLM_MODALITY_TEXT, GET_VALID_TRANSLATORS(), self.module_manager.selectTranslator),
            ('inpaint_selector', 'inpainter', LLM_MODALITY_IMAGE, GET_VALID_INPAINTERS(), self.module_manager.selectInpainter),
        ):
            widget = ModuleSelectionWidget(role, 'text.svg', modality, parent=self)
            widget.selector.addItems(options)
            widget.setSelectedValue(getattr(pcfg.module, role))
            widget.selector.currentTextChanged.connect(setter)
            setattr(self.bottomBar, attr, widget)
        self.module_manager.module_selection_changed.connect(self.on_module_selection_changed)


class ModuleSelectionMenuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.saved = copy.deepcopy(pcfg.module.__dict__)
        self.enterContext(patch.object(pcfg.drawpanel, 'inpainter', pcfg.drawpanel.inpainter))
        pcfg.module.translator = next(name for name in GET_VALID_TRANSLATORS() if name != 'LLMTranslator')
        self.window = SelectionWindow()
        self.save_patch = patch('ballontranslator.ui.run_pipeline_dialog.save_config')
        self.save_patch.start()

    def tearDown(self) -> None:
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        gc.collect()
        pcfg.module.__dict__.update(self.saved)
        self.save_patch.stop()

    def test_run_and_bottom_bar_share_local_module_selection(self) -> None:
        def interact(dialog: RunPipelineDialog) -> int:
            for role, bottom_name, first, second in (
                ('translator', 'trans_selector', 'LocalSakura', 'LocalGalTransl'),
                ('inpainter', 'inpaint_selector', 'opencv-tela', 'lama_large_512px'),
            ):
                with self.subTest(role=role):
                    activator = next(a for a in dialog.module_activators if a.module_type == role)
                    bottom = getattr(self.window.bottomBar, bottom_name)
                    bottom.selector.setCurrentText(second)
                    activator.menu.rebuildMenu()
                    next(a for a in activator.menu.actions() if a.data() == first).trigger()
                    self.assertEqual(getattr(pcfg.module, role), first)
                    self.assertEqual(bottom.selector.currentText(), first)
                    self.assertEqual(bottom.tool_btn.text().strip(), activator.selector.text())
                    bottom.selector.setCurrentText(second)
                    self.assertEqual(activator.module_combo.currentText(), second)
            return 0

        with patch.object(RunPipelineDialog, 'exec_', interact):
            MainWindow.run_imgtrans(self.window)

    def test_koharu_display_name_preserves_selection_key(self) -> None:
        bottom = self.window.bottomBar.textdet_selector
        bottom.menu.rebuildMenu()
        action = next(a for a in bottom.menu.actions() if a.data() == 'koharu')
        self.assertEqual(action.text().split('\t')[0], 'Koharu Layout HighRes')
        action.trigger()
        self.assertEqual(pcfg.module.textdetector, 'koharu')
        self.assertEqual(bottom.selector.currentText(), 'koharu')
        self.assertEqual(bottom.tool_btn.text().strip(), 'Koharu Layout HighRes')

        run_dialog = RunPipelineDialog(self.window)
        params_dialog = ModuleParamDialog('textdetector', 'koharu', {}, False)
        try:
            activator = next(a for a in run_dialog.module_activators if a.module_type == 'textdetector')
            self.assertEqual(activator.module_combo.currentText(), 'koharu')
            self.assertEqual(activator.selector.text(), 'Koharu Layout HighRes')
            self.assertEqual(params_dialog.module_key, 'koharu')
            self.assertEqual(params_dialog.windowTitle(), 'Koharu Layout HighRes')
        finally:
            run_dialog.deleteLater()
            params_dialog.deleteLater()

    def test_languages_remain_bottom_bar_only(self) -> None:
        dialog = RunPipelineDialog(self.window)
        for activator in dialog.module_activators:
            activator.menu.rebuildMenu()
            titles = [action.menu().title() for action in activator.menu.actions() if action.menu() is not None]
            self.assertEqual(titles, [])
        bottom = self.window.bottomBar.trans_selector
        bottom.src_selector.addItem('Japanese')
        bottom.tgt_selector.addItem('English')
        bottom.menu.aboutToShow.emit()
        titles = [action.menu().title() for action in bottom.menu.actions() if action.menu() is not None]
        self.assertIn('Source - Japanese', titles)
        self.assertIn('Target - English', titles)
        dialog.deleteLater()

    def test_inactive_selector_first_click_activates_without_opening_menu(self) -> None:
        dialog = RunPipelineDialog(self.window)
        activator = dialog.module_activators[0]
        activator.button.setChecked(False)
        dialog.show()
        self.app.processEvents()
        QTest.mouseClick(activator.selector, Qt.MouseButton.LeftButton)
        self.assertTrue(activator.button.isChecked())
        self.assertFalse(activator.menu.isVisible())
        dialog.close()
        dialog.deleteLater()

    def test_rebuilding_releases_old_submenus_and_dialog_connections(self) -> None:
        dialog = RunPipelineDialog(self.window)
        self.window.module_manager.module_selection_changed.connect(dialog.setModuleSelection)
        menu = self.window.bottomBar.trans_selector.menu
        menu.aboutToShow.emit()
        old_menu = next(action.menu() for action in menu.actions() if action.menu() is not None)
        old_ref = weakref.ref(old_menu)
        menu.aboutToShow.emit()
        del old_menu
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()
        self.assertIsNone(old_ref())
        dialog_ref = weakref.ref(dialog)
        dialog.deleteLater()
        del dialog
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()
        self.assertIsNone(dialog_ref())
        self.window.module_manager.module_selection_changed.emit('translator', 'LocalSakura')


if __name__ == '__main__':
    unittest.main()
