"""Exercise the portable editor's local controls without loading models."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QApplication, QLabel, QMainWindow

from ballontranslator.ui.llm_modality import LLM_MODALITY_TEXT
from ballontranslator.ui.module_tool_button import ModuleSelectionWidget
from ballontranslator.ui.spellcheck import SpellCheckManager
from ballontranslator.utils.config import ProgramConfig, pcfg
from ballontranslator.utils.portable_models import MODEL_CHOICES, PORTABLE_MODULES, QWEN_PROFILE


class PortableOfflineUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        mode = patch.dict(os.environ, {'BT_PORTABLE_EDITOR': '1'})
        mode.start()
        self.addCleanup(mode.stop)

    def tearDown(self) -> None:
        self.doCleanups()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_word_and_region_merge_actions_only_exist_in_full_editor(self) -> None:
        from ballontranslator.ui.mainwindowbars import QAction, LeftBar, TitleBar

        for portable in (True, False):
            with self.subTest(portable=portable), patch.dict(os.environ, {
                'BT_PORTABLE_EDITOR': '1' if portable else '0',
                'BT_CHAPTER_GLOSSARY': '0', 'BT_STAGE_PAGES': '',
            }):
                window = QMainWindow()
                self.addCleanup(window.deleteLater)
                left, title = LeftBar(window), TitleBar(window)
                files = {action.text(): action for action in left.openBtn.menu().actions()}
                tools = {action.text(): action for action in title.toolsToolBtn.menu().actions()}
                for label in ('Export as Doc', 'Import from Doc'):
                    self.assertEqual(left.tr(label) in files, not portable)
                self.assertEqual('区域合并工具' in tools, not portable)
                shortcuts = [action.shortcut() for action in window.findChildren(QAction)]
                self.assertEqual(QKeySequence('Ctrl+Shift+M') in shortcuts, not portable)

                self.assertEqual(files[left.tr('Save Project')].shortcut(),
                                 QKeySequence(QKeySequence.StandardKey.Save))
                for label in ('Export source text as TXT', 'Export translation as TXT',
                              'Export source text as markdown', 'Export translation as markdown',
                              'Import translation from TXT/markdown'):
                    self.assertTrue(files[left.tr(label)].isEnabled(), label)
                for label in ('Photoshop Bridge', 'Path Reorder', 'Font Exclusion'):
                    self.assertTrue(tools[title.tr(label)].isEnabled(), label)

    def test_portable_starts_compact_without_replacing_saved_panel_choices(self) -> None:
        cfg, discarded = ProgramConfig._decode(b'{"expand_llm_compact_memory":true,"expand_ttransform_panel":true}')
        self.assertFalse(discarded)
        self.assertTrue(cfg.expand_llm_compact_memory)
        self.assertTrue(cfg.expand_ttransform_panel)
        self.assertFalse(cfg.expand_llm_page_summary)
        self.assertFalse(cfg.expand_tadvanced_panel)
        self.assertTrue(cfg.expand_teffect_panel)
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='', BT_CHAPTER_GLOSSARY='', BT_STAGE_PAGES=''):
            self.assertTrue(ProgramConfig().expand_tadvanced_panel)

    def test_settings_hide_online_actions_and_keep_local_controls(self) -> None:
        from ballontranslator.ui import configpanel

        with tempfile.TemporaryDirectory() as tmp, patch.object(configpanel, 'PROGRAM_PATH', tmp), \
                patch.object(configpanel, 'pcfg', ProgramConfig()), \
                patch.object(SpellCheckManager, 'is_available', return_value=False):
            configpanel.pcfg.spellcheck_repo_dicts = 'saved.json'
            panel = configpanel.ConfigPanel()
            self.addCleanup(panel.deleteLater)
            panel.setupConfig()
            for section in ('llm_profile', 'codex', 'spellcheck'):
                self.assertNotIn(section, panel.configTable.section_items)
                self.assertNotIn(section, panel.configContent.section_index)
            for name in ('check_update_btn', 'check_update_on_startup_checker',
                         'package_auto_install_checker', 'reinstall_torch_btn',
                         'huggingface_mirror_combobox', 'pypi_mirror_combobox'):
                self.assertFalse(hasattr(panel, name), name)
            self.assertTrue(panel.prepare_modules_btn.isEnabled())
            self.assertTrue(panel.unload_model_btn.isEnabled())
            if panel.font_backend_combobox is not None:
                panel.on_font_backend_changed(1)
                self.assertIsInstance(panel.font_backend_restart_button, QLabel)
                self.assertFalse(panel.font_backend_restart_button.isHidden())
            self.assertEqual(configpanel.pcfg.spellcheck_repo_dicts, 'saved.json')

    def test_local_spellchecker_still_offers_installed_dictionaries(self) -> None:
        from ballontranslator.ui import configpanel

        with tempfile.TemporaryDirectory() as tmp, patch.object(configpanel, 'PROGRAM_PATH', tmp), \
                patch.object(configpanel, 'pcfg', ProgramConfig()), \
                patch.object(SpellCheckManager, 'is_available', return_value=True):
            panel = configpanel.ConfigPanel()
            self.addCleanup(panel.deleteLater)
            panel.setupConfig()
            self.assertIn('spellcheck', panel.configTable.section_items)
            self.assertIn('spellcheck', panel.configContent.section_index)
            self.assertTrue(panel.spellcheck_checker.isEnabled())
            self.assertTrue(panel.repo_dicts_block.isHidden())
            # A dictionary already present is still usable without downloading.
            filename = next(iter(panel.dictionary_urls.values())).split('/')[-1]
            dictionary = Path(tmp, 'data', 'dictionaries', filename)
            dictionary.parent.mkdir(parents=True)
            dictionary.touch()
            panel.setupConfig()
            self.assertEqual(panel.repo_dicts_list.count(), 1)
            self.assertFalse(panel.repo_dicts_block.isHidden())

    def test_local_model_error_reaches_affected_page(self) -> None:
        from ballontranslator.ui import module_manager

        error = module_manager.LLMUserActionRequiredError('Local model unavailable')
        with patch.object(module_manager, '_create_page_error_dialog') as report:
            module_manager._show_llm_user_action_required_dialog(error, '无法继续', 'Test', '02.png')
        self.assertIs(report.call_args.args[0], error)
        self.assertEqual(report.call_args.args[3], '02.png')

    def test_image_card_keeps_local_files_without_generation_controls(self) -> None:
        from ballontranslator.ui.text_engine.effects.cards import ImageEffectCard
        card = ImageEffectCard(0)
        self.addCleanup(card.deleteLater)
        card.show()
        self.assertTrue(card.image_button.isVisible())
        self.assertFalse(hasattr(card, 'generate_button'))

    def test_missing_spellchecker_cannot_start_installation(self) -> None:
        with patch('qtpy.QtWidgets.QMessageBox.question', side_effect=AssertionError):
            self.assertFalse(SpellCheckManager.get_instance().install_pyspellchecker(None))

    def test_bottom_menu_selects_all_local_models_without_cloud_profiles(self) -> None:
        with patch.object(pcfg, 'module', ProgramConfig().module):
            pcfg.module.translator_llm_id = 'openai'
            widget = ModuleSelectionWidget('Translator', 'text.svg', LLM_MODALITY_TEXT)
            self.addCleanup(widget.deleteLater)
            widget.selector.addItems(list(PORTABLE_MODULES['translator']))
            widget.menu.rebuildMenu()
            actions = {action.data(): action for action in widget.menu.actions()}
            self.assertEqual(list(actions), list(MODEL_CHOICES))
            self.assertEqual(widget.selector.currentText(), 'LocalSakura')
            for key in ('LocalSakura', 'LocalGalTransl', 'LLMTranslator'):
                actions[key].trigger()
                self.assertEqual(widget.selector.currentText(), key)
                self.assertIn(widget.menu.selectedText(), MODEL_CHOICES[key])
            self.assertEqual(pcfg.module.translator_llm_id, QWEN_PROFILE)
