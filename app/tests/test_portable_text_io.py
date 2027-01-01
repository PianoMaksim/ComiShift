"""Portable text exchange, including edits not yet serialized and image delivery."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
sys.path.insert(0, str(TOOLS))
os.environ.setdefault('BT_PORTABLE_TOOLS', str(TOOLS))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
from qtpy.QtCore import QUrl
from qtpy.QtWidgets import QApplication, QFileDialog

import launch
import name_recovery
from ballontranslator.ui import mainwindow as mw, portable_text_io as text_io
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class PortableTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = folder = Path(tmp.name)
        for page in ('1.png', '2.png'):
            Image.new('RGB', (16, 16), 'white').save(folder / page)
        self.project = project = ProjImgTrans(str(folder))
        project.current_img = '1.png'
        for page in project.pages:
            project.pages[page] = [TextBlock([0, 0, 14, 14], translation='旧', text=['原文'])]
            project._image_info[page]['finish_code'] = 15
        project.save()
        self.file = Path(project.proj_path)
        self.previous = self.file.read_bytes()
        self.record = folder / name_recovery.FILE
        self.input = folder / 'external.md'
        self.input.write_text('### 1.png\n1. 新\n### 2.png\n1. 无效\n2. 多出', 'utf8')
        self.chapter = Mock()
        self.chapter.editing_folder.return_value = folder
        self.chapter.blocked.return_value = self.chapter.unavailable.return_value = False
        self.window = window = NS(imgtrans_proj=project, portable_chapter=self.chapter, canvas=Mock(),
                                  global_search_widget=Mock(), st_manager=Mock(), parent=lambda: None, tr=str)
        window.global_search_widget.replace_thread.isRunning.return_value = False
        window.canvas.text_change_unsaved.return_value = False
        window.canvas.text_undo_stack.count.return_value = 0
        env = patch.dict(os.environ, BT_PORTABLE_EDITOR='1')
        env.start()
        self.addCleanup(env.stop)

    def run_import(self, decision: object = True) -> Mock:
        with patch.object(text_io, '_confirm', return_value=decision, side_effect=decision if callable(decision) else None) as confirm:
            text_io.import_translations(self.window, str(self.input), 'zh')
            return confirm

    def test_export_both_formats_and_languages_syncs_before_dump(self) -> None:
        self.window.on_req_update_pagetext = lambda: mw.MainWindow.on_req_update_pagetext(self.window)
        block = self.project.pages['1.png'][0]
        with patch.object(mw, 'create_info_dialog'), patch.object(mw, 'create_error_dialog') as error:
            for target in ('translation', 'source'):
                for suffix in ('.txt', '.md'):
                    block.translation = '旧'
                    block.text = ['原文']
                    self.window.st_manager.snapshot_blocks.return_value = [
                        TextBlock(translation='未保存译文', text=['未保存日文'])
                    ]
                    self.window.canvas.text_change_unsaved.return_value = True
                    mw.MainWindow.on_export_txt(self.window, target, suffix)
                    error.assert_not_called()
                    self.assertEqual((block.translation, block.get_text()), ('旧', '原文'))
                    self.window.st_manager.updateTextBlkList.assert_not_called()
                    path = Path(self.project.dump_txt_path(target, suffix))
                    self.assertIn('未保存译文' if target == 'translation' else '未保存日文', path.read_text('utf8'))
        self.assertEqual(self.file.read_bytes(), self.previous)

    def test_menu_cancel_sees_unsaved_text_and_invalid_page_and_keeps_history(self) -> None:
        self.window.canvas.text_change_unsaved.return_value = True
        self.window.st_manager.textblk_item_list = [NS(toPlainText=lambda: '未保存')]
        url = QUrl.fromLocalFile(str(self.input))
        with patch.object(QFileDialog, 'getOpenFileUrl', return_value=(url, '')), \
                patch.object(text_io, '_confirm', return_value=False) as confirm, patch.object(mw, 'create_error_dialog') as error:
            mw.MainWindow.on_import_trans_txt(self.window)
            error.assert_not_called()
        _, before, changes, issues = confirm.call_args.args
        self.assertEqual(before['1.png'], ['未保存'])
        self.assertEqual(changes, {'1.png': ['新']})
        self.assertIn('2.png', issues[0])
        self.chapter.save_before_switch.assert_not_called()
        self.window.st_manager.updateSceneTextitems.assert_not_called()
        self.window.canvas.clear_undostack.assert_not_called()
        self.assertEqual(self.project.pages['1.png'][0].translation, '旧')
        self.assertEqual(self.previous, self.file.read_bytes())
        self.assertFalse(self.record.exists())

    def test_accept_commits_only_complete_pages_and_preserves_notes_and_styles(self) -> None:
        block = self.project.pages['1.png'][0]
        block.rich_text = '<html><body><p><b>旧</b></p></body></html>'
        self.project.save()
        saved = self.file.read_bytes()
        notes = {'2.png': [{'box': 1, 'ja': '名', 'zh': '旧', 'stamp': '123'}]}
        self.record.write_text(json.dumps({'pages': ['2.png'], 'notes': notes}), 'utf8')
        self.run_import()
        self.window.st_manager.updateSceneTextitems.assert_called_once()
        self.assertEqual(Path(str(self.file) + '.backup').read_bytes(), saved)
        state = json.loads(self.record.read_bytes())
        self.assertEqual(state, {'pages': ['1.png', '2.png'], 'notes': notes})
        old, now = json.loads(saved), json.loads(self.file.read_bytes())
        for key in ('pages', 'image_info'):
            self.assertEqual(now[key]['2.png'], old[key]['2.png'])
        self.assertEqual(now['pages']['1.png'][0]['translation'], '新')
        self.assertIn('<b>新</b>', now['pages']['1.png'][0]['rich_text'])
        self.assertEqual(now['image_info']['1.png']['translation_target'], 'zh')
        self.assertEqual(self.project.pages['1.png'][0].translation, '新')

    def test_skipped_current_page_keeps_local_undo_and_no_premature_render(self) -> None:
        self.input.write_text('### 1.png\n1. \n### 2.png\n1. 新\n第二行', 'utf8')
        self.project._image_info['2.png']['finish_code'] = 3
        self.project.pages['2.png'][0].rich_text = '<html><body>旧</body></html>'
        self.run_import()
        self.window.canvas.clear_text_stack.assert_not_called()
        self.window.st_manager.updateSceneTextitems.assert_not_called()
        self.assertFalse(self.record.exists())
        self.assertEqual(self.project.pages['1.png'][0].translation, '旧')
        second = self.project.pages['2.png'][0]
        self.assertEqual((second.translation, second.rich_text), ('新\n第二行', ''))

    def test_import_kept_artwork_and_explicit_override_can_proceed_to_repair(self) -> None:
        page = '1.png'
        self.project.pages[page] = [
            TextBlock([0, 0, 6, 6], text=['行こう']),
            TextBlock([8, 0, 14, 6], text=['！？'], keep_original=True),
            TextBlock([0, 8, 6, 14], text=['80%'], keep_original=True),
        ]
        self.project.set_page_progress(page, 3)
        self.project.save()
        (self.folder / 'mask').mkdir(exist_ok=True)
        Image.new('L', (16, 16), 255).save(self.folder / 'mask' / page)
        expected = json.loads(self.file.read_bytes())['pages'][page]
        expected[0]['translation'] = '走吧'
        expected[2].update(translation='百分之八十', keep_original=False)
        self.input.write_text('### 1.png\n1. 走吧\n2. \n3. 百分之八十', 'utf8')
        self.run_import()
        self.assertEqual([b.keep_original for b in self.project.pages[page]], [None, True, False])
        self.assertEqual(json.loads(self.file.read_bytes())['pages'][page], expected)
        for project in (self.project, ProjImgTrans(str(self.folder))):
            self.assertEqual(project._image_info[page]['finish_code'], 11)
            self.assertEqual(project._image_info[page]['translation_target'], 'zh')
        self.assertNotIn(page, launch.protected_pages(self.folder, {}))
        self.assertIn(page, launch.stage_targets(self.folder, 4, {}, set())[0])

    def test_failed_save_or_changed_preview_never_applies_import(self) -> None:
        self.chapter.save_before_switch.return_value = False
        self.run_import()
        self.chapter.save_before_switch.assert_called_once()
        self.chapter.save_before_switch.return_value = True

        def edited(*args: object) -> bool:
            self.file.write_bytes(self.previous + b' ')
            return True

        self.run_import(edited)
        self.chapter.save_before_switch.assert_called_once()
        self.assertEqual(self.file.read_bytes(), self.previous + b' ')
        self.assertEqual(self.project.pages['1.png'][0].translation, '旧')
        self.window.st_manager.updateSceneTextitems.assert_not_called()
        self.assertFalse(self.record.exists())

    def test_locked_project_rolls_back_pending_record_backup_and_live_blocks(self) -> None:
        backup = Path(str(self.file) + '.backup')
        backup.write_bytes(b'previous backup')
        prior = b'{"pages": ["2.png"], "notes": {}}'
        self.record.write_bytes(prior)
        replace = os.replace
        def publish(source: str, dest: str) -> None:
            if Path(dest) == self.file:
                self.assertEqual(name_recovery.pending_name_pages(self.folder), {'1.png', '2.png'})
                raise PermissionError('project locked')
            replace(source, dest)

        with patch('os.replace', side_effect=publish), self.assertRaises(PermissionError):
            self.run_import()
        self.assertEqual(self.file.read_bytes(), self.previous)
        self.assertEqual(backup.read_bytes(), b'previous backup')
        self.assertEqual(self.record.read_bytes(), prior)
        self.assertEqual(self.project.pages['1.png'][0].translation, '旧')
        self.assertNotIn('translation_target', self.project._image_info['1.png'])
        self.window.st_manager.updateSceneTextitems.assert_not_called()
        self.assertFalse(list(self.folder.glob('.project-save-*')))

    def test_corrupt_pending_record_blocks_import_without_replacing_it(self) -> None:
        self.record.write_bytes(b'{')
        with self.assertRaisesRegex(ValueError, '更新译图'):
            self.run_import()
        self.assertEqual(self.record.read_bytes(), b'{')
        self.assertEqual(self.previous, self.file.read_bytes())

    def test_busy_editor_cannot_commit_even_when_work_starts_during_preview(self) -> None:
        self.chapter.unavailable.return_value = True
        self.run_import().assert_not_called()
        self.chapter.unavailable.side_effect = [False, True]
        self.run_import().assert_called_once()
        self.chapter.save_before_switch.assert_not_called()
        self.assertEqual(self.previous, self.file.read_bytes())

    def test_blank_boxes_round_trip_and_can_stay_blank_on_changed_pages(self) -> None:
        blocks = self.project.pages['1.png']
        rich = '<html><body><p>原排版</p></body></html>'
        blocks.extend([TextBlock(translation='　 ', rich_text=rich), TextBlock(translation='')])
        for suffix, progress in (('.txt', 3), ('.md', 15)):
            with self.subTest(suffix=suffix):
                info = self.project._image_info['1.png']
                info['finish_code'], info['translation_target'] = progress, '原目标'
                blocks[0].translation = '旧'
                self.project.save()
                saved = self.file.read_bytes()
                self.project.dump_txt('translation', suffix, portable=True)
                self.input = Path(self.project.dump_txt_path('translation', suffix))
                _, _, changes, issues = self.run_import().call_args.args
                self.assertEqual((changes, issues), ({}, []))
                self.assertEqual(self.file.read_bytes(), saved)

                self.input.write_text(self.input.read_text('utf8').replace('旧', '新', 1), 'utf8')
                _, _, changes, issues = self.run_import().call_args.args
                self.assertEqual((changes, issues), ({'1.png': ['新', '　 ', '']}, []))
                on_disk = json.loads(self.file.read_bytes())
                self.assertEqual(on_disk['pages']['1.png'][1:],
                                 json.loads(saved)['pages']['1.png'][1:])
                self.assertEqual(on_disk['image_info']['1.png'], json.loads(saved)['image_info']['1.png'])

    def test_live_text_cannot_be_cleared_by_whitespace_even_after_an_allowed_blank(self) -> None:
        self.project.pages['1.png'] = [TextBlock(translation=''), TextBlock(translation='')]
        self.window.canvas.text_change_unsaved.return_value = True
        self.window.st_manager.textblk_item_list = [NS(toPlainText=lambda: ''), NS(toPlainText=lambda: '手改')]
        self.input.write_text('### 1.png\n1. \n2. 　\n### 2.png\n1. 保留其他页', 'utf8')
        _, before, changes, issues = self.run_import(False).call_args.args
        self.assertEqual(before['1.png'], ['', '手改'])
        self.assertEqual(changes, {'2.png': ['保留其他页']})
        self.assertEqual(len(issues), 1)
        self.assertIn('第 2 框', issues[0])
        self.chapter.save_before_switch.assert_not_called()

    def test_round_trip_preserves_unexported_whitespace_on_unchanged_lines(self) -> None:
        first = self.project.pages['1.png'][0]
        first.translation = ' 旧 '
        self.project.pages['1.png'].append(TextBlock([0, 0, 12, 10], translation='原句'))
        self.input.write_text('### 1.png\n1. 旧\n2. 新句', 'utf8')
        self.run_import()
        self.assertEqual([b.translation for b in self.project.pages['1.png']], [' 旧 ', '新句'])
