"""Chapter import, status, queue planning and page restore of the portable workflow."""
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
os.environ.setdefault('BT_PORTABLE_TOOLS', str(TOOLS))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(TOOLS))

import py7zr  # noqa: E402
from PIL import Image  # noqa: E402
from qtpy.QtCore import QProcess  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

import launch  # noqa: E402
from page_archive import ARCHIVE_DIR, archive_pages, restore_batch  # noqa: E402
from ballontranslator.ui import portable_queue  # noqa: E402

CONFIG = {'imgsave_ext': '.png', 'intermediate_imgsave_ext': '.png', 'module': {}}


def page(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (20, 30), 'white').save(path)


def png_bytes() -> bytes:
    data = io.BytesIO()
    Image.new('RGB', (20, 30), 'white').save(data, 'PNG')
    return data.getvalue()


def block(text: str = '桜井', translation: str = '樱井') -> dict:
    return {'text': [text], 'translation': translation}


class ChapterLibraryTests(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        for name, folder in (('PROJECTS', '工程'), ('OUTPUT', '翻译结果')):
            patch = mock.patch.object(launch, name, self.base / folder)
            patch.start()
            self.addCleanup(patch.stop)

    def project(self, folder: Path, pages: dict, codes: dict) -> None:
        data = {'pages': pages, 'image_info': {name: {'finish_code': code} for name, code in codes.items()}}
        (folder / f'imgtrans_{folder.name}.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')

    def finish(self, folder: Path, name: str, blocks: bool) -> None:
        stem = Path(name).stem
        page(folder / 'result' / f'{stem}.png')
        if blocks:
            page(folder / 'mask' / f'{stem}.png')
            page(folder / 'inpainted' / f'{stem}.png')

    def test_volume_drop_imports_each_chapter_in_natural_order(self):
        volume = self.base / '第1卷'
        for chapter in ('第10话', '第2话', '第1话'):
            page(volume / chapter / '1.png')
        (volume / '空目录').mkdir()

        folders, errors = launch.import_inputs([volume])

        self.assertEqual([folder.name for folder in folders], ['第1话', '第2话', '第10话'])
        self.assertEqual(errors, [])
        self.assertEqual(launch.chapter_folders(), folders)

    def test_dropping_a_chapter_again_reopens_the_copy(self):
        chapter = self.base / '第3话'
        page(chapter / '1.png')
        first, _ = launch.import_inputs([chapter])
        again, errors = launch.import_inputs([chapter])
        self.assertEqual(first, again)
        self.assertEqual(errors, [])
        self.assertEqual(len(launch.chapter_folders()), 1)

    def test_namesakes_get_a_number_and_older_groups_still_reopen(self):
        sources = {}
        for parent in ('甲', '乙', '丙'):
            sources[parent] = self.base / parent / '第1话'
            page(sources[parent] / f'{parent}.png')
        first, = launch.import_inputs([sources['甲']])[0]
        # A chapter from before the numbered names, kept in its 同名章节 group.
        older = launch.PROJECTS / '同名章节 (2)' / '第1话'
        older.parent.mkdir()
        first.rename(older)

        second, = launch.import_inputs([sources['乙']])[0]
        third, = launch.import_inputs([sources['丙']])[0]
        self.assertEqual((second.name, third.name), ('第1话', '第1话 (2)'))
        self.assertEqual(launch.import_inputs([sources['甲'], sources['丙']])[0], [older, third])

    def test_loose_images_and_folders_in_one_drop(self):
        chapter = self.base / '第4话'
        page(chapter / '1.png')
        loose = self.base / '散页'
        page(loose / 'a.png')
        page(loose / 'b.png')
        empty = self.base / '没有图片'
        empty.mkdir()

        folders, errors = launch.import_inputs([loose / 'a.png', loose / 'b.png', chapter, empty])

        self.assertEqual(sorted(folder.name for folder in folders), ['散页', '第4话'])
        self.assertEqual(len(errors), 1)
        self.assertIn('没有图片', errors[0])

    def test_pdf_and_archives_import_as_chapters_grouped_by_drop(self):
        scans = self.base / '短篇.pdf'
        Image.new('RGB', (40, 60), 'white').save(scans, save_all=True,
                                                 append_images=[Image.new('RGB', (40, 60), 'gray')])
        volume = self.base / '第1卷.zip'
        with zipfile.ZipFile(volume, 'w') as bundle:
            # One folder wraps the volume; it does not become a level of its own.
            for chapter in ('第10话', '第2话'):
                bundle.writestr(f'第1卷/{chapter}/1.png', png_bytes())
            bundle.writestr('第1卷/第2话/说明.txt', 'skip')
            bundle.writestr('__MACOSX/第1卷/._1.png', 'skip')
            bundle.writestr('../escape.png', png_bytes())
        single = self.base / '番外.7z'
        with py7zr.SevenZipFile(single, 'w') as bundle:
            bundle.writestr(png_bytes(), '番外/1.png')
        (self.base / '旧卷.rar').write_bytes(b'Rar!')

        first, errors = launch.import_inputs([scans])
        second, more = launch.import_inputs([volume, single, self.base / '旧卷.rar'])

        self.assertEqual(errors, [])
        self.assertEqual(len(more), 1)
        self.assertIn('RAR', more[0])
        self.assertEqual(sorted(path.name for path in launch.image_files(first[0])), ['001.jpg', '002.jpg'])
        # Items of one drop follow their names; chapters inside an item, natural order.
        self.assertEqual([path.name for path in second], ['番外', '第2话', '第10话'])
        self.assertFalse((self.base / 'escape.png').exists())
        # Each dropped item is its own row; an archive of several chapters is one stack.
        self.assertEqual(launch.chapter_groups(), [('短篇', first), ('番外', second[:1]), ('第1卷', second[1:])])
        outputs = [launch.read(folder / launch.MARKER)['output'] for folder in first + second]
        self.assertEqual(outputs, ['PDF/短篇', '压缩包/番外', '压缩包/第1卷/第2话', '压缩包/第1卷/第10话'])
        # Dropping the same archive again reopens its chapters.
        self.assertEqual(launch.import_inputs([volume]), (second[1:], []))

    def test_a_folder_with_pages_subfolders_and_a_pdf(self):
        series = self.base / '某漫画'
        page(series / '封面.png')
        page(series / '卷1' / '第1话' / '1.png')
        Image.new('RGB', (40, 60), 'white').save(series / '特典.pdf')

        folders, errors = launch.import_inputs([series])

        self.assertEqual(errors, [])
        self.assertEqual([folder.name for folder in folders], ['某漫画', '卷1 · 第1话', '特典'])
        self.assertEqual([launch.read(folder / launch.MARKER)['output'] for folder in folders],
                         ['文件夹/某漫画', '文件夹/某漫画/卷1/第1话', '文件夹/某漫画/特典'])

    def test_images_dropped_with_a_pdf_and_an_archive_get_a_row_of_their_own(self):
        loose = self.base / '散页'
        page(loose / 'a.png')
        page(loose / 'b.png')
        Image.new('RGB', (40, 60), 'white').save(self.base / '单话.pdf')
        volume = self.base / '合集.zip'
        with zipfile.ZipFile(volume, 'w') as bundle:
            for chapter in ('第1话', '第2话'):
                bundle.writestr(f'{chapter}/1.png', png_bytes())

        folders, errors = launch.import_inputs([volume, loose / 'a.png', self.base / '单话.pdf', loose / 'b.png'])

        self.assertEqual(errors, [])
        self.assertEqual([(name, [folder.name for folder in chapters]) for name, chapters in launch.chapter_groups()],
                         [('散页', ['散页']), ('单话', ['单话']), ('合集', ['第1话', '第2话'])])
        self.assertEqual(len(folders), 4)

    def test_older_drops_without_items_stay_one_row(self):
        volume = self.base / '第2卷'
        for chapter in ('第1话', '第2话'):
            page(volume / chapter / '1.png')
        folders, _ = launch.import_inputs([volume])
        for folder in folders:
            state = launch.read(folder / launch.MARKER)
            for key in ('output', 'output_item', 'group_name', 'drop_index'):
                state.pop(key)
            launch.write(folder / launch.MARKER, state)
        launch.chapter_output(folders[0])

        self.assertEqual(launch.chapter_groups(), [('第1话 等 2 章', folders)])

    def test_loose_images_export_under_their_drop_time(self):
        loose = self.base / '散页'
        page(loose / 'a.png')
        page(loose / 'b.png')
        with mock.patch.object(launch.time, 'time', return_value=1796290920.0):
            folder, = launch.import_inputs([loose / 'a.png', loose / 'b.png'])[0]
        state = launch.read(folder / launch.MARKER)
        self.assertEqual(folder.name, '散页')
        self.assertEqual(state['output'], '图片/' + launch._time_name(1796290920.0))

    def test_export_copies_finished_pages_and_removes_deleted_ones(self):
        folder, = launch.import_inputs([self._chapter('第12话', 3)])[0]
        self.assertEqual(launch.export_results(folder, CONFIG), 0)
        self.assertFalse(launch.OUTPUT.exists())
        self.project(folder, {name: [] for name in ('1.png', '2.png', '3.png')},
                     {'1.png': 15, '2.png': 15, '3.png': 3})
        for name in ('1.png', '2.png', '3.png'):
            self.finish(folder, name, blocks=False)
        output = launch.OUTPUT / '文件夹' / '第12话'

        self.assertEqual(launch.export_results(folder, CONFIG), 2)
        self.assertEqual(sorted(path.name for path in output.iterdir()), ['1.png', '2.png'])
        self.assertEqual(launch.export_results(folder, CONFIG), 0)

        archive_pages(folder, ['2.png'], launch.PROJECTS)
        launch.export_results(folder, CONFIG)
        self.assertEqual([path.name for path in output.iterdir()], ['1.png'])

    def test_chapters_imported_before_outputs_get_their_own_folder(self):
        first, = launch.import_inputs([self._chapter('第13话', 1)])[0]
        other = self.base / '别处' / '第13话'
        page(other / '1.png')
        second, = launch.import_inputs([other])[0]
        for folder in (first, second):
            state = launch.read(folder / launch.MARKER)
            for key in ('output', 'output_item', 'group_name', 'drop_index'):
                state.pop(key)
            launch.write(folder / launch.MARKER, state)

        self.assertEqual(launch.chapter_output(first), launch.OUTPUT / '文件夹' / '第13话')
        self.assertEqual(launch.chapter_output(second), launch.OUTPUT / '文件夹' / '第13话 (2)')
        self.assertEqual(launch.chapter_output(first), launch.OUTPUT / '文件夹' / '第13话')

    def test_status_reports_stage_and_review_pages(self):
        folder, = launch.import_inputs([self._chapter('第5话', 2)])[0]
        self.assertEqual(launch.chapter_status(folder, CONFIG),
                         {'pages': 2, 'started': False, 'can_retranslate': False, 'complete': False, 'stage': 0,
                          'review': [], 'name_pages': [],
                          'checks': [], 'found': [], 'marks': {}, 'resume': [], 'missing': {}, 'removed': 0})

        self.project(folder, {'1.png': [block()], '2.png': []}, {'1.png': 3, '2.png': 15})
        page(folder / 'mask' / '1.png')
        self.finish(folder, '2.png', blocks=False)
        status = launch.chapter_status(folder, CONFIG)
        self.assertEqual((status['started'], status['complete'], status['stage']), (True, False, 2))

        # A run that skipped a page still completes; the skipped page needs review.
        marker = folder / launch.MARKER
        launch.write(marker, dict(launch.read(marker), complete=True))
        status = launch.chapter_status(folder, CONFIG)
        self.assertEqual((status['complete'], status['review']), (True, ['1.png']))

    def test_finished_chapter_separates_resumable_and_manual_pages(self):
        folder, = launch.import_inputs([self._chapter('第10话', 5)])[0]
        launch.write(folder / launch.MARKER, dict(launch.read(folder / launch.MARKER), complete=True))
        self.project(folder, {
            '1.png': [block()],                 # export went missing
            '2.png': [block()],                 # OCR redone in the editor; old translation kept
            '3.png': [block(translation='')],   # box left without a translation
            '4.png': [block()],                 # finished
            '5.png': [block(), block(translation='')],  # finished, then a box emptied in the editor
        }, {'1.png': 15, '2.png': 3, '3.png': 11, '4.png': 15, '5.png': 15})
        for name in ('1.png', '2.png', '3.png', '4.png', '5.png'):
            self.finish(folder, name, blocks=True)
        (folder / 'result' / '1.png').unlink()
        # The last export's layout notes; entries without a box number cannot be placed.
        launch.write(folder / launch.LAYOUT_REPORT, {
            '4.png': [{'文字框': 2, '请检查': ['文字可能超出排版区域', '字号低于 9 像素（8.0）']}, {'请检查': ['x']}],
            '1.png': [], '已删除.png': [{'文字框': 1, '请检查': ['x']}]})

        status = launch.chapter_status(folder, CONFIG)

        self.assertEqual(status['resume'], ['1.png'])
        self.assertEqual(status['review'], ['2.png', '3.png', '4.png', '5.png'])
        self.assertEqual(status['missing'], {'1.png': '缺嵌字', '2.png': '缺翻译', '3.png': '有空框'})
        self.assertEqual(status['checks'], [
            ('2.png', 0, '缺翻译 · 本页有手动改过的内容，队列不会覆盖'),
            ('3.png', 1, '缺原文或译文'),
            ('4.png', 2, '文字可能超出排版区域；字号低于 9 像素（8.0）'),
            ('5.png', 2, '缺原文或译文'),
        ])
        # The pages the status offers to resume are the ones a queued run would process.
        released = mock.patch.object(portable_queue, 'release_ollama')
        released.start()
        self.addCleanup(released.stop)
        with mock.patch.object(portable_queue, 'read', return_value=CONFIG), \
                mock.patch.object(portable_queue, 'prepare_stage', return_value=([], {})):
            plan = portable_queue.plan_next_stage(folder, None, set(), None)
        self.assertEqual((plan['index'], plan['names']), (3, ['1.png']))

    def test_pages_marked_by_hand_leave_or_join_the_places_to_check(self):
        names = ['1.png', '2.png', '3.png', '4.png']
        folder, = launch.import_inputs([self._chapter('第11话', 4)])[0]
        launch.write(folder / launch.MARKER, dict(launch.read(folder / launch.MARKER), complete=True))
        self.project(folder, {name: [block()] for name in names}, dict.fromkeys(names, 15))
        for name in names:
            self.finish(folder, name, blocks=True)
        note = {'文字框': 1, '请检查': ['文字可能超出排版区域']}
        launch.write(folder / launch.LAYOUT_REPORT, {'1.png': [note], '2.png': [note]})
        found = [('1.png', 1, '文字可能超出排版区域'), ('2.png', 1, '文字可能超出排版区域')]
        self.assertEqual(launch.chapter_status(folder, CONFIG)['checks'], found)

        # 已完成 on a page with a note, 待完成 on a page where nothing was found.
        launch.mark_page(folder, '1.png', launch.toggled_mark(None, True, [(1, '文字可能超出排版区域')]))
        launch.mark_page(folder, '3.png', launch.toggled_mark(None, False, []))
        status = launch.chapter_status(folder, CONFIG)
        self.assertEqual(status['found'], found)
        self.assertEqual(status['checks'], [found[1], ('3.png', 0, launch.MARKED_TODO)])
        self.assertEqual(status['review'], ['2.png', '3.png'])
        self.assertEqual(status['marks'], {'1.png': {'done': True, 'seen': {(1, '文字可能超出排版区域')}},
                                           '3.png': {'done': False}})

        # Marks leave the notes alone, and a note that was not there when a page was marked lists it again.
        report = launch.read(folder / launch.LAYOUT_REPORT)
        self.assertEqual((report['1.png'], report['2.png']), ([note], [note]))
        report['1.png'].append({'文字框': 2, '请检查': ['字号低于 9 像素（8.0）']})
        launch.write(folder / launch.LAYOUT_REPORT, report)
        status = launch.chapter_status(folder, CONFIG)
        self.assertEqual(status['checks'][:2], [found[0], ('1.png', 2, '字号低于 9 像素（8.0）')])
        self.assertEqual(status['review'], ['1.png', '2.png', '3.png'])

        # Choosing the mark a page shows takes it off; choosing the other one replaces it.
        self.assertIsNone(launch.toggled_mark(status['marks']['3.png'], False, []))
        self.assertEqual(launch.toggled_mark(status['marks']['3.png'], True, []), {'done': True, 'seen': set()})
        # 已完成 again on a page listed since its mark keeps the places it shows now.
        places = [place[1:] for place in status['found'] if place[0] == '1.png']
        self.assertEqual(launch.toggled_mark(status['marks']['1.png'], True, places), {'done': True, 'seen': set(places)})
        launch.mark_page(folder, '3.png', None)
        self.assertEqual(list(launch.chapter_status(folder, CONFIG)['marks']), ['1.png'])

        # Marks that cannot be read count as none; a page that left the chapter keeps none either.
        report = launch.read(folder / launch.LAYOUT_REPORT)
        report[launch.PAGE_MARKS] = {'2.png': '已完成', '4.png': {'状态': '已完成', '当时的提示': 'x'},
                                     '3.png': {'状态': '不知道'}, '已删除.png': {'状态': '待完成'}}
        launch.write(folder / launch.LAYOUT_REPORT, report)
        self.assertEqual(launch.chapter_status(folder, CONFIG)['marks'], {'4.png': {'done': True, 'seen': set()}})

    def test_a_report_that_cannot_be_read_is_not_replaced_by_a_mark(self):
        folder, = launch.import_inputs([self._chapter('第12话', 1)])[0]
        report = folder / launch.LAYOUT_REPORT
        launch.mark_page(folder, '1.png', None)
        self.assertFalse(report.exists())
        for text in ('{', '[]'):
            report.write_text(text, encoding='utf-8')
            with self.assertRaises(ValueError):
                launch.mark_page(folder, '1.png', {'done': False})
            self.assertEqual(report.read_text(encoding='utf-8'), text)

    def test_empty_chapter_has_no_pages_to_run(self):
        folder, = launch.import_inputs([self._chapter('第11话', 1)])[0]
        archive_pages(folder, ['1.png'], launch.PROJECTS)
        status = launch.chapter_status(folder, CONFIG)
        self.assertEqual((status['pages'], status['complete'], status['resume']), (0, False, []))

    def test_hand_edits_without_flags_are_protected(self):
        folder, = launch.import_inputs([self._chapter('第6话', 3)])[0]
        self.project(folder, {'1.png': [block()], '2.png': [block(translation='')], '3.png': []},
                     {'1.png': 1, '2.png': 3, '3.png': 0})
        page(folder / 'mask' / '1.png')
        page(folder / 'mask' / '2.png')
        self.assertEqual(launch.protected_pages(folder, CONFIG), {'1.png'})

    def test_inpaint_targets_hold_back_pages_missing_text(self):
        folder, = launch.import_inputs([self._chapter('第7话', 2)])[0]
        self.project(folder, {'1.png': [block()], '2.png': [block(translation='')]}, {'1.png': 11, '2.png': 11})
        for name in ('1.png', '2.png'):
            page(folder / 'mask' / name)
        names, gaps = launch.stage_targets(folder, 4, CONFIG, set())
        self.assertEqual((names, gaps), (['1.png'], {'2.png'}))

    def test_deleted_page_can_be_restored(self):
        folder, = launch.import_inputs([self._chapter('第8话', 2)])[0]
        page(folder / 'result' / '1.png')
        batch = archive_pages(folder, ['1.png'], launch.PROJECTS)
        self.assertEqual([path.name for path in launch.image_files(folder)], ['2.png'])

        restore_batch(folder, batch)

        self.assertEqual([path.name for path in launch.image_files(folder)], ['1.png', '2.png'])
        self.assertTrue((folder / 'result' / '1.png').is_file())
        self.assertEqual(list((folder / ARCHIVE_DIR).iterdir()), [])

    def recycle_into_bin(self) -> Path:
        """Stand in for the Recycle Bin: recycled items move to a folder of the test."""
        bin_folder = self.base / '回收站'
        bin_folder.mkdir()

        def recycle(path: Path) -> None:
            if not path.exists():
                raise OSError(f'找不到：{path.name}')
            path.rename(bin_folder / f'{len(list(bin_folder.iterdir()))}-{path.name}')

        patch = mock.patch.object(launch, 'recycle', side_effect=recycle)
        patch.start()
        self.addCleanup(patch.stop)
        return bin_folder

    def test_deleting_chapters_keeps_their_translations_unless_asked(self):
        bin_folder = self.recycle_into_bin()
        volume = self.base / '原图' / '第1卷'
        for chapter in ('第1话', '第2话'):
            page(volume / chapter / '1.png')
        first, second = launch.import_inputs([volume])[0]
        for folder in (first, second):
            self.project(folder, {'1.png': [block()]}, {'1.png': 15})
            self.finish(folder, '1.png', blocks=True)
            launch.export_results(folder, CONFIG)
        first_output, second_output = launch.chapter_output(first), launch.chapter_output(second)
        self.assertEqual(launch.output_pages([first, second]), 2)

        self.assertEqual(launch.delete_chapters([first], outputs=False), ([first], []))
        self.assertFalse(first.exists())
        self.assertTrue((first_output / '1.png').is_file())

        self.assertEqual(launch.delete_chapters([second], outputs=True), ([second], []))
        self.assertFalse(second_output.exists())
        self.assertEqual(len(list(bin_folder.iterdir())), 3)
        # Only chapters of 工程 are deleted, and a folder already gone is reported.
        stray = self.base / '原图'
        deleted, errors = launch.delete_chapters([stray, second], outputs=False)
        self.assertEqual((deleted, len(errors)), ([], 2))
        self.assertTrue(stray.is_dir())

    def test_purging_deleted_pages_keeps_the_chapter_readable(self):
        bin_folder = self.recycle_into_bin()
        folder, = launch.import_inputs([self._chapter('第7话', 2)])[0]
        self.project(folder, {'1.png': [block()], '2.png': [block()]}, {'1.png': 15, '2.png': 15})
        archive_pages(folder, ['1.png'], launch.PROJECTS)
        self.assertEqual(launch.chapter_status(folder, CONFIG)['removed'], 1)

        self.assertEqual(launch.purge_removed_pages(folder), 1)

        self.assertFalse((folder / ARCHIVE_DIR).exists())
        self.assertEqual(len(list(bin_folder.iterdir())), 1)
        pages, info = launch.checked_project(folder)
        self.assertEqual((list(pages), list(info)), (['2.png'], ['2.png']))
        self.assertEqual(launch.chapter_status(folder, CONFIG)['removed'], 0)

    def test_plan_skips_failed_pages_and_completes_the_chapter(self):
        folder, = launch.import_inputs([self._chapter('第9话', 2)])[0]
        self.project(folder, {'1.png': [block()], '2.png': [block()]}, {'1.png': 15, '2.png': 7})
        for name in ('1.png', '2.png'):
            self.finish(folder, name, blocks=True)
        released = mock.patch.object(portable_queue, 'release_ollama')
        released.start()
        self.addCleanup(released.stop)
        root = mock.patch.object(launch, 'ROOT', self.base)
        root.start()
        self.addCleanup(root.stop)
        (self.base / 'cache').mkdir()
        config = dict(CONFIG, module={})

        # Translation finished neither page it was given: the chapter stops.
        with self.assertRaises(RuntimeError):
            portable_queue.plan_next_stage(folder, config, set(), (8, ['2.png']))

        # One of two pages failed: it is skipped and the chapter still completes.
        plan = portable_queue.plan_next_stage(folder, config, set(), (8, ['1.png', '2.png']))
        self.assertEqual((plan['index'], plan['skip']), (None, {'2.png'}))
        self.assertTrue(launch.read(folder / launch.MARKER)['complete'])

    def _chapter(self, name: str, count: int) -> Path:
        chapter = self.base / '原图' / name
        for number in range(1, count + 1):
            page(chapter / f'{number}.png')
        return chapter


class ChapterQueueTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # A widget application, so widget tests running later in the same process can use it.
        cls.app = QApplication.instance() or QApplication([])

    def test_queue_runs_in_click_order_and_cancels_by_number(self):
        queue = portable_queue.ChapterQueue(None)
        a, b, c = Path('a'), Path('b'), Path('c')
        with mock.patch.object(queue, '_plan'):
            queue.enqueue([a, b])
            queue.enqueue([c, b])
            self.assertEqual((queue.running, queue.waiting), (a, [b, c]))
            queue.cancel(b)
            self.assertEqual(queue.position(c), 1)
            queue.pause_all()
        self.assertEqual((queue.running, queue.waiting, queue.active), (None, [], False))

    def test_queue_waits_for_helper_exit_and_rechecks_order_and_cancellation(self):
        gate = mock.Mock(return_value=True)
        queue = portable_queue.ChapterQueue(None, defer_for_helper=gate)
        a, b = Path('a'), Path('b')
        started = []
        queue.chapter_starting.connect(started.append)
        with mock.patch.object(queue, '_plan') as plan:
            queue.enqueue([a, b])
            queue.put_next([b])
            queue.cancel(a)
            self.assertTrue(queue.waiting_for_helper)
            plan.assert_not_called()
            ready, _blocked = gate.call_args.args
            gate.assert_called_once()
            ready()
            self.assertEqual((started, queue.running), ([b], b))
            plan.assert_called_once_with(None)
            queue.pause_all()
            queue.enqueue([a])
            queue.pause_all()
            gate.call_args.args[0]()
            self.assertFalse(queue.active)
            self.assertEqual(started, [b])

    def test_queue_requires_saved_settings_before_start_and_each_chapter_can_retry(self):
        save = mock.Mock(side_effect=[False, True, False])
        queue = portable_queue.ChapterQueue(None, save_config=save)
        first, second = Path('first'), Path('second')
        started = []
        queue.chapter_starting.connect(started.append)
        with mock.patch.object(queue, '_plan') as plan:
            queue.enqueue([first, second])
            self.assertFalse(queue.active)
            self.assertEqual(set(queue.errors), {first, second})
            self.assertTrue(all('配置文件未能保存' in message for message in queue.errors.values()))
            self.assertEqual(started, [])
            plan.assert_not_called()
            save.assert_called_once_with()

            queue.enqueue([first, second])
            self.assertEqual(started, [first])
            self.assertFalse(queue.errors)
            queue._end()
            self.assertFalse(queue.active)
            self.assertEqual(started, [first])
            self.assertEqual(set(queue.errors), {second})
            plan.assert_called_once_with(None)

    def test_queue_refuses_unconfirmed_exit_without_running_or_retrying_the_other_chapters(self):
        gate = mock.Mock(return_value=True)
        queue = portable_queue.ChapterQueue(None, defer_for_helper=gate)
        folders = [Path('a'), Path('b')]
        with mock.patch.object(queue, '_plan') as plan:
            queue.enqueue(folders)
            ready, blocked = gate.call_args.args
            blocked()
            self.assertFalse(queue.active)
            self.assertEqual(set(queue.errors), set(folders))
            self.assertFalse(queue.waiting_for_helper)
            plan.assert_not_called()
            gate.return_value = False
            queue.enqueue(folders)
            self.assertEqual(queue.running, folders[0])
            self.assertFalse(queue.errors)

    def test_compare_starts_only_after_exit_and_uses_current_edited_ocr(self):
        from ballontranslator.ui import portable_model_ui as controls
        from ballontranslator.utils.textblock import TextBlock
        window = SimpleNamespace(portable_chapter=None,
                                 imgtrans_proj=SimpleNamespace(directory='test', current_img='1.png'),
                                 st_manager=SimpleNamespace(pairwidget_list=[mock.Mock()],
                                                            textblk_item_list=[SimpleNamespace(blk=TextBlock())]),
                                 module_manager=mock.Mock())
        source = window.st_manager.pairwidget_list[0].e_source.toPlainText
        source.return_value = '初稿'
        gate = window.module_manager.defer_for_inpaint_helper
        gate.side_effect = [True, False]
        ui = SimpleNamespace(window=window, is_busy=lambda: False)
        ui.compare_page = controls.PortableModelControls.compare_page.__get__(ui)
        with mock.patch.object(controls, 'PageComparisonDialog') as dialog:
            ui.compare_page()
            dialog.assert_not_called()
            self.assertTrue(gate.call_args.kwargs['same_page'])
            source.return_value = '修正済み'
            gate.call_args.args[0]()
            dialog.assert_called_once()
            directory, page_key, rows, owner = dialog.call_args.args
            self.assertEqual((directory, page_key, owner), ('test', '1.png', window))
            self.assertEqual([(number, block.get_text()) for number, block in rows], [(1, '修正済み')])

    def test_compare_sends_the_same_joined_dialogue_as_the_unsaved_scene(self):
        from copy import deepcopy
        from qtpy.QtWidgets import QPlainTextEdit, QWidget
        from ballontranslator.modules.translators.trans_llm import LLMTranslator
        from ballontranslator.ui import portable_model_ui as controls
        from ballontranslator.utils.bubble_shape import BubbleShape
        from ballontranslator.utils.config import pcfg
        from ballontranslator.utils.llm_profiles import default_profile
        from ballontranslator.utils.portable_models import QWEN_MODEL, QWEN_PROFILE
        from ballontranslator.utils.proj_imgtrans import ProjImgTrans
        from ballontranslator.utils.textblock import TextBlock

        with tempfile.TemporaryDirectory() as directory:
            page(Path(directory) / '01.png')
            project = ProjImgTrans(directory)
            project.pages['01.png'] = [TextBlock(text=['削除した枠'], translation='原先的译文')]
            project.save()
            saved = Path(project.proj_path).read_bytes()
            window = QWidget()
            self.addCleanup(window.deleteLater)
            window.imgtrans_proj, window.portable_chapter = project, None
            window.module_manager = mock.Mock()
            window.module_manager.defer_for_inpaint_helper.return_value = False
            # Box 2 is empty. Boxes 1 and 4 share an outline; the saved page has none of these edits.
            sources = ['困った', ' ', '別の人', 'よね']
            blocks = [TextBlock(text=['未校对'], translation='手改', label='text', bubble_layout=True,
                                bubble_shape=BubbleShape.rectangle((x, 0, 40, 40))) for x in (0, 42, 300, 42)]
            window.st_manager = SimpleNamespace(
                textblk_item_list=[SimpleNamespace(blk=block) for block in blocks],
                pairwidget_list=[SimpleNamespace(e_source=QPlainTextEdit(source, window)) for source in sources],
            )
            ui = SimpleNamespace(window=window, is_busy=lambda: False)
            ui.compare_page = controls.PortableModelControls.compare_page.__get__(ui)
            profile = default_profile('Ollama')
            profile.id, profile.model, profile.model_options = QWEN_PROFILE, QWEN_MODEL, [QWEN_MODEL]
            replies = {'1': ['为难', '对吧'], '2': '别人'}
            def answer(_profile, _messages, *, part_counts=(), **_kwargs):
                # The control case with detached bubbles still gets a valid response.
                return json.dumps(replies if tuple(part_counts) == (2, 1) else {'1': '甲', '2': '乙', '3': '丙'})

            def check_table(dialog):
                self.assertTrue(dialog.worker.wait(15_000))
                self.app.processEvents()
                table = dialog.table
                self.assertEqual([(table.verticalHeaderItem(i).text(), table.item(i, 0).text(),
                                   table.item(i, 1).text()) for i in range(table.rowCount())],
                                 [('1', '困った', '为难'), ('3', '別の人', '别人'), ('4', 'よね', '对吧')])

            with mock.patch.multiple(pcfg.module, llm_profiles=[profile], translator_llm_id=profile.id,
                                     llm_translate_vision=False, llm_translate_summary_memory=False), \
                    mock.patch.object(controls, 'MODEL_CHOICES', {'LLMTranslator': 'Qwen'}), \
                    mock.patch.object(controls.PageComparisonDialog, 'exec', check_table), \
                    mock.patch('ballontranslator.modules.translators.portable_compare.release_ollama'), \
                    mock.patch.object(LLMTranslator, '_request_translation', side_effect=answer) as request:
                normal = deepcopy(blocks)
                for block, source in zip(normal, sources):
                    block.text = [source]
                LLMTranslator('日本語', '简体中文').translate_textblk_lst(
                    normal, project=project, page_key='01.png', full_page=True)
                ui.compare_page()
            self.assertEqual(request.call_count, 2)
            official, compared = request.call_args_list
            self.assertEqual(compared.kwargs['part_counts'], (2, 1))
            self.assertEqual(compared.args[1], official.args[1])
            self.assertTrue(all(block.get_text() == '未校对' and block.translation == '手改' for block in blocks))
            self.assertEqual(Path(project.proj_path).read_bytes(), saved)

    def test_next_and_now_move_chapters_to_the_front(self):
        queue = portable_queue.ChapterQueue(None)
        a, b, c, d = map(Path, 'abcd')
        ended = []
        queue.chapter_ended.connect(ended.append)
        with mock.patch.object(queue, '_plan'):
            queue.enqueue([a, b, c])
            queue.put_next([c])
            self.assertEqual((queue.running, queue.waiting), (a, [c, b]))
            # The running chapter cannot be queued again; a new one goes first.
            queue.put_next([d, a])
            self.assertEqual(queue.waiting, [d, c, b])
            # b starts now; a pauses and comes right after it.
            queue.run_now([b])
            self.assertEqual((ended, queue.running, queue.waiting), ([a], b, [a, d, c]))
            # With nothing running, now is the same as next.
            queue.pause_all()
            queue.run_now([c])
            self.assertEqual((queue.running, queue.waiting), (c, []))

    def _running_stage(self, code: int, script: str) -> tuple[portable_queue.ChapterQueue, Path, list, list]:
        """A queue whose chapter is in stage ``code``, run by a real child process.

        The child gets the pause file's path as its argument. Returns the queue,
        that path, the chapters ended and the child's exit status once it exits.
        """
        stop = Path(tempfile.mkdtemp()) / 'stage-stop'
        self.addCleanup(stop.unlink, missing_ok=True)
        for target, value in (('STAGE_STOP', stop), ('discard_partial_outputs', mock.Mock())):
            patcher = mock.patch.object(portable_queue, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        queue = portable_queue.ChapterQueue(None)
        self.addCleanup(queue.shutdown)
        ended = []
        queue.chapter_ended.connect(ended.append)
        queue.running, queue.names = Path('a'), ['1.png']
        queue.index = [code for code, _ in launch.STAGES].index(code)
        exits = []
        process = QProcess(queue)
        # Recorded first: the queue deletes the process once it has finished.
        process.finished.connect(lambda code, status: exits.append(status))
        process.finished.connect(queue._on_finished)
        queue.process = process
        process.start(sys.executable, ['-c', script, str(stop)])
        self.assertTrue(process.waitForStarted(10000))
        return queue, stop, ended, exits

    def _wait(self, predicate) -> None:
        deadline = time.monotonic() + 20
        while not predicate():
            self.assertLess(time.monotonic(), deadline, 'The stage did not end.')
            QTest.qWait(20)

    # Exits once the queue asks it to, like a stage finishing its page.
    POLITE = 'import os, sys, time\nwhile not os.path.exists(sys.argv[1]): time.sleep(0.02)'
    STUCK = 'import time\ntime.sleep(60)'

    def test_pause_lets_the_stage_stop_by_itself(self):
        queue, stop, ended, exits = self._running_stage(1, self.POLITE)
        queue.stop_running()
        self.assertTrue(stop.exists())
        self.assertTrue(queue.finishing_page)
        self._wait(lambda: ended)
        self.assertEqual(exits, [QProcess.ExitStatus.NormalExit])
        self.assertEqual((queue.running, queue.stopping, queue.finishing_page), (None, False, False))
        self.assertFalse(stop.exists())

    def test_stage_that_ignores_the_pause_is_killed_after_the_grace_period(self):
        with mock.patch.object(portable_queue, 'STOP_GRACE_MS', 300):
            queue, stop, ended, exits = self._running_stage(1, self.STUCK)
            queue.stop_running()
            self._wait(lambda: ended)
        self.assertEqual(exits, [QProcess.ExitStatus.CrashExit])

    def test_deleting_a_running_chapter_stops_it_at_once(self):
        queue, stop, ended, exits = self._running_stage(1, self.STUCK)
        queue.stop_running(finish_page=False)
        self._wait(lambda: ended)
        self.assertFalse(stop.exists())
        self.assertEqual(exits, [QProcess.ExitStatus.CrashExit])

    def test_delete_during_a_pause_kills_at_once(self):
        queue, stop, ended, exits = self._running_stage(1, self.STUCK)
        queue.stop_running()
        queue.stop_running(finish_page=False)
        self._wait(lambda: ended)
        self.assertEqual(exits, [QProcess.ExitStatus.CrashExit])

    def test_paused_translation_frees_the_ollama_model_before_the_chapter_ends(self):
        events = []
        with mock.patch.object(portable_queue, 'release_ollama', lambda **_: events.append('released') or True):
            queue, stop, ended, exits = self._running_stage(8, self.POLITE)
            queue.chapter_ended.connect(lambda folder: events.append('ended'))
            unconfirmed = []
            queue.release_unconfirmed.connect(unconfirmed.append)
            queue.stop_running()
            self.assertTrue(queue.translating)
            self._wait(lambda: ended)
        self.assertEqual(events, ['released', 'ended'])
        self.assertEqual((unconfirmed, queue.releasing_model), ([], False))

    def test_paused_translation_does_not_reject_waiting_chapters_on_blocked_exit(self):
        # Return the service exit code only after seeing the user's pause request.
        code = portable_queue.TRANSLATION_BLOCKED_EXIT
        queue, _, ended, _ = self._running_stage(8, self.POLITE + f'\nraise SystemExit({code})')
        codes = []
        queue.process.finished.connect(lambda result, status: codes.append(result))
        with (
            mock.patch.object(portable_queue, 'release_ollama', return_value=True) as unload,
            mock.patch.object(portable_queue, 'plan_next_stage',
                              return_value={'index': None, 'skip': set(), 'config': {}}) as plan,
        ):
            queue.enqueue([Path('b')])
            queue.stop_running()
            self._wait(lambda: not queue.active)
        self.assertEqual(codes, [code])
        self.assertEqual(queue.errors, {})
        self.assertEqual(ended, [Path('a'), Path('b')])
        self.assertEqual(unload.call_count, 2)  # After pausing a and before planning b.
        plan.assert_called_once_with(Path('b'), None, set(), None)

    def test_translation_service_exit_stops_waiting_chapters_after_unload(self):
        for confirmed in (True, False):
            with (self.subTest(confirmed=confirmed), tempfile.TemporaryDirectory() as logs,
                  mock.patch.object(portable_queue, 'LOGS', Path(logs)),
                  mock.patch.object(portable_queue, 'RELEASE_ATTEMPTS', 1),
                  mock.patch.object(portable_queue, 'release_ollama', return_value=confirmed) as unload,
                  mock.patch.object(portable_queue, 'retire_stage_acknowledgements') as retire,
                  mock.patch.object(portable_queue.ChapterQueue, '_start_plan') as plan):
                queue, _, ended, _ = self._running_stage(8, 'raise SystemExit(73)')
                queue._config = CONFIG
                queue.enqueue([Path('b')])
                warnings = []
                queue.release_unconfirmed.connect(warnings.append)
                self._wait(lambda: ended or plan.called)
                plan.assert_not_called()
                unload.assert_called_once()
                self.assertEqual(ended, [Path('a')])
                self.assertEqual(warnings, [] if confirmed else [Path('a')])
                self.assertFalse(queue.active)
                retire.assert_called_once_with(Path('a'), {'1.png'}, 8, verify_saved=CONFIG)
                for chapter in (Path('a'), Path('b')):
                    self.assertIn('Ollama', queue.errors[chapter])
                with mock.patch.object(queue, '_plan'):
                    queue.enqueue([Path('a'), Path('b')])
                    self.assertEqual((queue.running, queue.waiting, queue.errors), (Path('a'), [Path('b')], {}))

    def test_unconfirmed_model_release_is_retried_then_reported(self):
        logs = Path(tempfile.mkdtemp())
        calls = []
        with (
            mock.patch.object(portable_queue, 'release_ollama', lambda **_: calls.append(1)),
            mock.patch.object(portable_queue, 'RELEASE_RETRY_S', 0.05),
            mock.patch.object(portable_queue, 'LOGS', logs),
        ):
            queue, stop, ended, exits = self._running_stage(8, self.POLITE)
            unconfirmed = []
            queue.release_unconfirmed.connect(unconfirmed.append)
            queue.stop_running()
            self._wait(lambda: ended)
        # The server never confirmed: the chapter still ends, and the user is told.
        self.assertEqual((len(calls), unconfirmed), (portable_queue.RELEASE_ATTEMPTS, [Path('a')]))
        self.assertIn('没有确认卸载模型', (logs / 'queue.log').read_text(encoding='utf-8'))

    def test_pause_goes_on_when_queue_log_cannot_be_written(self):
        class FullDisk:
            def write(self, data: bytes) -> int:
                raise OSError(28, 'No space left on device')

            def close(self) -> None:
                raise OSError(28, 'No space left on device')

        # The notes about the pause fail; the stage is still asked, timed, killed and ended.
        with mock.patch.object(portable_queue, 'STOP_GRACE_MS', 300):
            queue, stop, ended, exits = self._running_stage(1, self.STUCK)
            queue._log = FullDisk()
            queue.stop_running()
            self.assertTrue(queue.finishing_page)
            self._wait(lambda: ended)
        self.assertEqual(exits, [QProcess.ExitStatus.CrashExit])
        self.assertEqual((queue.running, queue.stopping), (None, False))

    def test_unconfirmed_release_is_reported_when_queue_log_cannot_be_written(self):
        blocked = Path(tempfile.mkdtemp()) / 'not-a-folder'
        blocked.write_bytes(b'')
        with (
            mock.patch.object(portable_queue, 'release_ollama', lambda **_: False),
            mock.patch.object(portable_queue, 'RELEASE_RETRY_S', 0.05),
            mock.patch.object(portable_queue, 'LOGS', blocked),
        ):
            queue, stop, ended, exits = self._running_stage(8, self.POLITE)
            unconfirmed = []
            queue.release_unconfirmed.connect(unconfirmed.append)
            queue.stop_running()
            self._wait(lambda: ended)
        # The user is still told, and the chapter still ends.
        self.assertEqual((unconfirmed, queue.running, queue.releasing_model), ([Path('a')], None, False))

    def test_stage_runs_without_queue_log_when_it_cannot_be_opened(self):
        blocked = Path(tempfile.mkdtemp()) / 'not-a-folder'
        blocked.write_bytes(b'')
        queue = portable_queue.ChapterQueue(None)
        told = []
        queue.log_unavailable.connect(lambda: told.append(True))
        queue.running, queue.names, queue.index = Path('a'), ['1.png'], 0
        script = "print('Text Detection: 100%|####| 1/1 [00:00<00:00]')"
        with (
            mock.patch.object(portable_queue, 'LOGS', blocked),
            mock.patch.object(portable_queue, 'PYTHON', sys.executable),
            mock.patch.object(portable_queue, 'STAGE_STOP', blocked.parent / 'stage-stop'),
            mock.patch.object(portable_queue, 'discard_partial_outputs', mock.Mock()),
            mock.patch.object(queue, '_plan') as plan,
        ):
            try:
                for _ in range(2):
                    queue._start_process(['-c', script], {})
                    self._wait(lambda: queue.process is None)
            finally:
                queue.shutdown()
        # Both stages ran to their end and reported progress; the user was told once.
        self.assertEqual((plan.call_count, queue.done, len(told)), (2, 1, 1))

    def test_closing_during_translation_does_not_release_or_wait(self):
        released = threading.Event()
        with mock.patch.object(portable_queue, 'release_ollama', lambda **_: released.set()):
            queue, stop, ended, exits = self._running_stage(8, self.STUCK)
            started = time.monotonic()
            queue.shutdown()
            elapsed = time.monotonic() - started
        # The launcher ends the Ollama server with the editor.
        self.assertFalse(released.is_set())
        self.assertFalse(queue.releasing_model)
        self.assertEqual(ended, [Path('a')])
        self.assertLess(elapsed, 5)

    def test_closing_does_not_wait_for_a_release_under_way(self):
        hold = threading.Event()
        self.addCleanup(hold.set)
        with mock.patch.object(portable_queue, 'release_ollama', lambda **_: hold.wait(20)):
            queue, stop, ended, exits = self._running_stage(8, self.POLITE)
            queue.stop_running()
            self._wait(lambda: queue.releasing_model)
            started = time.monotonic()
            queue.shutdown()
            elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1)

    def test_status_distinguishes_preflight_from_pausing_during_release(self) -> None:
        from ballontranslator.ui.portable_chapter_ui import PortableChapter

        folder = Path('a')
        queue = SimpleNamespace(running=folder, releasing_model=True, stopping=False, index=None,
                                progress=lambda: None)
        controller = SimpleNamespace(queue=queue, statuses={})
        self.assertIn('正在准备', PortableChapter.stage_row_state(controller, folder)[1])
        queue.index = 2
        self.assertIn('释放', PortableChapter.stage_row_state(controller, folder)[1])
        queue.stopping = True
        self.assertIn('正在暂停', PortableChapter.stage_row_state(controller, folder)[1])

    def test_start_and_translation_wait_for_confirmation_before_planning(self) -> None:
        for start in (True, False):
            with self.subTest(start=start), mock.patch.object(
                portable_queue, 'plan_next_stage', return_value={'index': None, 'skip': set(), 'config': {}}
            ) as plan:
                entered, resume = threading.Event(), threading.Event()

                def release(**kwargs) -> bool:
                    entered.set()
                    return resume.wait(3)

                with mock.patch.object(portable_queue, 'release_ollama', release):
                    if start:
                        queue = portable_queue.ChapterQueue(None)
                        self.addCleanup(queue.shutdown)
                        queue.enqueue([Path('a')])
                    else:
                        queue, _, _, _ = self._running_stage(8, 'pass')
                    try:
                        self._wait(lambda: entered.is_set() or plan.called)
                        self.assertTrue(queue.releasing_model)
                        plan.assert_not_called()
                    finally:
                        resume.set()
                    self._wait(lambda: not queue.active)
                    plan.assert_called_once_with(Path('a'), None, set(), None if start else (8, ['1.png']))

    def test_unconfirmed_handoff_stops_chapter_and_checks_again_for_next(self) -> None:
        with (
            tempfile.TemporaryDirectory() as logs,
            mock.patch.object(portable_queue, 'LOGS', Path(logs)),
            mock.patch.object(portable_queue, 'RELEASE_RETRY_S', 0),
            mock.patch.object(portable_queue, 'release_ollama', side_effect=[False, False, True]) as release,
            mock.patch.object(portable_queue, 'plan_next_stage',
                              return_value={'index': None, 'skip': set(), 'config': {}}) as plan,
        ):
            queue, _, ended, _ = self._running_stage(8, 'pass')
            notified = []
            queue.release_unconfirmed.connect(notified.append)
            queue.enqueue([Path('b')])
            self._wait(lambda: not queue.active)
            self.assertEqual(notified, [Path('a')])
            self.assertIn('卸载', queue.errors[Path('a')])
            self.assertIn('没有确认卸载模型', (Path(logs) / 'queue.log').read_text('utf-8'))
            self.assertEqual(ended, [Path('a'), Path('b')])
            self.assertEqual(release.call_count, 3)
            plan.assert_called_once_with(Path('b'), None, set(), None)

    def test_unconfirmed_start_never_launches_detection(self) -> None:
        queue = portable_queue.ChapterQueue(None)
        self.addCleanup(queue.shutdown)
        folder = Path('a')
        with (
            tempfile.TemporaryDirectory() as logs,
            mock.patch.object(portable_queue, 'LOGS', Path(logs)),
            mock.patch.object(portable_queue, 'RELEASE_RETRY_S', 0),
            mock.patch.object(portable_queue, 'release_ollama', return_value=False),
            mock.patch.object(portable_queue, 'plan_next_stage',
                              return_value={'index': None, 'skip': set(), 'config': {}}) as plan,
        ):
            queue.enqueue([folder])
            self._wait(lambda: not queue.active)
            self.assertIn('卸载', queue.errors[folder])
            plan.assert_not_called()

    def test_pause_during_start_keeps_handoff_with_its_original_chapter(self) -> None:
        queue = portable_queue.ChapterQueue(None)
        self.addCleanup(queue.shutdown)
        first, second = Path('a'), Path('b')
        resume = threading.Event()
        with (
            mock.patch.object(portable_queue, 'release_ollama', lambda **_: resume.wait(3)),
            mock.patch.object(portable_queue, 'plan_next_stage',
                              return_value={'index': None, 'skip': set(), 'config': {}}) as plan,
        ):
            try:
                queue.enqueue([first, second])
                queue.stop_running()
                self.assertTrue(queue.releasing_model)
                self.assertEqual((queue.running, queue.waiting), (first, [second]))
            finally:
                resume.set()
            self._wait(lambda: not queue.active)
            plan.assert_called_once_with(second, None, set(), None)

    def test_closing_during_start_does_not_wait_or_start_a_stage_later(self) -> None:
        queue = portable_queue.ChapterQueue(None)
        hold = threading.Event()
        with (
            mock.patch.object(portable_queue, 'release_ollama', lambda **_: hold.wait(3)),
            mock.patch.object(portable_queue, 'plan_next_stage') as plan,
            mock.patch.object(portable_queue, 'discard_partial_outputs'),
        ):
            try:
                queue.enqueue([Path('a')])
                release = queue._release
                started = time.monotonic()
                queue.shutdown()
                self.assertLess(time.monotonic() - started, 1)
            finally:
                hold.set()
            self.assertIsNotNone(release)
            release.join(2)
            queue._check_release()
            self.assertFalse(queue.releasing_model)
            plan.assert_not_called()

    def test_release_ollama_tells_no_server_from_no_answer(self):
        from urllib.error import URLError
        from ballontranslator.utils import portable_models

        def result(error: Exception) -> bool:
            opener = mock.Mock()
            opener.open.side_effect = error
            with mock.patch.object(portable_models, 'build_opener', return_value=opener):
                return portable_models.release_ollama()

        # Nothing listens on the port: no server holds any memory.
        self.assertTrue(result(URLError(ConnectionRefusedError(10061, 'refused'))))
        # The server is there but did not answer in time, or answered with an error.
        self.assertFalse(result(URLError(TimeoutError('timed out'))))
        self.assertFalse(result(TimeoutError('timed out')))
        self.assertFalse(result(ValueError('not JSON')))

    def test_handoff_waits_through_a_busy_tail_and_has_one_deadline(self) -> None:
        from ballontranslator.utils import portable_models

        for seconds in (33, 120):
            with self.subTest(seconds=seconds):
                now = 0.0

                def reply(request, timeout: float):
                    if isinstance(request, str):
                        models = [{'model': 'busy'}] if now < seconds else []
                        return io.BytesIO(json.dumps({'models': models}).encode())
                    return io.BytesIO()

                def advance(delay: float) -> None:
                    nonlocal now
                    now += delay

                clock = SimpleNamespace(monotonic=lambda: now, sleep=advance)
                with (
                    mock.patch.object(portable_models, 'build_opener') as opener,
                    mock.patch.object(portable_models, 'time', clock),
                    mock.patch.object(portable_queue, 'time', clock),
                ):
                    opener.return_value.open.side_effect = reply
                    release = portable_queue.ModelRelease()
                    release.run()
                self.assertEqual(release.confirmed, seconds == 33)
                self.assertGreaterEqual(now, min(seconds, 45))
                self.assertLessEqual(now, 60)

    def test_release_rejects_invalid_model_lists_and_a_replacement_model(self) -> None:
        from ballontranslator.utils import portable_models

        for data in ({}, {'models': {}}, {'models': [None]}, {'models': [{'model': 'new'}]}):
            with self.subTest(data=data), mock.patch.object(portable_models, 'build_opener') as opener, \
                    mock.patch.object(portable_models, 'RELEASE_CONFIRM_S', 0.02):
                def reply(request, timeout: float):
                    if isinstance(request, str):
                        result = {'models': [{'model': 'old'}]} if not unloaded else data
                        return io.BytesIO(json.dumps(result).encode())
                    unloaded.append(True)
                    return io.BytesIO()

                unloaded = []
                opener.return_value.open.side_effect = reply
                self.assertFalse(portable_models.release_ollama())

    def _fake_ollama(self, model: str, listed_for: float) -> tuple[str, list[str]]:
        """A local server that answers like the bundled Ollama 0.40.16.

        It accepts an unload request at once and keeps listing the model for
        ``listed_for`` seconds more, as the real server does while a request is
        still running on the model. Returns its address and the requests it got.
        """
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        requests: list[str] = []
        gone_at: list[float] = []

        class Handler(BaseHTTPRequestHandler):
            def answer(handler, value: dict) -> None:
                body = json.dumps(value).encode()
                handler.send_response(200)
                handler.send_header('Content-Type', 'application/json')
                handler.send_header('Content-Length', str(len(body)))
                handler.end_headers()
                handler.wfile.write(body)

            def do_GET(handler) -> None:
                requests.append(handler.path)
                gone = not model or bool(gone_at) and time.monotonic() >= gone_at[0]
                handler.answer({'models': [] if gone else [{'model': model}]})

            def do_POST(handler) -> None:
                unload = json.loads(handler.rfile.read(int(handler.headers['Content-Length'])))
                requests.append(f"{handler.path} {unload['model']} keep_alive={unload['keep_alive']}")
                if not gone_at:
                    gone_at.append(time.monotonic() + listed_for)
                handler.answer({'model': model, 'done': True, 'done_reason': 'unload'})

            def log_message(handler, *args) -> None:
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f'127.0.0.1:{server.server_address[1]}', requests

    def test_release_ollama_is_confirmed_only_once_the_model_is_no_longer_listed(self):
        from ballontranslator.utils import portable_models

        def release(model: str, listed_for: float) -> tuple[bool, float, list[str]]:
            host, requests = self._fake_ollama(model, listed_for)
            started = time.monotonic()
            with (
                mock.patch.dict(os.environ, {'OLLAMA_HOST': host}),
                mock.patch.object(portable_models, 'RELEASE_CONFIRM_S', 0.6),
                mock.patch.object(portable_models, 'RELEASE_POLL_S', 0.02),
            ):
                confirmed = portable_models.release_ollama()
            return confirmed, time.monotonic() - started, requests

        # The unload was accepted while the model was still busy: confirmed once it is gone.
        confirmed, seconds, requests = release('qwen:test', 0.25)
        self.assertTrue(confirmed)
        self.assertGreaterEqual(seconds, 0.25)
        self.assertEqual(requests[:2], ['/api/ps', '/api/generate qwen:test keep_alive=0'])
        self.assertEqual(set(requests[2:]), {'/api/ps'})
        # It never leaves: not confirmed, after a bounded wait.
        confirmed, seconds, requests = release('qwen:test', 60)
        self.assertFalse(confirmed)
        self.assertLess(seconds, 3)
        # Nothing loaded: released, with nothing to ask for or wait for.
        confirmed, seconds, requests = release('', 0)
        self.assertEqual((confirmed, requests), (True, ['/api/ps']))

    def _stage_window(self) -> tuple[SimpleNamespace, Path, dict, list]:
        """The parts of a headless stage window its pause polling touches."""
        from ballontranslator.ui.mainwindow import MainWindow
        stop = Path(tempfile.mkdtemp()) / 'stage-stop'
        self.addCleanup(stop.unlink, missing_ok=True)
        state = {'pipeline': False, 'preparing': False}
        events: list[str] = []
        manager = SimpleNamespace(
            imgtrans_thread=SimpleNamespace(requestStop=lambda: events.append('stop'),
                                            isRunning=lambda: state['pipeline']),
            _module_preparation_running=lambda: state['preparing'])
        window = SimpleNamespace(
            module_manager=manager, _stage_stop_file=str(stop), _stage_stop_seen=False,
            _stage_idle=SimpleNamespace(emit=lambda: events.append('idle')),
            _stage_stop_timer=SimpleNamespace(stop=lambda: events.append('poll stopped')),
            imsave_thread=SimpleNamespace(wait_for_saves=lambda parent: events.append('saves drained') or True,
                                          failed_paths=set()),
            app=SimpleNamespace(quit=lambda: events.append('quit')))
        window._stage_is_idle = lambda: MainWindow._stage_is_idle(window)
        window._finish_headless_saves = lambda: MainWindow._finish_headless_saves(window)
        window.poll = lambda: MainWindow._poll_stage_stop(window)
        window.quit_if_idle = lambda: MainWindow._quit_paused_stage(window)
        return window, stop, state, events

    def test_headless_stage_keeps_requesting_a_stop_once_asked(self):
        window, stop, state, events = self._stage_window()
        state['pipeline'] = True
        window.poll()
        self.assertEqual(events, [])
        stop.touch()
        # A job started after the request gets a fresh stop event, so the request repeats.
        window.poll()
        window.poll()
        self.assertEqual(events, ['stop', 'stop'])

    def test_paused_stage_with_nothing_running_exits_by_itself(self):
        # A pause during the last page's save comes after the pipeline's last
        # stop check: no worker is left to report the stop.
        window, stop, state, events = self._stage_window()
        stop.touch()
        window.poll()
        self.assertEqual(events, ['stop', 'idle'])
        del events[:]
        window.quit_if_idle()
        self.assertEqual(events, ['poll stopped', 'saves drained', 'quit'])

    def test_headless_exits_write_an_image_queued_while_the_writer_was_exiting(self):
        import numpy as np
        from ballontranslator.ui.io_thread import ImgSaveThread
        from ballontranslator.ui.mainwindow import MainWindow
        from ballontranslator.utils import shared
        from ballontranslator.utils.io_utils import imread

        folder = Path(tempfile.mkdtemp())
        image = np.full((4, 4, 3), 7, np.uint8)

        def stranded_writer(name: str) -> tuple[ImgSaveThread, Path]:
            """A writer that left its loop just before the last image was queued."""
            writer = ImgSaveThread()
            drained, release = threading.Event(), threading.Event()
            save = writer._save_img

            def exit_later() -> None:
                save()
                drained.set()
                release.wait(5)

            with mock.patch.object(writer, '_save_img', side_effect=exit_later):
                writer.saveImg(str(folder / f'{name}-first.png'), image)
                self.assertTrue(drained.wait(5))
                # The writer still owns its job, so this image starts no thread.
                writer.saveImg(str(folder / f'{name}-last.png'), image + 1)
                release.set()
                self.assertTrue(writer.wait(5000))
            self.assertEqual(len(writer.im_save_list), 1)
            return writer, folder / f'{name}-last.png'

        def window_with(writer: ImgSaveThread) -> tuple[SimpleNamespace, list]:
            window, stop, state, events = self._stage_window()
            window.imsave_thread = writer
            window.exec_dirs = []
            window.backup_blkstyles = []
            return window, events

        with mock.patch.object(shared, 'HEADLESS', True):
            # A pause that finds nothing running.
            writer, last = stranded_writer('pause')
            window, events = window_with(writer)
            window.quit_if_idle()
            self.assertEqual(events[-1], 'quit')
            np.testing.assert_array_equal(imread(str(last)), image + 1)

            # The stop reported by the pipeline itself.
            writer, last = stranded_writer('stop')
            window, events = window_with(writer)
            window.module_manager.imgtrans_thread.isStopRequested = lambda: True
            with mock.patch.object(shared, 'args', SimpleNamespace(export_translation_txt=False,
                                                                   export_source_txt=False), create=True):
                MainWindow.on_imgtrans_pipeline_finished(window)
            self.assertEqual(events[-1], 'quit')
            np.testing.assert_array_equal(imread(str(last)), image + 1)

            # The normal end: the batch is done and the process waits to be told to exit.
            writer, last = stranded_writer('done')
            window, events = window_with(writer)
            with mock.patch('builtins.input', return_value='exit'):
                MainWindow.run_next_dir(window)
            # The actual writer has drained, but quit must wait for the Qt loop.
            np.testing.assert_array_equal(imread(str(last)), image + 1)
            self.assertEqual(events, [])
            self.app.processEvents()
            self.assertEqual(events, ['quit'])

    def test_headless_exit_reports_images_that_could_not_be_written(self):
        from ballontranslator.ui import mainwindow

        window, stop, state, events = self._stage_window()
        window.imsave_thread.failed_paths = {'工程/a/result/2', '工程/a/result/1'}
        stop.touch()
        with mock.patch.object(mainwindow.LOGGER, 'error') as error:
            window.quit_if_idle()
        self.assertEqual(events, ['poll stopped', 'saves drained', 'quit'])
        self.assertEqual(error.call_args.args[1], '工程/a/result/1, 工程/a/result/2')

    def test_paused_stage_is_not_quit_while_a_model_loads_or_a_job_has_started(self):
        window, stop, state, events = self._stage_window()
        stop.touch()
        state['preparing'] = True
        window.poll()
        self.assertEqual(events, ['stop'])
        # A job that started between the poll and the queued exit keeps the process.
        state.update(preparing=False, pipeline=True)
        window.quit_if_idle()
        self.assertEqual(events, ['stop'])


class InpaintNoticeTests(unittest.TestCase):

    def test_notice_of_an_unapplied_stroke_says_whether_its_mask_is_still_on_the_canvas(self):
        from ballontranslator.ui.portable_chapter_ui import PortableChapter

        for failed_key, kept in (('retained brush', True), ('other request', False)):
            told = []
            chapter = SimpleNamespace(
                window=SimpleNamespace(drawingPanel=SimpleNamespace(
                    has_retained_inpaint_mask=lambda key: key == 'retained brush')),
                ui=SimpleNamespace(notify=told.append))
            chapter._unapplied_stroke_note = lambda key: PortableChapter._unapplied_stroke_note(chapter, key)
            for reason in ('retry-failed', 'changed', 'source-changed', 'stuck'):
                PortableChapter.on_inpaint_unapplied(chapter, reason, failed_key)
            PortableChapter.on_inpaint_timed_out(chapter, 30, failed_key)
            self.assertEqual(len(told), 5)
            for text in told:
                self.assertEqual('还留在画面上' in text, kept, text)
                self.assertEqual('需要重新涂' in text, not kept, text)


class PageMarkTests(unittest.TestCase):
    """待完成 / 已完成 chosen in 精修 and in the chapter view."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def chapter(self, **state) -> SimpleNamespace:
        from ballontranslator.ui.portable_chapter_ui import PortableChapter

        chapter = SimpleNamespace(ui=mock.Mock(manual=True), translating=False, current=self.folder,
                                  unavailable=lambda: False, blocked=lambda folder: False, **state)
        for name in ('list_checks', 'show_check_position', 'store_mark', 'check_key', 'mark_open_page',
                     'mark_listed_page'):
            setattr(chapter, name, getattr(PortableChapter, name).__get__(chapter))
        return chapter

    def test_marks_chosen_in_the_editor_change_the_places_listed(self):
        note = ('2.png', 3, '文字可能超出排版区域')
        pages = ['1.png', '2.png']
        project = SimpleNamespace(current_img='2.png', directory=str(self.folder), pages=pages,
                                  pagename2idx=pages.index)
        saves = []
        chapter = self.chapter(window=SimpleNamespace(imgtrans_proj=project), checks=[note], found=[note], marks={},
                               check_index=0, save_before_switch=lambda: saves.append(1) or True)
        shown = chapter.ui.page_mark.show_state
        chapter.show_check_position()
        self.assertEqual(shown.call_args.args, (False, False))

        # 已完成 saves the page first, then drops its places and is the one lit.
        chapter.mark_open_page(True)
        self.assertEqual((saves, chapter.checks, chapter.check_index), ([1], [], None))
        self.assertEqual(shown.call_args.args, (False, True))
        self.assertIn('第 2 页标为已完成', chapter.ui.notify.call_args.args[0])
        self.assertEqual(launch.layout_review(self.folder, set(pages))[1], chapter.marks)
        self.assertEqual(chapter.marks, {'2.png': {'done': True, 'seen': {(3, '文字可能超出排版区域')}}})

        # A place found after the mark lists the page again, with every place on it.
        late = ('2.png', 4, '字号低于 9 像素（8.0）')
        chapter.found = [note, late]
        chapter.list_checks()
        self.assertEqual(chapter.checks, [note, late])
        self.assertEqual(shown.call_args.args, (False, False))

        # 已完成 once more is a new mark; then the mark it shows is taken off without another save.
        chapter.mark_open_page(True)
        self.assertEqual((chapter.checks, chapter.marks['2.png']['seen']), ([], {note[1:], late[1:]}))
        chapter.found = [note]
        saves.clear()
        chapter.mark_open_page(False)
        self.assertEqual((saves, chapter.checks, chapter.marks), ([], [note], {'2.png': {'done': False}}))
        chapter.mark_open_page(False)
        self.assertEqual((chapter.checks, chapter.marks), ([note], {}))
        self.assertEqual(shown.call_args.args, (False, False))
        self.assertIn('取消了标记', chapter.ui.notify.call_args.args[0])

        # 待完成 lists a page on which nothing was found, in page order.
        project.current_img = '1.png'
        chapter.mark_open_page(False)
        self.assertEqual(chapter.checks, [('1.png', 0, launch.MARKED_TODO), note])
        self.assertEqual(shown.call_args.args, (True, False))
        self.assertEqual(launch.layout_review(self.folder, set(pages))[1], {'1.png': {'done': False}})

    def test_a_mark_is_not_made_when_the_page_cannot_be_saved_or_the_mark_stored(self):
        note = ('1.png', 1, '缺原文或译文')
        project = SimpleNamespace(current_img='1.png', directory=str(self.folder), pages=['1.png'],
                                  pagename2idx=['1.png'].index)
        chapter = self.chapter(window=SimpleNamespace(imgtrans_proj=project), checks=[note], found=[note], marks={},
                               check_index=None, save_before_switch=lambda: False)
        chapter.mark_open_page(True)
        self.assertEqual((chapter.checks, chapter.marks), ([note], {}))
        self.assertFalse((self.folder / launch.LAYOUT_REPORT).exists())

        chapter.save_before_switch = lambda: True
        (self.folder / launch.LAYOUT_REPORT).write_text('{', encoding='utf-8')
        chapter.mark_open_page(True)
        self.assertEqual((chapter.checks, chapter.marks), ([note], {}))
        self.assertIn('第 1 页的标记没能保存', chapter.ui.notify.call_args.args[0])

    def test_marks_chosen_in_the_chapter_view_are_stored_and_the_chapter_read_again(self):
        note = ('2.png', 3, '文字可能超出排版区域')
        status = {'found': [note], 'marks': {}}
        events = []
        chapter = self.chapter(statuses={self.folder: status}, refresh_status=lambda folder: events.append('status'),
                               refresh_rows=lambda: events.append('rows'),
                               show_chapter=lambda folder: events.append('shown'))
        chapter.ui.detail.items = {'1.png': None, '2.png': None}

        chapter.mark_listed_page('2.png', True)
        self.assertEqual(events, ['status', 'rows', 'shown'])
        self.assertEqual(launch.layout_review(self.folder, {'1.png', '2.png'})[1],
                         {'2.png': {'done': True, 'seen': {(3, '文字可能超出排版区域')}}})

        # A queued or running chapter's report belongs to its stage process.
        chapter.blocked = lambda folder: True
        chapter.mark_listed_page('1.png', False)
        self.assertEqual(len(events), 3)
        self.assertIn('暂时不能标记', chapter.ui.notify.call_args.args[0])
        self.assertEqual(list(launch.layout_review(self.folder, {'1.png', '2.png'})[1]), ['2.png'])


if __name__ == '__main__':
    unittest.main()
