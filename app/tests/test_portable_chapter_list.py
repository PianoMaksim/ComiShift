"""The chapter list kept apart from 工程: first build, saving, repair and chapters coming back."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
os.environ.setdefault('BT_PORTABLE_TOOLS', str(TOOLS))
sys.path.insert(0, str(TOOLS))

from PIL import Image  # noqa: E402

import chapter_list  # noqa: E402
import launch  # noqa: E402
from chapter_list import ChapterList, Row, drop_info  # noqa: E402


def page(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (20, 30), 'white').save(path)


class ChapterListTests(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        for module, name, path in ((launch, 'PROJECTS', '工程'), (launch, 'OUTPUT', '翻译结果'),
                                   (chapter_list, 'LIST_FILE', 'config/章节列表.json')):
            patch = mock.patch.object(module, name, self.base / path)
            patch.start()
            self.addCleanup(patch.stop)
        self.library = self.base / '工程'

    def drop(self, *paths: Path) -> list[Path]:
        folders, errors = launch.import_inputs(list(paths))
        self.assertEqual(errors, [])
        return folders

    def volume(self, name: str, chapters: tuple[str, ...]) -> Path:
        folder = self.base / '原图' / name
        for chapter in chapters:
            page(folder / chapter / '1.png')
        return folder

    def place(self, chapters: ChapterList, folders: list[Path]) -> list[Path]:
        return chapters.place(folders, drop_info)

    def test_first_start_lists_the_library_as_before_and_saves_it(self):
        volume = self.drop(self.volume('第1卷', ('第1话', '第2话')))
        single = self.drop(self.volume('短篇', ('第1话',)) / '第1话')

        chapters, notes = chapter_list.load()

        self.assertEqual(notes, [])
        self.assertEqual([(row.name, row.chapters) for row in chapters.rows],
                         [('第1卷', volume), ('第1话 (2)', single)])
        saved = json.loads(chapter_list.LIST_FILE.read_text(encoding='utf-8'))
        self.assertEqual(saved['rows'][0]['chapters'], ['第1话', '第2话'])
        # The 短篇 chapter shares a name, so it gets a number.
        self.assertEqual(saved['rows'][1]['chapters'], ['第1话 (2)'])

    def test_order_names_and_open_stacks_survive_a_restart(self):
        first = self.drop(self.volume('第1卷', ('第1话', '第2话', '第3话')))
        chapters, _ = chapter_list.load()
        chapters.move_chapter(0, 2, 0)
        chapters.rows[0].expanded = True
        chapters.rename(first[0], None, '序章')
        chapters.rename(None, chapters.rows[0], '卷一')
        chapter_list.save(chapters)

        again, notes = chapter_list.load()

        self.assertEqual(notes, [])
        self.assertEqual((again.rows, again.titles), (chapters.rows, {first[0]: '序章'}))
        self.assertEqual(again.rows[0].chapters, [first[2], first[0], first[1]])
        # A chapter given back its folder name loses the extra title.
        again.rename(first[0], None, ' ')
        self.assertEqual((again.titles, again.title(first[0])), ({}, '第1话'))

    def test_unreadable_entries_and_folders_gone_are_dropped_and_the_file_rewritten(self):
        kept = self.drop(self.volume('甲', ('第1话',)) / '第1话')[0]
        chapter_list.LIST_FILE.parent.mkdir(parents=True)
        chapter_list.LIST_FILE.write_text(json.dumps({'version': 1, 'rows': [
            {'name': '甲', 'chapters': ['第1话', '../外面', '第1话', 'C:/x'], 'expanded': 'yes'},
            {'name': '没了', 'chapters': ['已删除']},
            'not a row',
        ], 'titles': {'第1话': '一', '已删除': '二', '../x': '三'}}, ensure_ascii=False), encoding='utf-8')

        chapters, notes = chapter_list.load()

        self.assertEqual(chapters.rows, [Row('甲', [kept])])
        self.assertEqual(chapters.titles, {kept: '一'})
        self.assertEqual(notes, ['章节列表文件里有 5 处内容无法识别，已略过。',
                                 '有 1 章的文件夹已不在「工程」里，已从列表移除：已删除。'])
        self.assertEqual(json.loads(chapter_list.LIST_FILE.read_text(encoding='utf-8'))['rows'],
                         [{'name': '甲', 'chapters': ['第1话'], 'expanded': False}])

    def test_a_broken_file_is_kept_aside_and_the_list_rebuilt(self):
        folders = self.drop(self.volume('甲', ('第1话', '第2话')))
        chapter_list.LIST_FILE.parent.mkdir(parents=True)
        chapter_list.LIST_FILE.write_text('{"rows": [', encoding='utf-8')

        chapters, notes = chapter_list.load()

        self.assertEqual(chapters.folders(), folders)
        broken = list(chapter_list.LIST_FILE.parent.glob('章节列表.损坏-*.json'))
        self.assertEqual([path.read_text(encoding='utf-8') for path in broken], ['{"rows": ['])
        self.assertIn(broken[0].name, notes[0])
        self.assertTrue(chapter_list.LIST_FILE.is_file())

    def test_a_chapter_dropped_back_from_the_library_rejoins_its_stack_unchanged(self):
        folders = self.drop(self.volume('第1卷', ('第1话', '第2话', '第3话')))
        chapters, _ = chapter_list.load()
        middle = folders[1]
        (middle / 'imgtrans_第2话.json').write_text('{"pages": {}}', encoding='utf-8')
        chapters.remove([middle])

        back = self.drop(middle)

        self.assertEqual(back, [middle])
        self.assertEqual(self.place(chapters, back), [middle])
        self.assertEqual(chapters.rows, [Row('第1卷', folders)])
        # Nothing was copied: the edited project file is the one listed.
        self.assertEqual((middle / 'imgtrans_第2话.json').read_text(encoding='utf-8'), '{"pages": {}}')
        self.assertEqual(sorted(path.name for path in self.library.iterdir()), ['第1话', '第2话', '第3话'])

    def test_dropping_the_library_brings_back_every_chapter_left_out(self):
        volume = self.drop(self.volume('第1卷', ('第1话', '第2话')))
        single = self.drop(self.volume('短篇', ('其一',)) / '其一')
        chapters, _ = chapter_list.load()
        chapters.remove([volume[0], *single])

        back = self.drop(self.library)

        self.assertEqual(back, volume + single)
        self.assertEqual(self.place(chapters, back), [volume[0], *single])
        self.assertEqual([(row.name, row.chapters) for row in chapters.rows],
                         [('第1卷', volume), ('其一', single)])

    def test_new_drops_add_one_row_per_item_after_the_rest(self):
        old = self.drop(self.volume('旧', ('第1话',)) / '第1话')
        chapters, _ = chapter_list.load()
        loose = self.base / '散图'
        page(loose / '01.png')
        page(loose / '02.png')
        new = self.drop(self.volume('卷A', ('第1话', '第2话')), loose / '01.png', loose / '02.png')

        self.assertEqual(self.place(chapters, new), new)
        self.assertEqual([[folder.name for folder in row.chapters] for row in chapters.rows],
                         [[old[0].name], [new[0].name], [new[1].name, new[2].name]])
        self.assertEqual(chapters.rows[2].name, '卷A')
        # A second drop of the same sources only reopens them.
        self.assertEqual(self.place(chapters, self.drop(self.volume('卷A', ('第1话', '第2话')))), [])

    def test_another_library_is_copied_in_with_its_progress(self):
        other = self.base / '别的电脑' / '工程'
        for folder in (other / '第1话', other / '同名章节 (2)' / '第1话'):
            page(folder / '1.png')
            (folder / launch.MARKER).write_text(json.dumps({'complete': True, 'approvals': {'1': True}}),
                                                encoding='utf-8')
            (folder / 'imgtrans_第1话.json').write_text(
                json.dumps({'pages': {'1.png': [{'text': ['原'], 'translation': '译'}]}, 'image_info': {}},
                           ensure_ascii=False), encoding='utf-8')

        folders = self.drop(other)

        self.assertEqual(len(folders), 2)
        for folder in folders:
            self.assertTrue(folder.is_relative_to(self.library))
            state = launch.read(folder / launch.MARKER)
            self.assertEqual((state['complete'], state['approvals'], state['group_name']), (True, {'1': True}, '工程'))
            self.assertIn('译', (folder / f'imgtrans_{folder.name}.json').read_text(encoding='utf-8'))
        # The originals stay as they were.
        self.assertTrue((other / '第1话' / launch.MARKER).is_file())

    def test_folders_inside_a_chapter_are_not_chapters(self):
        folder = self.drop(self.volume('甲', ('第1话',)) / '第1话')[0]
        (folder / 'result').mkdir()
        folders, errors = launch.import_inputs([folder / 'result'])
        self.assertEqual(folders, [])
        self.assertIn('请拖入「工程」里的章节文件夹', errors[0])

    def test_rows_and_chapters_move_within_their_place(self):
        a, b, c, d = map(Path, 'abcd')
        chapters = ChapterList([Row('一', [a]), Row('卷', [b, c]), Row('二', [d])])
        chapters.move_row(0, 3)
        self.assertEqual([row.name for row in chapters.rows], ['卷', '二', '一'])
        chapters.move_row(2, 0)
        chapters.move_chapter(1, 1, 0)
        self.assertEqual(chapters.folders(), [a, c, b, d])
        chapters.remove([c, b])
        self.assertEqual([row.name for row in chapters.rows], ['一', '二'])

    def test_a_briefly_locked_list_file_is_written_again(self):
        data = ChapterList().to_json()
        with mock.patch.object(chapter_list.time, 'sleep'):
            with mock.patch.object(chapter_list, 'write', side_effect=[PermissionError(13, '拒绝访问'), None]) as write:
                chapter_list.write_data(data)
            self.assertEqual(write.call_count, 2)
            # A file that stays locked reports the error and leaves no temporary file behind.
            chapter_list.LIST_FILE.parent.mkdir(parents=True, exist_ok=True)
            chapter_list.LIST_FILE.with_suffix('.tmp').write_text('{}', encoding='utf-8')
            with mock.patch.object(chapter_list, 'write', side_effect=PermissionError(13, '拒绝访问')):
                with self.assertRaises(PermissionError):
                    chapter_list.write_data(data)
            self.assertFalse(chapter_list.LIST_FILE.with_suffix('.tmp').exists())

    def test_removed_chapters_go_back_where_they_were(self):
        a, b, c, d = map(Path, 'abcd')
        chapters = ChapterList([Row('一', [a]), Row('卷', [b, c]), Row('二', [d])], {c: '番外'})
        records = chapters.take([a, c])
        self.assertEqual(([row.name for row in chapters.rows], chapters.titles), (['卷', '二'], {}))
        chapters.move_row(1, 0)
        # A chapter dropped back in the meantime is not listed twice.
        chapters.rows[1].chapters.append(c)

        self.assertEqual(chapters.put_back(records), [a])
        self.assertEqual([(row.name, row.chapters) for row in chapters.rows],
                         [('一', [a]), ('二', [d]), ('卷', [b, c])])
        self.assertEqual(chapters.titles, {})


if __name__ == '__main__':
    unittest.main()
