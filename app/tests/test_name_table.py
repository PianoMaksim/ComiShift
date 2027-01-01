"""Person names of a chapter: finding them, confirming them in the table, and what confirming changes."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
os.environ.setdefault('BT_PORTABLE_TOOLS', str(TOOLS))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(TOOLS))

from PIL import Image  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication, QMessageBox, QPushButton, QStyleOptionViewItem  # noqa: E402

import launch  # noqa: E402
import name_table  # noqa: E402
from name_table import Memory, Person  # noqa: E402
from ballontranslator.ui import portable_chapter_ui  # noqa: E402
from ballontranslator.ui.names_table import (  # noqa: E402
    CHANGE, JA, NAMES, NOW, PICK, SENTENCES, STATUS, ZH, NamesTable,
)
from ballontranslator.ui.portable_chapter_ui import PortableChapter  # noqa: E402
from ballontranslator.ui.portable_workspace import THEMES, ChapterDetail  # noqa: E402

RICH = '<html><head><style>p {{ }}</style></head><body style="font-family:\'x\';"><p><span>{}</span></p></body></html>'
# Page, source, translation: 夢子 with and without an honorific, a full name, a role word, a name seen once.
TEXT = (
    ('1.png', '夢子ちゃんが来た', '梦子酱来了'),
    ('1.png', '夢子は元気だ', '梦子很精神'),
    ('1.png', 'お客さんですか', '是客人吗'),
    ('1.png', '宇佐美みくさんですね', '是宇佐美未来小姐吧'),
    ('2.png', '私は宇佐美みくです', '我是宇佐美未来'),
    ('2.png', '夢子、こっち', '梦子，这边'),
    ('2.png', '山田が言った', '山田说了'),
    ('2.png', 'みくさんも来て', '未来小姐也来吧'),
    ('2.png', 'みくは優しい', '未来很温柔'),
)


class ChapterCase(unittest.TestCase):
    """A chapter on disk, with the names file kept apart from the real one."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.names_file = self.base / 'config' / '人名表.json'
        patch = mock.patch.object(name_table, 'NAMES_FILE', self.names_file)
        patch.start()
        self.addCleanup(patch.stop)
        self.folder = self.chapter('第1话', TEXT)

    def chapter(self, title: str, text: tuple) -> Path:
        folder = self.base / '工程' / title
        folder.mkdir(parents=True)
        pages: dict[str, list] = {}
        for page, source, translation in text:
            pages.setdefault(page, []).append(
                {'text': [source], 'translation': translation, 'rich_text': RICH.format(translation)})
        for page in pages:
            Image.new('RGB', (20, 30), 'white').save(folder / page)
        data = {'pages': pages, 'image_info': {page: {'finish_code': 15} for page in pages}}
        (folder / f'imgtrans_{title}.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        launch.write(folder / launch.MARKER, {'complete': True})
        return folder

    def translations(self, folder: Path) -> list[str]:
        return [line.translation for line in name_table.chapter_lines(folder)]

    def glossary_mappings(self, folder: Path) -> str:
        """Preserve the original assertions on exact mappings and notes, excluding ownership comments."""
        text = (folder / '术语表.txt').read_text(encoding='utf-8')
        return name_table.managed_glossary_view(text)[0]

    def found(self, folder: Path) -> dict[str, name_table.Name]:
        return {name.ja: name for name in name_table.read_names(folder)[2]}


class FindNamesTests(ChapterCase):

    def test_names_are_found_without_their_honorific_and_with_how_the_chapter_translates_them(self) -> None:
        names = self.found(self.folder)

        self.assertEqual(set(names), {'夢子', '宇佐美', 'みく', '山田'})
        yumeko = names['夢子']
        self.assertEqual((yumeko.forms, len(yumeko.lines), yumeko.before), (['夢子ちゃん'], 3, '梦子'))
        self.assertTrue(yumeko.likely and yumeko.sure and yumeko.asks)
        # A surname and the given name after it are one person, each with its own half of the translation.
        self.assertEqual((names['宇佐美'].before, names['みく'].before), ('宇佐美', '未来'))
        self.assertEqual(names['宇佐美'].person, names['みく'].person)
        self.assertNotEqual(names['宇佐美'].person, yumeko.person)
        # Seen once and without an honorific: kept apart as probably not a name, with no translation found.
        self.assertEqual((names['山田'].likely, names['山田'].asks, names['山田'].before), (False, False, ''))

    def test_dictionary_parts_of_a_known_name_do_not_create_a_second_person(self) -> None:
        for full, part in (('ユミカ', 'ミカ'), ('優太郎', '太郎'), ('真理奈', '理奈')):
            with self.subTest(full=full):
                memory = Memory([Person({full: '甲'}), Person({part: '乙'})])
                lines = [name_table.Line('1.png', 1, full + 'さんが来た', '甲来了'),
                         name_table.Line('1.png', 2, full + 'はどこ？', '甲在哪里？')]
                names = name_table.find_names(lines, memory)
                self.assertEqual([(n.ja, n.lines) for n in names], [(full, [0, 1])])
                self.assertEqual(name_table.undecided_names(lines, names, {}), 0)
                lines.append(name_table.Line('2.png', 1, full + 'さんと' + part + 'さん', '甲和乙'))
                found = {n.ja: n.lines for n in name_table.find_names(lines, memory)}
                self.assertEqual(found, {full: [0, 1, 2], part: [2]})

    def test_confirmed_names_are_history_and_rejected_words_are_left_out(self) -> None:
        memory = Memory([Person({'夢子': '梦子'}, '第0话'), Person({'宇佐美': '兔美'}, '第0话')], {'山田'})
        names = {name.ja: name for name in name_table.find_names(name_table.chapter_lines(self.folder), memory)}

        self.assertNotIn('山田', names)
        self.assertEqual((names['夢子'].known, names['夢子'].differs, names['夢子'].asks), ('梦子', False, False))
        # The chapter says 宇佐美 where 兔美 was confirmed: that is something to decide.
        self.assertEqual((names['宇佐美'].known, names['宇佐美'].before), ('兔美', '宇佐美'))
        self.assertTrue(names['宇佐美'].differs and names['宇佐美'].asks)
        self.assertIsNone(names['みく'].known)

    def test_a_remembered_name_inside_a_longer_name_is_not_found_there(self) -> None:
        # 美子 was 佳子. 久美子 is someone else: a chapter with only her has no 美子 to ask about.
        memory = Memory([Person({'美子': '佳子'}, '第1话')])
        folder = self.chapter('第2话', (('1.png', '久美子さんが来た', '久美子来了'), ('1.png', '久美子は？', '久美子呢？')))
        self.assertNotIn('美子', [name.ja for name in name_table.find_names(name_table.chapter_lines(folder), memory)])
        # With both of them, 美子 is counted only where she is written as herself.
        folder = self.chapter('第3话', (('1.png', '久美子さんが来た', '久美子来了'), ('1.png', '美子さん、おはよう', '佳子，早上好')))
        names = {name.ja: name for name in name_table.find_names(name_table.chapter_lines(folder), memory)}
        self.assertEqual((names['美子'].lines, names['久美子'].lines), ([1], [0]))


class ConfirmNamesTests(ChapterCase):

    def confirm(self, confirmed: dict, people: dict, rejected: frozenset = frozenset(), folder: Path = None,
                glossary: str = None) -> name_table.Outcome:
        folder = folder or self.folder
        _, lines, names, _ = name_table.read_names(folder)
        approved = frozenset(row.key for row in name_table.build_preview(lines, names, confirmed) if row.can_apply)
        return name_table.confirm_names(folder, folder.name, lines, names, confirmed, people, set(rejected), glossary,
                                        approved=approved)

    def test_only_what_was_confirmed_is_written_to_the_names_file(self) -> None:
        before = self.translations(self.folder)
        self.assertFalse(self.names_file.exists())

        outcome = self.confirm({'夢子': '梦子'}, {'夢子': 1}, frozenset({'山田'}))

        saved = json.loads(self.names_file.read_text(encoding='utf-8'))
        self.assertEqual(saved['人名'], [{'名字': {'夢子': '梦子'}, '首次出现': '第1话'}])
        self.assertEqual(saved['不是人名'], ['山田'])
        # 宇佐美 and みく were found too but not confirmed: they are nowhere in the file.
        self.assertNotIn('宇佐美', self.names_file.read_text(encoding='utf-8'))
        # The name is as the chapter has it: no translation changes, only its glossary gets the name.
        self.assertEqual((outcome.pages, outcome.sentences, outcome.unreplaced), ([], 0, []))
        self.assertEqual(self.translations(self.folder), before)
        self.assertEqual(self.glossary_mappings(self.folder), '夢子->梦子 #人名\n')
        self.assertEqual(set(self.found(self.folder)), {'夢子', '宇佐美', 'みく'})

    def test_a_changed_name_is_replaced_in_the_translations_and_the_saved_rich_text(self) -> None:
        project = self.folder / 'imgtrans_第1话.json'
        original = project.read_bytes()

        outcome = self.confirm({'夢子': '由梅子', '宇佐美': '宇佐美', 'みく': '美久'}, {'夢子': 1, '宇佐美': 2, 'みく': 2})

        self.assertEqual(self.translations(self.folder), [
            '由梅子酱来了', '由梅子很精神', '是客人吗', '是宇佐美美久小姐吧', '我是宇佐美美久', '由梅子，这边', '山田说了',
            '美久小姐也来吧', '美久很温柔'])
        pages = json.loads(project.read_text(encoding='utf-8'))['pages']
        self.assertEqual(pages['1.png'][0]['rich_text'], RICH.format('由梅子酱来了'))
        self.assertEqual(pages['1.png'][2]['rich_text'], RICH.format('是客人吗'))
        self.assertEqual((outcome.pages, outcome.sentences, outcome.unreplaced), (['1.png', '2.png'], 7, []))
        # The project as it was before the change is kept beside it.
        self.assertEqual((self.folder / 'imgtrans_第1话.json.改名前').read_bytes(), original)
        people = json.loads(self.names_file.read_text(encoding='utf-8'))['人名']
        self.assertEqual([person['名字'] for person in people], [{'夢子': '由梅子'}, {'宇佐美': '宇佐美', 'みく': '美久'}])
        self.assertEqual(self.glossary_mappings(self.folder),
                         '夢子->由梅子 #人名\n宇佐美->宇佐美 #人名，和 みく 是同一个人\nみく->美久 #人名，和 宇佐美 是同一个人\n')

    def test_sentences_a_changed_name_cannot_be_replaced_in_are_listed_to_check(self) -> None:
        # A name whose translation in the chapter could not be found, and one written across two spans.
        project = self.folder / 'imgtrans_第1话.json'
        data = json.loads(project.read_text(encoding='utf-8'))
        data['pages']['1.png'][1]['rich_text'] = RICH.format('梦</span><span>子很精神')
        project.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        report = self.folder / launch.LAYOUT_REPORT
        launch.write(report, {'1.png': [{'文字框': 2, '请检查': ['文字可能超出排版区域']}], '人工标记': {}})

        outcome = self.confirm({'夢子': '由梅子', '山田': '山本'}, {'夢子': 1, '山田': 3})

        self.assertEqual(outcome.unreplaced, [('1.png', 2, '夢子', '由梅子'), ('2.png', 3, '山田', '山本')])
        self.assertEqual(self.translations(self.folder)[:2], ['由梅子酱来了', '梦子很精神'])
        saved = launch.read(report)
        # Name notes are independent of the layout report so a later render cannot erase them.
        self.assertEqual(saved['1.png'], [{'文字框': 2, '请检查': ['文字可能超出排版区域']}])
        self.assertNotIn('2.png', saved)
        self.assertEqual(saved['人工标记'], {})
        status = launch.chapter_status(self.folder, {'imgsave_ext': '.png', 'intermediate_imgsave_ext': '.png'})
        self.assertIn(('2.png', 3, '人名没改：山田 → 山本'), status['found'])
        # Page 1 also has a layout note; page 2 is listed for its names alone.
        self.assertEqual((status['review'], status['name_pages']), (['1.png', '2.png'], ['2.png']))

    def test_a_name_seen_in_two_sentences_only_is_not_replaced_on_a_guess(self) -> None:
        folder = self.chapter('第2话', (('1.png', 'ミカさんですね', '是美香小姐吧'), ('1.png', 'ミカさんは', '是美香小姐呢')))
        name = self.found(folder)['ミカ']
        # Both sentences share more than the name, and nothing tells where the name ends.
        self.assertEqual((name.before, name.sure), ('是美香小姐', False))

        outcome = self.confirm({'ミカ': '米卡'}, {'ミカ': 1}, folder=folder)

        self.assertEqual(self.translations(folder), ['是美香小姐吧', '是美香小姐呢'])
        self.assertEqual([place[:2] for place in outcome.unreplaced], [('1.png', 1), ('1.png', 2)])

    def test_a_kanji_name_whose_translation_may_be_longer_is_not_replaced_on_a_guess(self) -> None:
        # 夢子 is 由梅子 here. Two characters like the name are found, but 由 before them every time leaves it open
        # where the translation begins.
        folder = self.chapter('第3话', (('1.png', '夢子ちゃん、おはよう', '由梅子，早上好'),
                                        ('1.png', '夢子は元気だね', '由梅子很精神呢'), ('1.png', '夢子はどこ', '由梅子在哪里')))
        name = self.found(folder)['夢子']
        self.assertEqual((name.before, name.sure), ('梅子', False))

        outcome = self.confirm({'夢子': '美香'}, {'夢子': 1}, folder=folder)

        self.assertEqual(self.translations(folder), ['由梅子，早上好', '由梅子很精神呢', '由梅子在哪里'])
        self.assertEqual(len(outcome.unreplaced), 3)

    def test_an_honorific_or_the_rest_of_a_full_name_beside_a_name_every_time_leaves_it_certain(self) -> None:
        folder = self.chapter('第4话', (
            ('1.png', '夢子ちゃんですね', '是梦子酱吧'), ('1.png', '夢子ちゃんが来た', '梦子酱来了'),
            ('1.png', '加賀園子さんですね', '是加贺园子小姐吧'), ('1.png', '加賀園子が来た', '加贺园子来了')))
        names = self.found(folder)

        self.assertEqual([(names[ja].before, names[ja].sure) for ja in ('夢子', '加賀', '園子')],
                         [('梦子', True), ('加贺', True), ('园子', True)])

    def test_an_unreadable_names_file_is_kept_and_stops_the_change(self) -> None:
        self.names_file.parent.mkdir(parents=True)
        self.names_file.write_text('{"人名": [', encoding='utf-8')
        before = self.translations(self.folder)

        with self.assertRaises(ValueError):
            self.confirm({'夢子': '由梅子'}, {'夢子': 1})

        self.assertEqual(self.names_file.read_text(encoding='utf-8'), '{"人名": [')
        self.assertEqual(self.translations(self.folder), before)
        self.assertFalse((self.folder / '术语表.txt').exists())

    def test_entries_of_the_names_file_that_cannot_be_understood_are_skipped(self) -> None:
        self.names_file.parent.mkdir(parents=True)
        self.names_file.write_text(json.dumps({'version': 9, '人名': [
            {'名字': {'夢子': '梦子', '空': ''}}, '乱写的', {'名字': ['不是字典']}], '不是人名': ['山田', 3]}), encoding='utf-8')

        with self.assertLogs(name_table.LOGGER, 'WARNING'):
            memory = name_table.load_memory()

        self.assertEqual((memory.translations(), memory.rejected), ({'夢子': '梦子'}, {'山田'}))

    def test_confirmed_names_go_into_a_later_chapters_glossary_before_it_is_translated(self) -> None:
        self.confirm({'夢子': '梦子', '宇佐美': '宇佐美', 'みく': '未来'}, {'夢子': 1, '宇佐美': 2, 'みく': 2})
        later = self.chapter('第2话', (('1.png', '夢子が走る', ''), ('1.png', 'みくちゃん！', '')))
        (later / '术语表.txt').write_text('学園->学院\nみく->美久\n', encoding='utf-8')

        with mock.patch.object(launch, 'ROOT', self.base), mock.patch.object(launch, 'STAGE_STOP', self.base / 'stop'):
            (self.base / 'cache').mkdir()
            launch.prepare_stage(later, 8, ['1.png'], {'module': {}})

        # Only the names this chapter's text has, and the chapter's own line for a name stays.
        self.assertEqual(self.glossary_mappings(later), '学園->学院\nみく->美久\n夢子->梦子 #人名\n')

        # Names that cannot be read never stop the translation stage.
        self.names_file.write_text('[', encoding='utf-8')
        with mock.patch.object(launch, 'ROOT', self.base), mock.patch.object(launch, 'STAGE_STOP', self.base / 'stop'), self.assertLogs(launch.__name__, 'WARNING'):
            launch.prepare_stage(later, 8, ['1.png'], {'module': {}})


class NamesTableTests(ChapterCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def table(self, memory: Memory = None) -> NamesTable:
        lines = name_table.chapter_lines(self.folder)
        names = name_table.find_names(lines, memory or Memory())
        dialog = NamesTable('第1话', lines, names, '学園->学院\n', THEMES[False])
        self.addCleanup(dialog.deleteLater)
        return dialog

    def row(self, dialog: NamesTable, ja: str) -> int:
        return next(row for row in dialog.name_rows() if dialog.table.item(row, JA).text() == ja)

    def test_legacy_name_cleanup_lists_exact_rows_defaults_to_keep_and_only_stages_a_deletion(self) -> None:
        known = name_table.Name('夢子', known='梦子', before='梦子')
        name_table.save_memory(Memory([Person({'夢子': '梦子', 'ユメ': '小梦'})]))
        legacy = '夢子->梦子 #人名，和 ユメ 是同一个人'
        text = '学園->学院\n' + legacy + '\n'
        path = self.folder / '术语表.txt'
        path.write_text(text, encoding='utf-8')
        for answer, expected in ((QMessageBox.StandardButton.No, None),
                                 (QMessageBox.StandardButton.Yes, '学園->学院\n')):
            dialog = NamesTable('本章', [], [known], name_table.GlossarySource.read(self.folder), THEMES[False])
            self.addCleanup(dialog.deleteLater)
            dialog.table.selectRow(self.row(dialog, '夢子'))
            dialog.on_reject()
            with mock.patch.object(QMessageBox, 'question', return_value=answer) as question:
                dialog.accept()
            self.assertIn(legacy, question.call_args.args[2])
            self.assertEqual(question.call_args.args[4], QMessageBox.StandardButton.No)
            self.assertEqual((dialog.decision.rejected, dialog.decision.glossary), ({'夢子'}, expected))
            self.assertEqual(path.read_text('utf-8'), text)
            if answer == QMessageBox.StandardButton.Yes:
                updated = text.replace(' #人名，和 ユメ 是同一个人', ' #编辑器里手写的备注')
                path.write_bytes(updated.encode())
                with self.assertRaisesRegex(OSError, '术语表.txt.*别处'):
                    name_table.confirm_names(self.folder, '本章', [], [known], {}, {}, {'夢子'}, expected,
                                             original_glossary=dialog.decision.original_glossary)
                self.assertEqual(path.read_bytes(), updated.encode())
                self.assertIn('夢子', name_table.load_memory().translations())

    def test_signed_rows_and_hand_edits_never_offer_legacy_cleanup(self) -> None:
        name_table.save_memory(Memory([Person({'夢子': '梦子'})]))
        old = '夢子->梦子 #人名\n'
        signed = name_table.glossary_with_names('', {'夢子': ('梦子', '人名')})
        known = name_table.Name('夢子', known='梦子', before='梦子')
        for initial, edited in ((old, old.replace('梦子 #', '小梦 #')),
                                (old, old.replace('人名', '人名，保留备注')),
                                (signed, signed), ('学園->学院\n', old)):
            dialog = NamesTable('本章', [], [known], initial, THEMES[False])
            self.addCleanup(dialog.deleteLater)
            dialog.glossary.setPlainText(name_table.managed_glossary_view(edited)[0])
            dialog.table.selectRow(self.row(dialog, '夢子'))
            dialog.on_reject()
            with mock.patch.object(QMessageBox, 'question') as question:
                dialog.accept()
            question.assert_not_called()
            self.assertEqual(dialog.decision.glossary, None if edited == initial else edited)

    def test_terms_editor_hides_records_preserves_unedited_ownership_and_cancel_writes_nothing(self) -> None:
        from ballontranslator.modules.context.glossary import auto_name_marker
        name, other = '夢子->梦子 #人名', '美香->美香 #人名'
        manual = '# 作者注\n学園->学院\n'
        previous = manual + auto_name_marker(name) + '\n' + name + '\n' + auto_name_marker(other) + '\n' + other + '\n'
        latest = name_table.glossary_with_names(manual, {'夢子': ('梦子', '人名'), '美香': ('美香', '人名')})
        for raw in (previous, latest):
            path = self.folder / '术语表.txt'
            path.write_text(raw, encoding='utf-8')
            visible = manual + name + '\n' + other + '\n'
            for cancel in (True, False):
                dialog = NamesTable('本章', [], [], raw, THEMES[False])
                self.addCleanup(dialog.deleteLater)
                self.assertEqual(dialog.glossary.toPlainText(), visible)
                edited = visible.replace('梦子 #人名', '小梦 #自己的备注') + '東京->东京\n'
                dialog.glossary.setPlainText(edited)
                if cancel:
                    dialog.reject()
                    self.assertIsNone(dialog.decision)
                else:
                    dialog.accept()
                    self.assertEqual(name_table.managed_glossary_view(dialog.decision.glossary), (edited, {other}))
                    self.assertTrue(dialog.decision.glossary.startswith(edited))
                self.assertEqual(path.read_text('utf-8'), raw)

    def test_corrupt_old_footer_stays_off_the_terms_tab_and_does_not_offer_to_erase_unverified_names(self) -> None:
        name = '夢子->梦子 #人名'
        visible = name + '\n# 校对人自己的备注\n学園->学院\n'
        raw = (name + '\n# Crimson Comics 自动人名原稿（只需在上方编辑术语；这里供程序核对手写修改）\n'
               '# 原稿：' + name + '\n# 校对人自己的备注\n学園->学院\n# 自动人名原稿结束；整段校验值：已损坏\n')
        path = self.folder / '术语表.txt'
        path.write_text(raw, encoding='utf-8')
        name_table.save_memory(Memory([Person({'夢子': '梦子'})]))
        dialog = NamesTable('本章', [], [name_table.Name('夢子', known='梦子', before='梦子')], raw, THEMES[False])
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.glossary.toPlainText(), visible)
        dialog.table.selectRow(self.row(dialog, '夢子'))
        dialog.on_reject()
        with mock.patch.object(QMessageBox, 'question') as ask:
            dialog.accept()
        ask.assert_not_called()
        self.assertIsNone(dialog.decision.glossary)
        self.assertEqual(path.read_text('utf-8'), raw)

    def shows(self, dialog: NamesTable, row: int) -> str:
        """The 以后译成 cell as it is drawn: an empty one shows what it keeps."""
        option = QStyleOptionViewItem()
        dialog.table.itemDelegateForColumn(ZH).initStyleOption(option, dialog.table.model().index(row, ZH))
        return option.text

    def sentence_rows(self, dialog: NamesTable) -> dict[tuple[str, int], int]:
        return {key: row for row in range(dialog.sentences.rowCount()) if (key := dialog.key_of(row)) is not None}

    def test_names_to_decide_come_first_and_what_is_ticked_to_begin_with(self) -> None:
        dialog = self.table(Memory([Person({'夢子': '梦子'}, '第0话')]))
        table = dialog.table

        # New names first, then the confirmed one this chapter agrees with; words seen once under a fold.
        self.assertEqual([table.item(row, JA).text() for row in dialog.name_rows()], ['宇佐美', 'みく', '夢子', '山田'])
        ticked = {table.item(row, JA).text(): table.item(row, JA).checkState() == Qt.CheckState.Checked
                  for row in dialog.name_rows()}
        # みく shares no character with 未来: only the repeated wording points to it, so it waits for a tick.
        self.assertEqual(ticked, {'宇佐美': True, 'みく': False, '山田': False, '夢子': True})
        self.assertEqual(table.item(self.row(dialog, 'みく'), NOW).text(), '待确认 · 未来（推测） · 出现 4 次')
        self.assertEqual(table.item(self.row(dialog, '山田'), NOW).text(), '没找到 · 出现 1 次')
        once = self.row(dialog, '山田')
        self.assertTrue(table.isRowHidden(once))
        dialog.on_cell_clicked(dialog.fold_row(), 0)
        self.assertFalse(table.isRowHidden(once))
        # The surname and given name are one person; a person with one name says nothing of it.
        self.assertIn('和「みく」是同一个人', table.item(self.row(dialog, '宇佐美'), STATUS).text())
        self.assertEqual(table.item(self.row(dialog, '夢子'), STATUS).text(), '一致，不用改')
        self.assertEqual(dialog.next_button.text(), '下一步：核对 5 句')

    def test_opening_and_accepting_the_table_does_not_confirm_a_nested_name(self) -> None:
        folder = self.chapter('第2话', (('1.png', 'ユミカさんが来た', '由美加来了'),
                                       ('1.png', 'ユミカはどこ？', '你见过由美加吗？')))
        memory = Memory([Person({'ミカ': '美香'}), Person({'ユミカ': '由美加'})])
        lines = name_table.chapter_lines(folder)
        dialog = NamesTable('第2话', lines, name_table.find_names(lines, memory), '', THEMES[False])
        self.addCleanup(dialog.close)
        decision = dialog.collect()
        self.assertEqual(decision.confirmed, {'ユミカ': '由美加'})
        planned = name_table.plan_name_glossary(folder, lines, memory, decision.confirmed, decision.rejected)
        self.assertEqual(name_table.managed_glossary_view(planned)[0], 'ユミカ->由美加 #人名\n')

    def test_keeping_a_translation_needs_nothing_typed(self) -> None:
        dialog = self.table(Memory([Person({'夢子': '梦子'}, '第0话')]))
        table = dialog.table
        yumeko = self.row(dialog, '夢子')
        self.assertEqual((table.item(yumeko, ZH).text(), self.shows(dialog, yumeko)), ('', '不变 · 梦子'))
        self.assertEqual(self.shows(dialog, self.row(dialog, '山田')), '双击填写')
        table.item(yumeko, ZH).setText('由梅子')
        self.assertEqual(table.item(yumeko, STATUS).text(), '3 句可改 · 以前记的是「梦子」')
        self.assertEqual(dialog.next_button.text(), '下一步：核对 3 句')
        # Typing the kept translation, or clearing the cell, is 不变 again.
        for typed in (' 梦子 ', ''):
            table.item(yumeko, ZH).setText('由梅子')
            table.item(yumeko, ZH).setText(typed)
            self.assertEqual((table.item(yumeko, ZH).text(), self.shows(dialog, yumeko)), ('', '不变 · 梦子'))
            self.assertEqual(table.item(yumeko, STATUS).text(), '一致，不用改')
        # A guessed translation is kept the same way once it is ticked.
        table.item(self.row(dialog, 'みく'), JA).setCheckState(Qt.CheckState.Checked)

        dialog.only_names.click()

        self.assertEqual(dialog.decision.confirmed, {'夢子': '梦子', '宇佐美': '宇佐美', 'みく': '未来'})
        self.assertEqual((dialog.decision.shown, dialog.decision.approved), ([], frozenset()))

    def test_saving_hands_back_only_the_ticked_rows_and_sentences(self) -> None:
        dialog = self.table()
        table = dialog.table
        table.item(self.row(dialog, '宇佐美'), JA).setCheckState(Qt.CheckState.Unchecked)
        # Typing a translation ticks the row and says what saving will change.
        once = self.row(dialog, '山田')
        table.item(once, ZH).setText('山本')
        self.assertEqual(table.item(once, JA).checkState(), Qt.CheckState.Checked)
        self.assertEqual(table.item(once, STATUS).text(), '1 句要你看')
        yumeko = self.row(dialog, '夢子')
        table.item(yumeko, ZH).setText('由梅子')
        self.assertEqual(table.item(yumeko, STATUS).text(), '3 句可改')
        # A typed row for a name the search missed.
        dialog.on_add()
        added = table.currentRow()
        table.item(added, JA).setText('ゆめ')
        table.item(added, ZH).setText('小梦')
        table.clearSelection()
        for row in (yumeko, added):
            table.selectRow(row) if row == yumeko else table.selectionModel().select(
                table.model().index(row, 0), table.selectionModel().SelectionFlag.Select | table.selectionModel().SelectionFlag.Rows)
        dialog.on_same()
        self.assertIn('和「ゆめ」是同一个人', table.item(yumeko, STATUS).text())

        dialog.accept()

        # Step two lists the sentences under their change of names: the sure ones ticked, one to look at.
        self.assertIsNone(dialog.decision)
        self.assertEqual(dialog.stack.currentIndex(), SENTENCES)
        sentences = dialog.sentences
        rows = self.sentence_rows(dialog)
        self.assertEqual(sentences.item(0, PICK).text(), '夢子：梦子 → 由梅子 · 3 句')
        self.assertEqual(sentences.item(rows[('1.png', 1)], CHANGE).text(), '梦子酱来了\n→ 由梅子酱来了')
        self.assertEqual(sentences.item(rows[('1.png', 1)], PICK).text(), '第 1 页')
        locked = sentences.item(rows[('2.png', 3)], PICK)
        self.assertFalse(locked.flags() & Qt.ItemFlag.ItemIsUserCheckable)
        self.assertIn('要你看', sentences.item(rows[('2.png', 3)], CHANGE).text())
        self.assertEqual(dialog.save_button.text(), '保存，改 3 句')
        sentences.item(rows[('1.png', 2)], PICK).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(sentences.item(0, PICK).checkState(), Qt.CheckState.PartiallyChecked)
        # Back and on again keeps what was typed and ticked.
        dialog.show_names()
        self.assertEqual(table.item(yumeko, ZH).text(), '由梅子')
        dialog.accept()
        self.assertEqual(dialog.save_button.text(), '保存，改 2 句')

        dialog.accept()

        decision = dialog.decision
        # みく's translation is only guessed and nobody ticked it.
        self.assertEqual(decision.confirmed, {'夢子': '由梅子', '山田': '山本', 'ゆめ': '小梦'})
        self.assertEqual(decision.reviewed, {'宇佐美', 'みく'})
        self.assertEqual(decision.people['夢子'], decision.people['ゆめ'])
        self.assertEqual(len(set(decision.people.values())), 2)
        self.assertEqual((decision.rejected, decision.glossary), (set(), None))
        self.assertEqual(decision.approved, {('1.png', 1), ('2.png', 2)})
        self.assertEqual({row.key for row in decision.shown}, {('1.png', 1), ('1.png', 2), ('2.png', 2), ('2.png', 3)})

    def test_a_heading_ticks_its_sentences_and_a_sentence_left_before_starts_unticked(self) -> None:
        lines = name_table.chapter_lines(self.folder)
        names = name_table.find_names(lines, Memory([Person({'夢子': '由梅子'}, '第0话')]))
        previous = {('1.png', 1): {('夢子', '由梅子'): {}}}
        dialog = NamesTable('第1话', lines, names, '', THEMES[True], previous=previous, pages=['1.png', '2.png'])
        self.addCleanup(dialog.deleteLater)
        # Nothing typed: the confirmed name is kept, and the chapter's sentences are changed to it.
        self.assertEqual(dialog.table.item(self.row(dialog, '夢子'), STATUS).text(), '2 句可改 · 上次有 1 句没改')
        dialog.accept()
        sentences = dialog.sentences
        rows = self.sentence_rows(dialog)
        left = sentences.item(rows[('1.png', 1)], PICK)
        self.assertEqual((left.text(), left.checkState()), ('第 1 页 · 上次没改', Qt.CheckState.Unchecked))
        heading = sentences.item(0, PICK)
        self.assertEqual(heading.checkState(), Qt.CheckState.PartiallyChecked)
        heading.setCheckState(Qt.CheckState.Checked)
        self.assertEqual(left.checkState(), Qt.CheckState.Checked)
        heading.setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(dialog.save_button.text(), '暂不改，稍后核对')
        dialog.accept()
        self.assertEqual(dialog.decision.approved, frozenset())

    def test_a_first_translation_only_guessed_waits_for_a_tick(self) -> None:
        # The two sentences have nothing but 学校 in common, so 夢子 is guessed to be 学校.
        folder = self.chapter('第2话', (('1.png', '夢子は学校だ', '她在学校'), ('1.png', '学校の夢子', '学校的那个人')))
        lines = name_table.chapter_lines(folder)
        dialog = NamesTable('第2话', lines, name_table.find_names(lines, Memory()), '', THEMES[False])
        self.addCleanup(dialog.deleteLater)
        table, row = dialog.table, self.row(dialog, '夢子')
        self.assertEqual(table.item(row, NOW).text(), '待确认 · 学校（推测） · 出现 2 次')
        self.assertEqual(table.item(row, JA).checkState(), Qt.CheckState.Unchecked)
        self.assertEqual(table.item(row, STATUS).text(), '译名是推测的，核对没错再勾上')
        # Ticked by hand it is kept like any other; untouched, saving remembers nothing.
        table.item(row, JA).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(table.item(row, STATUS).text(), '一致，不用改')
        table.item(row, JA).setCheckState(Qt.CheckState.Unchecked)
        dialog.accept()
        self.assertIsNone(dialog.decision)

    def test_a_new_name_is_certain_only_when_written_out_whole_and_in_order(self) -> None:
        for ja, said, rows in (
                # A repeated word is not a name, even if it shares one character (子).
                ('みく', '学校（推测）', (('みくちゃんは出かけた', '她去了学校'), ('みくちゃんが帰ってきた', '她从学校回来了'),
                                       ('みくちゃんの家は隣だ', '学校就在她家隔壁'))),
                ('夢子', '孩子（推测）', (('夢子ちゃんを迎えに行く', '她去接孩子。'), ('夢子ちゃんに本を読む', '她给孩子念书。'),
                                       ('夢子ちゃんがそばにいる', '孩子在她身旁。'))),
                # The same characters the other way round, and one character inside a word.
                ('山下', '下山（推测）', (('山下くんが来た', '他下山了'), ('山下くんはいつ', '他什么时候下山'),
                                     ('山下くんは一人で行くと言った', '他说要独自下山'))),
                ('愛', '恋爱（推测）', (('愛ちゃんが来た', '这就是恋爱'), ('愛ちゃんは？', '恋爱呢？'), ('愛ちゃんと話す', '谈恋爱吧'))),
                # Simplified, every character in its place.
                ('鈴蘭', '铃兰', (('鈴蘭ちゃんが来た', '铃兰来了'), ('鈴蘭ちゃんはどこ', '铃兰在哪里'), ('鈴蘭ちゃん、待って', '等等，铃兰')))):
            with self.subTest(ja=ja):
                folder = self.chapter(f'第2话{ja}', tuple(('1.png', source, zh) for source, zh in rows))
                lines = name_table.chapter_lines(folder)
                dialog = NamesTable('第2话', lines, name_table.find_names(lines, Memory()), '', THEMES[False])
                self.addCleanup(dialog.deleteLater)
                row = self.row(dialog, ja)
                self.assertEqual(dialog.table.item(row, NOW).text(), f'待确认 · {said} · 出现 3 次')
                guessed = '推测' in said
                self.assertEqual(dialog.table.item(row, JA).checkState(),
                                 Qt.CheckState.Unchecked if guessed else Qt.CheckState.Checked)
                if guessed:
                    self.assertEqual(dialog.table.item(row, STATUS).text(), '译名是推测的，核对没错再勾上')
                    dialog.accept()
                    self.assertIsNone(dialog.decision)

    def test_a_spelling_guessed_from_this_chapter_waits_for_a_tick_before_it_is_replaced(self) -> None:
        # 夢子 was 梦子. Here the model wrote 小梦 for her each time: a nickname, or someone else.
        folder = self.chapter('第2话', (('1.png', '夢子さん、おはよう', '小梦，早上好。'), ('1.png', '夢子さんはどこ？', '小梦在哪里？'),
                                        ('1.png', '夢子さんが来た', '是小梦来了。')))
        lines = name_table.chapter_lines(folder)
        names = name_table.find_names(lines, Memory([Person({'夢子': '梦子'}, '第1话')]))
        dialog = NamesTable('第2话', lines, names, '', THEMES[False], pages=['1.png'])
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.table.item(self.row(dialog, '夢子'), STATUS).text(), '3 句要你看')
        dialog.accept()
        sentences, rows = dialog.sentences, self.sentence_rows(dialog)
        self.assertEqual(sentences.item(rows[('1.png', 1)], CHANGE).text().splitlines()[1:],
                         ['→ 梦子，早上好。', '要你看：「小梦」是从这一章的译文猜的，不一定是「夢子」，核对后再勾'])
        self.assertEqual([sentences.item(row, PICK).checkState() for row in rows.values()],
                         [Qt.CheckState.Unchecked] * 3)
        # Saved as it comes up, 夢子 stays 梦子 and 小梦 stays in every sentence.
        dialog.accept()
        self.assertEqual((dialog.decision.confirmed, dialog.decision.approved), ({'夢子': '梦子'}, frozenset()))

    def test_another_persons_name_holding_the_old_spelling_is_not_changed(self) -> None:
        # 夢子 was 梦子. Here the model wrote 她 for her, and 玲子小姐 for レイコ in every one of her sentences.
        folder = self.chapter('第2话', (('1.png', '夢子さんはレイコさんに会った', '她见到了玲子小姐。'),
                                        ('1.png', '夢子さんはレイコさんを探している', '她在找玲子小姐。'),
                                        ('1.png', '夢子さんとレイコさんが来た', '她和玲子小姐来了。')))
        lines = name_table.chapter_lines(folder)
        names = name_table.find_names(lines, Memory([Person({'夢子': '梦子'}, '第1话')]))
        dialog = NamesTable('第2话', lines, names, '', THEMES[False], pages=['1.png'])
        self.addCleanup(dialog.deleteLater)
        dialog.accept()
        sentences, rows = dialog.sentences, self.sentence_rows(dialog)
        self.assertEqual(sentences.item(rows[('1.png', 1)], CHANGE).text().splitlines()[1:],
                         ['要你看：「玲子」在レイコ的译名「玲子小姐」里，这句不自动改'])
        self.assertFalse(any(sentences.item(row, PICK).flags() & Qt.ItemFlag.ItemIsUserCheckable for row in rows.values()))
        dialog.accept()
        self.assertEqual((dialog.decision.confirmed, dialog.decision.approved), ({'夢子': '梦子'}, frozenset()))

    def test_a_one_character_old_name_is_left_to_check_in_every_sentence(self) -> None:
        # あい was 爱. Renaming it to 小爱 would make 她爱姐姐 read 她小爱姐姐.
        folder = self.chapter('第2话', (('1.png', 'あいちゃんはお姉ちゃんが好き', '她爱姐姐。'),
                                        ('1.png', 'あいちゃん、大好きだよ', '她爱你。')))
        lines = name_table.chapter_lines(folder)
        names = name_table.find_names(lines, Memory([Person({'あい': '爱'}, '第1话')]))
        dialog = NamesTable('第2话', lines, names, '', THEMES[False], pages=['1.png'])
        self.addCleanup(dialog.deleteLater)
        row = self.row(dialog, 'あい')
        dialog.table.item(row, ZH).setText('小爱')
        self.assertEqual(dialog.table.item(row, STATUS).text(), '2 句要你看 · 以前记的是「爱」')
        dialog.accept()
        sentences, rows = dialog.sentences, self.sentence_rows(dialog)
        self.assertEqual(sentences.item(rows[('1.png', 1)], CHANGE).text().splitlines()[2],
                         '要你看：「爱」只有一个字，这里不一定指人，核对后再勾')
        self.assertEqual([sentences.item(row, PICK).checkState() for row in rows.values()],
                         [Qt.CheckState.Unchecked] * 2)
        # Saved as it comes up, the name is remembered and no sentence is changed.
        dialog.accept()
        self.assertEqual((dialog.decision.confirmed, dialog.decision.approved), ({'あい': '小爱'}, frozenset()))

    def test_a_sentence_whose_old_name_is_also_an_ordinary_word_waits_for_a_tick(self) -> None:
        # みく was 未来 so far. In the first sentence 未来 stands for 将来, and the name became 她.
        folder = self.chapter('第2话', (('1.png', 'みくちゃんは自分の将来を心配している。', '她担心自己的未来。'),
                                        ('1.png', 'みくちゃん、おはよう', '未来酱，早上好')))
        lines = name_table.chapter_lines(folder)
        names = name_table.find_names(lines, Memory([Person({'みく': '未来'}, '第1话')]))
        dialog = NamesTable('第2话', lines, names, '', THEMES[False], pages=['1.png'])
        self.addCleanup(dialog.deleteLater)
        row = self.row(dialog, 'みく')
        dialog.table.item(row, ZH).setText('美久')
        # In the second sentence 酱 right after 未来 shows that it is the person.
        self.assertEqual(dialog.table.item(row, STATUS).text(), '1 句可改 · 1 句要你看 · 以前记的是「未来」')
        dialog.accept()
        sentences, rows = dialog.sentences, self.sentence_rows(dialog)
        doubted = rows[('1.png', 1)]
        self.assertEqual(sentences.item(doubted, CHANGE).text().splitlines(),
                         ['她担心自己的未来。', '→ 她担心自己的美久。', '要你看：「未来」也是常用词，这里不一定指人，核对后再勾'])
        self.assertTrue(dialog.tickable(doubted))
        self.assertEqual([sentences.item(rows[key], PICK).checkState() for key in (('1.png', 1), ('1.png', 2))],
                         [Qt.CheckState.Unchecked, Qt.CheckState.Checked])
        dialog.accept()
        self.assertEqual(dialog.decision.approved, {('1.png', 2)})
        self.assertEqual(dialog.decision.confirmed, {'みく': '美久'})

    def test_a_handwritten_term_the_new_name_disagrees_with_is_named_on_its_row(self) -> None:
        lines = name_table.chapter_lines(self.folder)
        names = name_table.find_names(lines, Memory())
        written = name_table.glossary_with_names('学園->学院\n', {'夢子': ('梦子', '人名')})
        for glossary, warned in ((written, False), ('学園->学院\n夢子->梦子\n', True)):
            with self.subTest(warned=warned):
                dialog = NamesTable('第1话', lines, names, glossary, THEMES[False])
                self.addCleanup(dialog.deleteLater)
                row = self.row(dialog, '夢子')
                dialog.table.item(row, ZH).setText('由梅子')
                status = dialog.table.item(row, STATUS).text()
                # The line the program wrote is rewritten on saving; a handwritten one is kept and wins.
                self.assertEqual('术语表手写的是「梦子」' in status, warned)
                if warned:
                    dialog.show_terms()
                    dialog.glossary.setPlainText('学園->学院\n夢子->由梅子\n')
                    dialog.show_names()
                    self.assertEqual(dialog.table.item(row, STATUS).text(), '3 句可改')

    def test_a_sentence_keeping_one_of_its_names_from_last_time_starts_unticked(self) -> None:
        # Last time 夢子 became 由梅子, and the first sentence was left as it was on purpose.
        folder = self.chapter('第2话', (('1.png', '夢子ちゃんと美久が来た', '梦子酱和美久来了'),
                                        ('1.png', '夢子は元気', '梦子很精神'), ('1.png', '美久さんも', '美久小姐也是')))
        lines = name_table.chapter_lines(folder)
        names = name_table.find_names(lines, Memory([Person({'夢子': '由梅子'}, '第0话')]))
        previous = {('1.png', 1): {('夢子', '由梅子'): {}}}
        dialog = NamesTable('第2话', lines, names, '', THEMES[False], previous=previous, pages=['1.png'])
        self.addCleanup(dialog.deleteLater)
        table = dialog.table
        # Now 美久 changes too: the first sentence is to look at for it, and keeps 夢子 as it was.
        table.item(self.row(dialog, '美久'), ZH).setText('米久')
        self.assertEqual(table.item(self.row(dialog, '美久'), STATUS).text(), '1 句可改 · 1 句要你看')
        self.assertEqual(table.item(self.row(dialog, '夢子'), STATUS).text(), '1 句可改 · 上次有 1 句没改')
        dialog.accept()
        sentences = dialog.sentences
        rows = self.sentence_rows(dialog)
        both = sentences.item(rows[('1.png', 1)], PICK)
        self.assertEqual((both.text(), both.checkState()), ('第 1 页 · 上次没改「夢子」', Qt.CheckState.Unchecked))
        self.assertEqual([sentences.item(rows[key], PICK).checkState() for key in (('1.png', 2), ('1.png', 3))],
                         [Qt.CheckState.Checked] * 2)
        # A tick for a different spelling of 美久 must not override the earlier opt-out for 夢子.
        both.setCheckState(Qt.CheckState.Checked)
        dialog.show_names()
        table.item(self.row(dialog, '美久'), ZH).setText('美玖')
        dialog.accept()
        dialog.rerun_all_button.click()
        for key, text in zip(self.sentence_rows(dialog), ['由梅子和美玖来了', '由梅子很精神', '美玖小姐也是']):
            dialog.show_retranslation(*key, text)
        self.assertNotIn(('1.png', 1), dialog.ticked_keys())
        dialog.accept()
        self.assertEqual(dialog.decision.approved, {('1.png', 2), ('1.png', 3)})

    def test_a_sentence_translated_again_is_offered_ticked_and_handed_back(self) -> None:
        dialog = self.table()
        asked = []
        dialog.retranslate_requested.connect(lambda page, box: asked.append((page, box)))
        dialog.table.item(self.row(dialog, '夢子'), ZH).setText('由梅子')
        dialog.accept()
        rows = self.sentence_rows(dialog)
        sentences = dialog.sentences
        dialog.rerun_buttons[('1.png', 2)].click()
        self.assertEqual(asked, [('1.png', 2)])
        # One at a time, and nothing can be saved or left while it runs.
        self.assertIn('正在重翻…', sentences.item(rows[('1.png', 2)], CHANGE).text())
        self.assertFalse(any(button.isEnabled() for button in dialog.rerun_buttons.values()))
        self.assertFalse(dialog.save_button.isEnabled() or dialog.back_button.isEnabled())
        dialog.show_retranslation('1.png', 1, '不是这一句')
        self.assertNotIn(('1.png', 1), dialog.rewritten)
        dialog.show_retranslation('1.png', 2, None, '模型没有给出译文')
        self.assertIn('重翻没成功：模型没有给出译文', sentences.item(rows[('1.png', 2)], CHANGE).text())
        # Two lines for a box of one: not used, and the suggestion it had stays on offer.
        dialog.rerun_buttons[('1.png', 2)].click()
        dialog.show_retranslation('1.png', 2, '由梅子\n精神十足')
        self.assertEqual(sentences.item(rows[('1.png', 2)], CHANGE).text(),
                         '梦子很精神\n→ 由梅子很精神\n重翻没成功：分行或格式和这个框对不上，没有用上：由梅子 / 精神十足')
        self.assertEqual(sentences.item(rows[('1.png', 2)], PICK).checkState(), Qt.CheckState.Checked)
        self.assertNotIn(('1.png', 2), dialog.rewritten)
        sentences.item(rows[('1.png', 2)], PICK).setCheckState(Qt.CheckState.Unchecked)
        dialog.rerun_buttons[('1.png', 2)].click()
        dialog.show_retranslation('1.png', 2, '由梅子精神十足')
        self.assertEqual(sentences.item(rows[('1.png', 2)], CHANGE).text(), '梦子很精神\n→ 由梅子精神十足（重翻）')
        self.assertEqual(sentences.item(rows[('1.png', 2)], PICK).checkState(), Qt.CheckState.Checked)
        self.assertTrue(dialog.save_button.isEnabled())

        dialog.accept()

        self.assertEqual(dialog.decision.rewritten, {('1.png', 2): '由梅子精神十足'})
        self.assertIn(('1.png', 2), dialog.decision.approved)

    def test_rerun_all_includes_locked_sentences_and_saves_only_checked_previews(self) -> None:
        dialog = self.table()
        dialog.table.item(self.row(dialog, '夢子'), ZH).setText('由梅子')
        dialog.table.item(self.row(dialog, '山田'), ZH).setText('山本')
        dialog.accept()
        rows = self.sentence_rows(dialog)
        first, second, third, locked = rows
        self.assertFalse(dialog.tickable(rows[locked]))
        dialog.sentences.item(rows[second], PICK).setCheckState(Qt.CheckState.Unchecked)
        asked = []
        dialog.retranslate_requested.connect(lambda page, box: asked.append((page, box)))
        dialog.rerun_all_button.click()
        self.assertEqual(asked, [first])
        self.assertIn('1/4', dialog.batch_status.text())
        dialog.show_retranslation(*second, '迟到的结果')
        dialog.accept()
        dialog.show_names()
        self.assertIsNone(dialog.decision)
        self.assertEqual(dialog.stack.currentIndex(), SENTENCES)
        self.assertFalse(dialog.save_button.isEnabled() or dialog.back_button.isEnabled())
        self.assertFalse(any(button.isEnabled() for button in dialog.rerun_buttons.values()))
        dialog.show_retranslation(*first, '由梅子来啦')
        dialog.show_retranslation(*second, '由梅子精神十足')
        dialog.show_retranslation(*third, '由梅子\n来这里')
        self.assertEqual(asked, list(rows))
        self.assertIn('4/4', dialog.batch_status.text())
        self.assertIn('分行或格式', dialog.sentences.item(rows[third], CHANGE).text())
        dialog.show_retranslation(*locked, '山本说')
        self.assertIn('成功 3 句，失败 1 句', dialog.batch_status.text())
        self.assertIn('由梅子精神十足（重翻）', dialog.sentences.item(rows[second], CHANGE).text())
        self.assertEqual(dialog.ticked_keys(), [first, third, locked])
        dialog.sentences.item(rows[first], PICK).setCheckState(Qt.CheckState.Unchecked)
        dialog.save_button.click()
        self.assertEqual(dialog.decision.approved, {third, locked})
        self.assertEqual(dialog.decision.rewritten, {locked: '山本说'})

    def test_stopping_after_this_sentence_keeps_previews_and_previous_opt_outs(self) -> None:
        lines = name_table.chapter_lines(self.folder)
        names = name_table.find_names(lines, Memory([Person({'夢子': '由梅子'}, '第0话')]))
        first = ('1.png', 1)
        dialog = NamesTable('第1话', lines, names, '', THEMES[True], previous={first: {('夢子', '由梅子'): {}}})
        self.addCleanup(dialog.deleteLater)
        dialog.accept()
        asked = []
        dialog.retranslate_requested.connect(lambda page, box: asked.append((page, box)))
        dialog.rerun_all_button.click()
        dialog.show_retranslation(*first, '由梅子来啦')
        dialog.rerun_all_button.click()
        self.assertFalse(dialog.rerun_all_button.isEnabled() or dialog.save_button.isEnabled())
        dialog.show_retranslation('1.png', 2, '由梅子精神十足')
        self.assertEqual(asked, [first, ('1.png', 2)])
        self.assertIn('已停止', dialog.batch_status.text())
        self.assertNotIn(first, dialog.ticked_keys())
        self.assertTrue(dialog.rerun_all_button.isEnabled() and dialog.save_button.isEnabled())
        dialog.accept()
        self.assertEqual(dialog.decision.rewritten, {('1.png', 2): '由梅子精神十足'})

    def test_closing_without_saving_decides_nothing(self) -> None:
        dialog = self.table()
        dialog.table.item(self.row(dialog, '夢子'), ZH).setText('由梅子')
        dialog.accept()
        # Escape on step two goes back a step; on the names it closes.
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        self.assertEqual((dialog.stack.currentIndex(), dialog.result()), (NAMES, 0))
        dialog.reject()
        self.assertIsNone(dialog.decision)

    def test_words_said_not_to_be_names_and_a_rewritten_glossary(self) -> None:
        dialog = self.table()
        table = dialog.table
        table.selectRow(self.row(dialog, 'みく'))
        dialog.on_reject()
        self.assertEqual(table.item(self.row(dialog, 'みく'), JA).checkState(), Qt.CheckState.Unchecked)
        self.assertEqual(table.item(self.row(dialog, 'みく'), STATUS).text(), '不是人名，以后不再提示')
        dialog.show_terms()
        dialog.glossary.setPlainText('学園->学园\n東京->东京')
        dialog.show_names()

        dialog.only_names.click()

        self.assertEqual(dialog.decision.rejected, {'みく'})
        self.assertNotIn('みく', dialog.decision.confirmed)
        self.assertEqual(dialog.decision.glossary, '学園->学园\n東京->东京\n')

    def test_first_confirmation_can_review_a_mixed_chapter_and_keep_the_originals(self) -> None:
        text = tuple(('1.png', '山田ミヤマさん', '山田美山！' if i < 10 else '美山？') for i in range(12))
        folder = self.chapter('略称', text)
        name_table.save_memory(Memory(rejected={'ミヤマ'}))
        data, previous = portable_chapter_ui.read_chapter_names(folder)
        dialog = NamesTable('略称', *data[1:], THEMES[False], previous=previous)
        self.addCleanup(dialog.deleteLater)
        row = self.row(dialog, '山田')
        self.assertIn('待确认', dialog.table.item(row, NOW).text())
        self.assertEqual(dialog.table.item(row, STATUS).text(), '2 句要你看')
        dialog.next_button.click()
        self.assertEqual(dialog.stack.currentIndex(), SENTENCES)
        self.assertEqual(list(dialog.shown), [('1.png', 11), ('1.png', 12)])
        self.assertEqual(dialog.ticked_keys(), [])
        self.assertFalse(any(change.can_apply for change in dialog.shown.values()))
        dialog.keep_button.click()
        decision = dialog.decision
        self.assertEqual(decision.accepted, {('1.png', 11), ('1.png', 12)})
        self.assertEqual(decision.approved, frozenset())
        outcome = name_table.confirm_names(folder, '略称', data[1], data[2], **vars(decision))
        self.assertEqual((outcome.sentences, outcome.retained, outcome.unreplaced), (0, 2, []))
        self.assertEqual(self.translations(folder), [row[2] for row in text])
        data, records = portable_chapter_ui.read_chapter_names(folder)
        self.assertEqual(name_table.undecided_names(data[1], data[2], records), 0)
        reopened = NamesTable('略称', *data[1:], THEMES[False], previous=records)
        self.addCleanup(reopened.deleteLater)
        self.assertEqual(reopened.table.item(self.row(reopened, '山田'), STATUS).text(), '已确认保留原译')
        reopened.next_button.click()
        self.assertEqual(len(reopened.shown), 12)
        self.assertTrue(all(r.reference for r in reopened.shown.values()))
        self.assertFalse(reopened.ticked_keys())
        self.assertTrue(reopened.keep_button.isHidden())

    def test_a_rejected_guess_is_not_a_reviewed_name(self) -> None:
        dialog = self.table()
        dialog.table.selectRow(self.row(dialog, 'みく'))
        dialog.on_reject()
        dialog.next_button.click()
        dialog.save_button.click()
        self.assertEqual(dialog.decision.rejected, {'みく'})
        self.assertFalse(dialog.decision.reviewed)

    def test_first_review_of_consistent_sentences_can_retranslate_only_one(self) -> None:
        dialog = self.table()
        dialog.next_button.click()
        self.assertEqual(dialog.stack.currentIndex(), SENTENCES)
        self.assertTrue(dialog.shown)
        self.assertTrue(all(r.reference for r in dialog.shown.values()))
        self.assertFalse(dialog.ticked_keys())
        key = ('1.png', 1)
        dialog.rerun_buttons[key].click()
        self.assertFalse(dialog.keep_button.isEnabled())
        dialog.show_retranslation(*key, '梦子已经来了。')
        dialog.save_button.click()
        self.assertEqual(dialog.decision.approved, {key})
        out = name_table.confirm_names(self.folder, '第1话', dialog.lines, dialog.names, **vars(dialog.decision))
        self.assertEqual((out.sentences, out.unreplaced), (1, []))
        self.assertEqual(self.translations(self.folder)[0], '梦子已经来了。')

    def test_save_names_only_after_returning_never_applies_previous_picks(self) -> None:
        dialog = self.table()
        dialog.table.item(self.row(dialog, '夢子'), ZH).setText('由梅子')
        dialog.next_button.click()
        self.assertEqual(len(dialog.ticked_keys()), 3)
        dialog.show_names()
        dialog.only_names.click()
        self.assertEqual(dialog.decision.confirmed['夢子'], '由梅子')
        self.assertEqual((dialog.decision.approved, dialog.decision.accepted, dialog.decision.shown),
                         (frozenset(), frozenset(), []))
        before = self.translations(self.folder)
        out = name_table.confirm_names(self.folder, '第1话', dialog.lines, dialog.names, **vars(dialog.decision))
        self.assertEqual(out.sentences, 0)
        self.assertEqual(self.translations(self.folder), before)
        self.assertEqual(name_table.load_memory().translations()['夢子'], '由梅子')

    def test_including_consistent_sentences_does_not_tick_them_or_create_notes(self) -> None:
        dialog = self.table()
        dialog.table.item(self.row(dialog, '夢子'), ZH).setText('由梅子')
        dialog.include_matches.setChecked(True)
        dialog.next_button.click()
        self.assertTrue(any(r.reference for r in dialog.shown.values()))
        self.assertEqual(len(dialog.ticked_keys()), 3)
        rows = self.sentence_rows(dialog)
        dialog.sentences.item(rows['1.png', 1], PICK).setCheckState(Qt.CheckState.Unchecked)
        dialog.keep_button.click()
        self.assertEqual(dialog.decision.approved, {('1.png', 2), ('2.png', 2)})
        self.assertEqual(dialog.decision.accepted, {('1.png', 1)})
        self.assertEqual(dialog.decision.reviewed, {'みく'})
        out = name_table.confirm_names(self.folder, '第1话', dialog.lines, dialog.names, **vars(dialog.decision))
        self.assertEqual((out.sentences, out.retained, out.unreplaced), (2, 1, []))

    def narrow_review_with_draft(self, dialog: NamesTable) -> tuple[str, int]:
        dialog.table.item(self.row(dialog, '夢子'), ZH).setText('由梅子')
        dialog.include_matches.setChecked(True)
        dialog.next_button.click()
        key = next(key for key, r in dialog.shown.items() if r.reference)
        dialog.rerun_buttons[key].click()
        dialog.show_retranslation(*key, '本句新译文')
        dialog.show_names()
        dialog.include_matches.setChecked(False)
        self.assertEqual(dialog.next_button.text(), '下一步：核对 4 句')
        return key

    def test_narrowing_the_review_keeps_the_checked_retranslation_visible(self) -> None:
        dialog = self.table()
        key = self.narrow_review_with_draft(dialog)
        dialog.next_button.click()
        self.assertIn(key, dialog.shown)
        self.assertIn(key, dialog.ticked_keys())
        dialog.save_button.click()
        self.assertEqual(dialog.decision.rewritten, {key: '本句新译文'})

    def test_narrowed_review_counts_only_drafts_for_the_current_choices(self) -> None:
        dialog = self.table()
        key = self.narrow_review_with_draft(dialog)
        name = dialog.table.item(self.row(dialog, '夢子'), ZH)
        name.setText('绫子')
        self.assertEqual(dialog.next_button.text(), '下一步：核对 3 句')
        name.setText('由梅子')
        self.assertEqual(dialog.next_button.text(), '下一步：核对 4 句')
        dialog.show_terms()
        dialog.glossary.setPlainText('学園->学园\n')
        dialog.show_names()
        self.assertEqual(dialog.next_button.text(), '下一步：核对 3 句')
        dialog.next_button.click()
        self.assertEqual(len(dialog.shown), 3)
        self.assertNotIn(key, dialog.shown)

    def test_narrowed_review_excludes_draft_after_splitting_a_person(self) -> None:
        dialog = self.table()
        key = self.narrow_review_with_draft(dialog)
        before = dialog.pending
        dialog.table.selectRow(self.row(dialog, '宇佐美'))
        dialog.on_apart()
        self.assertEqual(dialog.next_button.text(), '下一步：核对 3 句')
        self.assertIn(key, dialog.rewritten)
        dialog.next_button.click()
        self.assertEqual(dialog.pending.confirmed, before.confirmed)
        self.assertNotEqual(dialog.pending.people['宇佐美'], before.people['宇佐美'])
        self.assertEqual(len(dialog.shown), 3)
        self.assertNotIn(key, dialog.shown)

    def test_narrowed_review_excludes_draft_after_rejecting_an_unticked_word(self) -> None:
        dialog = self.table()
        key = self.narrow_review_with_draft(dialog)
        before = dialog.pending
        dialog.table.selectRow(self.row(dialog, 'みく'))
        dialog.on_reject()
        self.assertEqual(dialog.next_button.text(), '下一步：核对 3 句')
        self.assertIn(key, dialog.rewritten)
        dialog.next_button.click()
        self.assertEqual(dialog.pending.confirmed, before.confirmed)
        self.assertEqual(dialog.pending.rejected, {'みく'})
        self.assertEqual(len(dialog.shown), 3)
        self.assertNotIn(key, dialog.shown)

    def test_narrowed_review_keeps_draft_for_equivalent_glossary_edits(self) -> None:
        dialog = self.table()
        dialog.show_terms()
        dialog.glossary.setPlainText('学園->学园\n')
        dialog.show_names()
        key = self.narrow_review_with_draft(dialog)
        dialog.show_terms()
        dialog.glossary.setPlainText('学園->学园')
        dialog.show_names()
        self.assertEqual(dialog.next_button.text(), '下一步：核对 4 句')
        dialog.next_button.click()
        self.assertEqual(len(dialog.shown), 4)
        self.assertIn(key, dialog.ticked_keys())

    def test_narrowing_after_legacy_cleanup_counts_draft_without_prompting_again_on_return(self) -> None:
        memory = Memory([Person({'山田': '山田'})])
        name_table.save_memory(memory)
        lines = name_table.chapter_lines(self.folder)
        terms = '山田->山田 #人名\n'
        dialog = NamesTable('第1话', lines, name_table.find_names(lines, memory), terms, THEMES[False])
        self.addCleanup(dialog.deleteLater)
        dialog.table.selectRow(self.row(dialog, '山田'))
        dialog.on_reject()
        dialog.table.item(self.row(dialog, '夢子'), ZH).setText('由梅子')
        dialog.include_matches.setChecked(True)
        with mock.patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes) as question:
            dialog.next_button.click()
            key = next(key for key, row in dialog.shown.items() if row.reference)
            dialog.rerun_buttons[key].click()
            dialog.show_retranslation(*key, '本句新译文')
            dialog.show_names()
            dialog.include_matches.setChecked(False)
            self.assertEqual(question.call_count, 1)
            self.assertEqual(dialog.glossary.toPlainText(), terms)
            self.assertEqual(dialog.next_button.text(), '下一步：核对 4 句')
            dialog.next_button.click()
            self.assertEqual(question.call_count, 2)
            self.assertEqual(len(dialog.shown), 4)
            self.assertIn(key, dialog.ticked_keys())

    def test_batch_does_not_auto_apply_a_retranslation_over_another_accepted_name(self) -> None:
        lines = [name_table.Line('1.png', 1, '夢子と美久', '梦子和美久')]
        names = [name_table.Name('夢子', [0], before='梦子', known='由梅子', sure=True, person=1),
                 name_table.Name('美久', [0], before='美久', known='美久', sure=True, person=2)]
        key = ('1.png', 1)
        dialog = NamesTable('第1话', lines, names, '', THEMES[False],
                            previous={key: {('夢子', '由梅子'): {'accepted': True}}})
        self.addCleanup(dialog.deleteLater)
        dialog.table.item(self.row(dialog, '美久'), ZH).setText('米久')
        dialog.next_button.click()
        self.assertEqual(dialog.shown[key].after, '梦子和米久')
        dialog.rerun_all_button.click()
        dialog.show_retranslation(*key, '由梅子和米久')
        self.assertNotIn(key, dialog.ticked_keys())
        dialog.rerun_buttons[key].click()
        dialog.show_retranslation(*key, '梦子与米久')
        self.assertIn(key, dialog.ticked_keys())

    def test_typing_the_suggested_translation_confirms_an_unticked_guess(self) -> None:
        dialog = self.table()
        row = self.row(dialog, 'みく')
        table = dialog.table
        self.assertEqual(table.item(row, JA).checkState(), Qt.CheckState.Unchecked)
        table.item(row, ZH).setText('  ')
        self.assertEqual(table.item(row, JA).checkState(), Qt.CheckState.Unchecked)
        table.item(row, ZH).setText(' 未来 ')
        self.assertEqual(table.item(row, ZH).text(), '')
        self.assertEqual(table.item(row, JA).checkState(), Qt.CheckState.Checked)
        dialog.only_names.click()
        self.assertEqual(dialog.decision.confirmed['みく'], '未来')

    def test_pending_label_matches_count_for_unknown_words_and_untranslated_boxes(self) -> None:
        lines = [name_table.Line('1.png', i, '山田さん', t) for i, t in enumerate(['山本', '山本', ' '], 1)]
        lines.extend([name_table.Line('2.png', 1, 'ミヤマさん', '她好呀'),
                      name_table.Line('2.png', 2, 'ミヤマ', '我看见了')])
        previous = {('1.png', i): {('山田', '山田'): {}} for i in (1, 2)}
        lines.extend([name_table.Line('3.png', 1, '太郎さん', ''), name_table.Line('3.png', 2, '太郎', ' ')])
        names = [name_table.Name('山田', [0, 1, 2], before='山本', known='山田'),
                 name_table.Name('ミヤマ', [3, 4]), name_table.Name('太郎', [5, 6])]
        self.assertEqual(name_table.undecided_names(lines, names, previous), 1)
        dialog = NamesTable('第1话', lines, names, '', THEMES[False], previous=previous)
        self.addCleanup(dialog.deleteLater)
        self.assertNotIn('待确认', dialog.table.item(self.row(dialog, '山田'), NOW).text())
        self.assertNotIn('待确认', dialog.table.item(self.row(dialog, '太郎'), NOW).text())
        row = self.row(dialog, 'ミヤマ')
        self.assertIn('待确认', dialog.table.item(row, NOW).text())
        dialog.table.selectRow(row)
        dialog.on_reject()
        self.assertNotIn('待确认', dialog.table.item(row, NOW).text())
        dialog.only_names.click()
        self.assertEqual(dialog.decision.rejected, {'ミヤマ'})

    def test_a_ticked_row_that_cannot_be_kept_keeps_the_table_open(self) -> None:
        dialog = self.table()
        table = dialog.table
        once = self.row(dialog, '山田')
        table.item(once, JA).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(table.item(once, STATUS).text(), '还没填译名')
        with mock.patch.object(QMessageBox, 'warning') as warned:
            dialog.accept()
            self.assertIn('中文译名', warned.call_args.args[2])
            self.assertIsNone(dialog.decision)
            table.item(once, ZH).setText('山->田')
            dialog.accept()
            self.assertIsNone(dialog.decision)
            table.item(once, ZH).setText('山田')
            dialog.glossary.setPlainText('没有箭头的一行')
            dialog.accept()
            self.assertEqual((warned.call_count, dialog.decision), (3, None))


class ChapterNamesTests(ChapterCase):
    """When the table comes up in the chapter view, and what confirming it starts."""

    def setUp(self) -> None:
        super().setUp()
        self.opened = []
        self.detail = mock.Mock()
        self.chapter = SimpleNamespace(
            current=self.folder, names=None, names_reading=self.folder, names_wanted=None, names_shown=set(),
            statuses={self.folder: {'complete': True}}, ui=SimpleNamespace(manual=False, detail=self.detail),
            blocked=lambda folder: False, unavailable=lambda: False, window=None, tasks=set(),
            open_names=lambda: self.opened.append(self.chapter.names[0]))
        self.chapter.on_names_read = PortableChapter.on_names_read.__get__(self.chapter)

    def read(self, error: Exception = None) -> None:
        task = SimpleNamespace(folder=self.folder, error=error, result=None if error else
                               portable_chapter_ui.read_chapter_names(self.folder))
        self.chapter.names_task = task
        self.chapter._take_task = lambda: task
        self.chapter.on_names_read()

    def test_remembered_surname_missing_in_two_boxes_counts_as_one_pending_name(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        text = tuple(('1.png', '山田ミヤマさん', '山田美山！' if i < 10 else '美山？') for i in range(12))
        self.folder = super().chapter('省姓', text)
        name_table.save_memory(Memory([Person({'山田': '山田'})], rejected={'ミヤマ'}))
        self.chapter.current = self.folder
        self.chapter.statuses = {self.folder: {'complete': True}}
        detail = ChapterDetail(None)
        self.addCleanup(detail.deleteLater)
        self.chapter.ui.detail = detail
        self.read()
        self.assertEqual(detail.names_button.text(), '人名表 · 1 个待确认')
        self.assertEqual(self.opened, [self.folder])
        _, lines, names, glossary = self.chapter.names
        # No different surname was inferred. Only the omissions can trigger this reminder.
        surname = next(n for n in names if n.ja == '山田')
        self.assertEqual((surname.before, surname.known), ('山田', '山田'))
        dialog = NamesTable('省姓', lines, names, glossary, THEMES[False], previous=self.chapter.previous_choices)
        self.addCleanup(dialog.deleteLater)
        row = next(i for i in dialog.name_rows() if dialog.table.item(i, JA).text() == '山田')
        self.assertIn('待确认', dialog.table.item(row, NOW).text())
        dialog.next_button.click()
        self.assertEqual(set(dialog.shown), {('1.png', 11), ('1.png', 12)})

    def test_table_comes_up_by_itself_for_a_finished_chapter_with_names_to_confirm(self) -> None:
        self.read()
        self.assertEqual(self.opened, [self.folder])
        # 夢子, 宇佐美 and みく wait; 山田 was seen once and does not count.
        self.detail.show_new_names.assert_called_with(3)

    def names_dialog(self) -> NamesTable:
        self.app = QApplication.instance() or QApplication([])
        dialog = NamesTable(self.folder.name, *self.chapter.names[1:], THEMES[False],
                            previous=self.chapter.previous_choices)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def reopen_chapter(self) -> None:
        # Start with no session-level suppression. The chapter must tell us whether to prompt.
        self.opened.clear()
        self.chapter.names_shown.clear()
        self.chapter.names = self.chapter.previous_choices = None
        self.read()

    def test_step_two_save_clears_reminders_but_the_button_still_opens_all_candidates(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        text = TEXT + (('2.png', 'ミヤマさん', '她好呀'), ('2.png', 'ミヤマ', '我看见了'))
        self.folder = super().chapter('核对', text)
        self.chapter.current = self.folder
        self.chapter.statuses = {self.folder: {'complete': True}}
        detail = ChapterDetail(None)
        self.addCleanup(detail.deleteLater)
        self.chapter.ui.detail = detail
        self.chapter.read_names = lambda _folder: self.read()
        detail.names_button.clicked.connect(lambda: PortableChapter.edit_names(self.chapter))
        self.read()
        self.assertEqual(self.opened, [self.folder])
        self.assertEqual(detail.names_button.text(), '人名表 · 4 个待确认')
        self.assertIs(detail.names_button.property('pending'), True)

        def save(dialog: NamesTable) -> int:
            rows = {dialog.table.item(i, JA).text(): i for i in dialog.name_rows()}
            for ja, hint in [('みく', '推测'), ('ミヤマ', '没找到')]:
                self.assertEqual(dialog.table.item(rows[ja], JA).checkState(), Qt.CheckState.Unchecked)
                self.assertIn(hint, dialog.table.item(rows[ja], NOW).text())
                self.assertIn('待确认', dialog.table.item(rows[ja], NOW).text())
            dialog.next_button.click()
            self.assertEqual(dialog.stack.currentIndex(), SENTENCES)
            self.assertEqual(dialog.save_button.text(), '保存，不改句子')
            dialog.save_button.click()
            return dialog.result()

        # Drive the real dialog without blocking, then run the save task built by open_names.
        self.chapter.window = detail
        detail.titleBar = mock.Mock()
        detail.titleBar.darkModeAction.isChecked.return_value = False
        self.chapter.title = lambda folder: folder.name
        self.chapter.names_rerun = self.chapter.names_helper_wait = None
        self.chapter.retranslate_name_sentence = self.chapter.on_names_confirmed = mock.Mock()
        self.chapter._start_task = mock.Mock()
        with mock.patch.object(NamesTable, 'exec', save), mock.patch.object(portable_chapter_ui, 'BusyNote'):
            PortableChapter.open_names(self.chapter)
        self.chapter._start_task.assert_called_once()
        self.chapter._start_task.call_args.args[0]()
        self.chapter.busy = False
        memory = name_table.load_memory()
        self.assertEqual(memory.translations(), {'夢子': '梦子', '宇佐美': '宇佐美'})
        self.assertFalse(memory.rejected)
        self.assertEqual(self.translations(self.folder), [row[2] for row in text])
        self.read()
        self.assertEqual(detail.names_button.text(), '人名表')
        self.assertIs(detail.names_button.property('pending'), False)
        self.reopen_chapter()
        self.assertEqual(self.opened, [])
        self.assertTrue(detail.names_button.isEnabled())
        detail.names_button.click()
        self.assertEqual(self.opened, [self.folder])
        reopened = self.names_dialog()
        again = {reopened.table.item(i, JA).text(): i for i in reopened.name_rows()}
        self.assertEqual(set(again), {'夢子', '宇佐美', 'みく', 'ミヤマ', '山田'})
        for ja in ('みく', 'ミヤマ'):
            self.assertFalse(reopened.table.isRowHidden(again[ja]))
            self.assertEqual(reopened.table.item(again[ja], JA).checkState(), Qt.CheckState.Unchecked)
            self.assertNotIn('待确认', reopened.table.item(again[ja], NOW).text())

    def test_closing_either_step_or_choosing_later_keeps_the_reminder_on_reopen(self) -> None:
        self.read()
        for action in ('关闭', '以后再说', '下一步后关闭'):
            with self.subTest(action=action):
                dialog = self.names_dialog()
                dialog.show()
                if action == '下一步后关闭':
                    dialog.next_button.click()
                    self.assertEqual(dialog.stack.currentIndex(), SENTENCES)
                if action == '以后再说':
                    next(b for b in dialog.findChildren(QPushButton) if b.text() == action).click()
                else:
                    dialog.close()
                self.assertIsNone(dialog.decision)
                self.assertFalse(self.names_file.exists())
                self.reopen_chapter()
                self.detail.show_new_names.assert_called_with(3)
                self.assertEqual(self.opened, [self.folder])

    def add_full_name(self) -> NamesTable:
        dialog = self.names_dialog()
        short = next(i for i in dialog.name_rows() if dialog.table.item(i, JA).text() == 'みく')
        self.assertEqual(dialog.table.item(short, JA).checkState(), Qt.CheckState.Unchecked)
        dialog.on_add()
        added = dialog.table.currentRow()
        dialog.table.item(added, JA).setText('宇佐美みくさん')
        dialog.table.item(added, ZH).setText('宇佐美未来小姐')
        return dialog

    def test_adding_a_full_name_reviews_only_the_remaining_mentions_of_the_short_name(self) -> None:
        self.read()
        dialog = self.add_full_name()
        mentions = len(dialog.by_ja['みく'].lines)
        dialog.next_button.click()
        self.assertEqual(dialog.save_button.text(), '保存，不改句子')
        dialog.save_button.click()
        self.assertEqual(dialog.decision.reviewed, {'みく'})
        name_table.confirm_names(self.folder, self.folder.name, dialog.lines, dialog.names, **vars(dialog.decision))
        self.reopen_chapter()
        self.assertEqual(self.opened, [])
        self.detail.show_new_names.assert_called_with(0)
        names = {n.ja: n for n in self.chapter.names[2]}
        self.assertEqual(names['宇佐美みくさん'].known, '宇佐美未来小姐')
        self.assertIsNone(names['みく'].known)
        self.assertLess(len(names['みく'].lines), mentions)

    def test_names_only_preserves_a_short_name_review_without_confirming_new_candidates(self) -> None:
        self.read()
        first = self.names_dialog()
        first.next_button.click()
        first.save_button.click()
        name_table.confirm_names(self.folder, self.folder.name, first.lines, first.names, **vars(first.decision))
        path = self.folder / f'imgtrans_{self.folder.name}.json'
        data = launch.read(path)
        data['pages']['2.png'].append({'text': ['ミヤマさん'], 'translation': '她好呀'})
        launch.write(path, data)
        self.reopen_chapter()
        dialog = self.add_full_name()
        self.assertEqual(dialog.undecided, {'ミヤマ'})
        dialog.only_names.click()
        self.assertFalse(dialog.decision.reviewed)
        name_table.confirm_names(self.folder, self.folder.name, dialog.lines, dialog.names, **vars(dialog.decision))
        self.reopen_chapter()
        self.assertEqual(self.opened, [self.folder])
        self.detail.show_new_names.assert_called_with(1)
        self.assertEqual(self.names_dialog().undecided, {'ミヤマ'})
        memory = name_table.load_memory().translations()
        self.assertIn('宇佐美みくさん', memory)
        self.assertNotIn('みく', memory)

    def test_names_only_leaves_the_unticked_guess_pending(self) -> None:
        self.read()
        dialog = self.names_dialog()
        dialog.next_button.click()
        dialog.back_button.click()
        dialog.only_names.click()
        name_table.confirm_names(self.folder, self.folder.name, dialog.lines, dialog.names, **vars(dialog.decision))
        self.reopen_chapter()
        self.detail.show_new_names.assert_called_with(1)
        self.assertEqual(self.opened, [self.folder])

    def test_deferring_sentence_review_leaves_the_unticked_guess_pending(self) -> None:
        self.read()
        dialog = self.names_dialog()
        row = next(i for i in dialog.name_rows() if dialog.table.item(i, JA).text() == '夢子')
        dialog.table.item(row, ZH).setText('由梅子')
        dialog.next_button.click()
        for i in range(dialog.sentences.rowCount()):
            if dialog.key_of(i) is not None and dialog.tickable(i):
                dialog.sentences.item(i, PICK).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(dialog.save_button.text(), '暂不改，稍后核对')
        dialog.save_button.click()
        name_table.confirm_names(self.folder, self.folder.name, dialog.lines, dialog.names, **vars(dialog.decision))
        self.reopen_chapter()
        self.detail.show_new_names.assert_called_with(1)
        self.assertEqual(self.opened, [self.folder])

    def test_manual_open_after_a_background_read_displays_the_current_glossary(self) -> None:
        self.read()
        (self.folder / '术语表.txt').write_text('学園->学院 #刚补写', encoding='utf-8')
        shown = []
        self.chapter.open_names = lambda: shown.append(self.chapter.names[3].text)
        self.chapter.read_names = lambda _folder: self.read()
        PortableChapter.edit_names(self.chapter)
        self.assertEqual(shown, ['学園->学院 #刚补写'])

    def test_table_stays_down_when_shown_before_or_unfinished_or_editing_or_nothing_waits(self) -> None:
        self.chapter.names_shown = {self.folder}
        self.read()
        self.chapter.names_shown = set()
        self.chapter.statuses = {self.folder: {'complete': False}}
        self.read()
        self.chapter.statuses = {self.folder: {'complete': True}}
        self.chapter.ui.manual = True
        self.read()
        self.chapter.ui.manual = False
        name_table.save_memory(Memory([Person({'夢子': '梦子', '宇佐美': '宇佐美', 'みく': '未来'}, '第0话')]))
        self.read()
        self.assertEqual(self.opened, [])
        self.detail.show_new_names.assert_called_with(0)
        # The button opens it all the same.
        self.chapter.names_wanted = self.folder
        self.read()
        self.assertEqual((self.opened, self.chapter.names_wanted), ([self.folder], None))

    def test_a_name_whose_other_sentences_were_left_as_they_were_waits_no_more(self) -> None:
        _, lines, names, _ = name_table.read_names(self.folder)
        name_table.confirm_names(self.folder, '第1话', lines, names, {'夢子': '由梅子', '宇佐美': '宇佐美', 'みく': '未来'},
                                 {'夢子': 1, '宇佐美': 2, 'みく': 2}, set())
        self.chapter.names_shown = {self.folder}
        self.read()
        # This chapter still says 梦子, but those sentences are listed in 需检查 already.
        self.assertTrue(self.found(self.folder)['夢子'].differs)
        self.detail.show_new_names.assert_called_with(0)

    def test_names_read_for_a_chapter_no_longer_on_show_are_dropped(self) -> None:
        self.chapter.current = self.base / '别的章节'
        self.read()
        self.assertEqual((self.opened, self.chapter.names), ([], None))
        self.detail.show_new_names.assert_not_called()


if __name__ == '__main__':
    unittest.main()
