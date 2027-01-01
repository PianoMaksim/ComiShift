"""Sentence previews, selective edits, and write failures use temporary chapter files only."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import name_recovery
import name_table as nt


class SurnameInferenceTests(unittest.TestCase):
    def test_given_name_alone_is_not_a_second_spelling_of_the_surname(self) -> None:
        # In the two abbreviated translations, the given name even shares a character
        # with the surname. It must not become a confident replacement on reopening.
        lines = [nt.Line("p", i, "山田ミヤマさん", "山田美山！" if i <= 10 else "美山？")
                 for i in range(1, 13)]
        for remembered in (False, True):
            for hidden in (False, True):
                with self.subTest(remembered=remembered, hidden=hidden):
                    memory = nt.Memory([nt.Person({"山田": "山田"})] if remembered else [],
                                       {"ミヤマ"} if hidden else set())
                    names = {name.ja: name for name in nt.find_names(lines, memory)}
                    surname = names["山田"]
                    self.assertEqual((surname.before, surname.sure, surname.differs), ("山田", True, False))
                    self.assertEqual(surname.lines, list(range(12)))
                    if hidden:
                        self.assertNotIn("ミヤマ", names)

    def test_old_offset_for_a_given_name_never_replaces_it_with_the_surname(self) -> None:
        lines = [nt.Line("p", i, "山田ミヤマさん", zh) for i, zh in enumerate(
            ("山田美山！", "山田美山？", "美山！"), 1)]
        names = nt.find_names(lines, nt.Memory([nt.Person({"山田": "山田"})]))
        proof = {"snapshot": nt._box_digest(lines[2].source, lines[2].translation, ""), "hits": [[0, "美山"]]}
        previous = {("p", 3): {("山田", "山田"): {"proof": proof}}}
        [row] = nt.build_preview(lines, names, {"山田": "山田"}, previous=previous)
        self.assertFalse(row.can_apply)
        self.assertIn("姓和名", row.reason)

    def test_genuine_other_surname_before_the_same_given_name_is_still_detected(self) -> None:
        lines = [nt.Line("p", i, "山田ミカさん", text) for i, text in enumerate(
            ["山田美香！", "山田美香吗？", "美香！", "美香？", "山本美香", "山本美香来了。"], 1)]
        memory = nt.Memory([nt.Person({"山田": "山田"})])
        surname = next(name for name in nt.find_names(lines, memory) if name.ja == "山田")
        self.assertEqual((surname.before, surname.sure, surname.differs), ("山本", True, True))


class RenamePreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "chapter"
        self.folder.mkdir()
        self.project = self.folder / "imgtrans_chapter.json"
        self.history = Path(temp.name) / "config" / "人名表.json"
        self.enterContext(mock.patch.object(nt, "NAMES_FILE", self.history))

    def stage(self, rows: list[tuple[str, str]]) -> tuple[list[nt.Line], list[nt.Name]]:
        pages = {"page.png": [{"text": [src], "translation": zh, "rich_text": f"<body><p>{zh}</p></body>"}
                              for src, zh in rows]}
        (self.folder / "page.png").touch()
        self.project.write_text(json.dumps({"pages": pages, "image_info": {"page.png": {"finish_code": 15}}},
                                          ensure_ascii=False), encoding="utf8")
        lines = nt.chapter_lines(self.folder)
        return lines, nt.find_names(lines, nt.Memory())

    def confirm(self, lines: list[nt.Line], names: list[nt.Name], new: dict[str, str],
                **kwargs) -> nt.Outcome:
        return nt.confirm_names(self.folder, "chapter", lines, names, new, {ja: i for i, ja in enumerate(new)},
                                set(), **kwargs)

    @unittest.skipUnless(os.name == "nt", "Windows read-only attributes")
    def test_readonly_glossary_and_review_identify_the_real_file_and_allow_retry(self) -> None:
        for name in (nt.CHAPTER_GLOSSARY, name_recovery.FILE):
            with self.subTest(name=name):
                path = self.folder / name
                path.write_bytes(b'original')
                path.chmod(stat.S_IREAD)
                try:
                    with self.assertRaises(PermissionError) as caught:
                        name_recovery.write_name_record(path, b'changed')
                    message = str(caught.exception)
                    self.assertIn(str(path), message)
                    self.assertIn('只读', message)
                    self.assertNotIn('.tmp', message)
                    self.assertEqual(path.read_bytes(), b'original')
                    self.assertFalse(list(self.folder.glob('*.tmp')))
                finally:
                    path.chmod(stat.S_IREAD | stat.S_IWRITE)
                name_recovery.write_name_record(path, b'changed')
                self.assertEqual(path.read_bytes(), b'changed')

    def test_multiple_names_are_applied_simultaneously_and_only_to_approved_boxes(self) -> None:
        lines, names = self.stage([("夢子、美咲だよ", "梦子，是美咲！"), ("夢子が来た", "梦子来了。"),
                                   ("美咲はどこ", "你看到美咲了吗？")])
        changes = {"夢子": "美咲子", "美咲": "美沙"}
        previews = nt.build_preview(lines, names, changes)
        self.assertEqual([r.after for r in previews], ["美咲子，是美沙！", "美咲子来了。", "你看到美沙了吗？"])
        out = self.confirm(lines, names, changes, approved=frozenset([previews[0].key]))
        updated = nt.chapter_lines(self.folder)
        self.assertEqual([r.translation for r in updated], ["美咲子，是美沙！", "梦子来了。", "你看到美咲了吗？"])
        self.assertEqual(updated[0].rich_text, "<body><p>美咲子，是美沙！</p></body>")
        self.assertEqual(out.sentences, 1)
        self.assertEqual(out.unreplaced, [("page.png", 2, "夢子", "美咲子"), ("page.png", 3, "美咲", "美沙")])

    def test_a_ticked_retranslation_replaces_the_whole_box_only_when_its_lines_fit(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "她在哪？"),
                                   ("夢子だね", "是梦子吧。"), ("夢子またね", "梦子明天见。")])
        new = {"夢子": "由梅子"}
        shown = nt.build_preview(lines, names, new)
        self.assertFalse(next(r for r in shown if r.box == 2).can_apply)
        # Box 2 had no name to replace; box 3 got two lines for a one-line box; box 4 was not ticked.
        rewritten = {("page.png", 2): "由梅子在哪？", ("page.png", 3): "是由梅子\n对吧。",
                     ("page.png", 4): "由梅子，明天见。"}
        out = self.confirm(lines, names, new, shown=shown, rewritten=rewritten,
                           approved=frozenset([("page.png", 1), ("page.png", 2), ("page.png", 3)]))
        updated = nt.chapter_lines(self.folder)
        self.assertEqual([r.translation for r in updated], ["由梅子，这边。", "由梅子在哪？", "是梦子吧。", "梦子明天见。"])
        self.assertEqual(updated[1].rich_text, "<body><p>由梅子在哪？</p></body>")
        self.assertEqual(out.sentences, 2)
        self.assertEqual(out.unreplaced, [("page.png", 3, "夢子", "由梅子"), ("page.png", 4, "夢子", "由梅子")])
        records = nt.read_preview_records(self.folder, json.loads(self.project.read_bytes())["pages"])
        _, lines, names, _ = nt.read_names(self.folder)
        reopened = {r.box: r for r in nt.build_preview(lines, names, new, previous=records)}
        self.assertEqual(reopened[3].reason, "重翻的译文和这个框的格式对不上，请在精修中修改")
        self.assertEqual(reopened[4].after, "由梅子明天见。")

    def test_names_can_swap_or_shorten_and_can_coexist_with_already_correct_spellings(self) -> None:
        line = nt.Line("p", 1, "夢子と花子", "梦子与花子")
        names = [nt.Name("夢子", [0], before="梦子", sure=True), nt.Name("花子", [0], before="花子", sure=True)]
        self.assertEqual(nt.build_preview([line], names, {"夢子": "花子", "花子": "梦子"})[0].after, "花子与梦子")
        for before, target, expected in [("梦子与花子", "梦", "梦与花子"),
                                         ("小梦子和梦子", "小梦子", "小梦子和小梦子"),
                                         ("小梦和梦子", "小梦", "小梦和小梦")]:
            line = nt.Line("p", 1, "夢子と夢子", before)
            self.assertEqual(nt.build_preview([line], names, {"夢子": target})[0].after, expected)

    def test_different_historical_and_inferred_spellings_use_the_appropriate_box(self) -> None:
        lines = [nt.Line("p", 1, "夢子", "小梦"), nt.Line("p", 2, "夢子", "梦子")]
        name = nt.Name("夢子", [0, 1], before="梦子", known="小梦", sure=True)
        for new, keys in [("由梅", [1, 2]), ("梦子", [1]), ("小梦", [2])]:
            self.assertEqual([(r.box, r.after) for r in nt.build_preview(lines, [name], {"夢子": new})],
                             [(key, new) for key in keys])

    def test_a_short_historical_name_inside_every_old_spelling_is_still_reviewed(self) -> None:
        rows, _ = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "你看见梦子了吗？")])
        names = nt.find_names(rows, nt.Memory([nt.Person({"夢子": "梦"})]))
        self.assertEqual((names[0].before, names[0].differs), ("梦子", True))
        for target in ["梦", "小美"]:
            self.assertEqual([r.after for r in nt.build_preview(rows, names, {"夢子": target})],
                             [f"{target}，这边。", f"你看见{target}了吗？"])

    def test_overlap_or_extra_ordinary_word_stays_manual(self) -> None:
        lines = [nt.Line("p", 1, "未来さん、これから", "未来，你的未来呢？")]
        name = nt.Name("未来", [0], before="未来", sure=True)
        [extra] = nt.build_preview(lines, [name], {"未来": "美来"})
        self.assertFalse(extra.can_apply)
        lines = [nt.Line("p", 1, "山田と田中", "山田中是谁？")]
        names = [nt.Name(ja, [0], before=ja, sure=True) for ja in ("山田", "田中")]
        [overlap] = nt.build_preview(lines, names, {"山田": "甲", "田中": "乙"})
        self.assertFalse(overlap.can_apply)

    def test_a_name_used_as_an_ordinary_word_in_the_source_is_left_to_check(self) -> None:
        # 未来 is the person twice and the future once; all three translate it 未来.
        lines, names = self.stage([("未来さん、こっち", "未来，这边"), ("自分の未来が心配", "她担心自己的未来"),
                                   ("未来さんは優しい", "未来小姐很温柔")])
        previews = nt.build_preview(lines, names, {"未来": "美久"})
        self.assertEqual([(p.box, p.can_apply, p.after) for p in previews],
                         [(1, True, "美久，这边"), (2, False, ""), (3, True, "美久小姐很温柔")])
        self.assertIn("「未来」在这里像普通词", previews[1].reason)
        out = self.confirm(lines, names, {"未来": "美久"}, approved=frozenset(p.key for p in previews))
        self.assertEqual([line.translation for line in nt.chapter_lines(self.folder)],
                         ["美久，这边", "她担心自己的未来", "美久小姐很温柔"])
        self.assertEqual([place[:2] for place in out.unreplaced], [("page.png", 2)])

    def test_an_old_name_that_may_be_an_ordinary_word_is_offered_but_left_to_check(self) -> None:
        # Here 未来 stands for 将来 and 爱 is part of 恋爱; both names became 她. 美织 is no ordinary word,
        # and 小姐 right after 未来 shows that the last sentence means the person.
        lines, _ = self.stage([("みくちゃんは自分の将来を心配している。", "她担心自己的未来。"),
                               ("あいちゃんは恋愛が苦手", "她不擅长恋爱"), ("ミオリちゃん、逃げて！", "美织，快跑！"),
                               ("みくさん、どうぞ", "未来小姐，请")])
        names = nt.find_names(lines, nt.Memory([nt.Person({"みく": "未来"}), nt.Person({"あい": "爱"}),
                                                nt.Person({"ミオリ": "美织"})]))
        previews = nt.build_preview(lines, names, {"みく": "美久", "あい": "小爱", "ミオリ": "美绪"})
        self.assertEqual([(p.box, p.can_apply, p.after, p.doubt) for p in previews], [
            (1, True, "她担心自己的美久。", "「未来」也是常用词，这里不一定指人，核对后再勾"),
            (2, True, "她不擅长恋小爱", "「爱」在「恋爱」里，这里不一定指人，核对后再勾"),
            (3, True, "美绪，快跑！", ""), (4, True, "美久小姐，请", "")])

    def test_a_one_character_old_name_is_offered_but_left_to_check(self) -> None:
        # 爱 the verb, with 姐姐 after it as the next word, not as a title; and 爱 the name.
        lines, _ = self.stage([("あいちゃんはお姉ちゃんが好き", "她爱姐姐。"), ("あいちゃん、大好き", "她爱你。"),
                               ("あいちゃん、おはよう", "爱，早上好")])
        names = nt.find_names(lines, nt.Memory([nt.Person({"あい": "爱"})]))
        previews = nt.build_preview(lines, names, {"あい": "小爱"})
        doubt = "「爱」只有一个字，这里不一定指人，核对后再勾"
        self.assertEqual([(p.box, p.can_apply, p.after, p.doubt) for p in previews],
                         [(1, True, "她小爱姐姐。", doubt), (2, True, "她小爱你。", doubt), (3, True, "小爱，早上好", doubt)])

    def test_a_long_name_in_another_box_does_not_hide_a_short_name_before_kara(self) -> None:
        lines, _ = self.stage([("ゆみから聞いたよ。", "听由美说的。"), ("ゆみかさんは？", "由美香呢？")])
        names = nt.find_names(lines, nt.Memory([nt.Person({"ゆみ": "由美"}), nt.Person({"ゆみか": "由美香"})]))
        self.assertEqual([(row.box, row.after) for row in nt.build_preview(lines, names, {"ゆみ": "优美"})],
                         [(1, "听优美说的。")])

    def test_another_persons_longer_name_is_left_whole(self) -> None:
        # Renaming 美香 leaves the 美香 of 由美香 alone.
        lines, _ = self.stage([("ミカさんはユミカさんを迎えに行った", "美香小姐去接由美香小姐了。"),
                               ("ミカさん、おはよう", "美香小姐，早上好。")])
        names = nt.find_names(lines, nt.Memory([nt.Person({"ミカ": "美香"}), nt.Person({"ユミカ": "由美香"})]))
        self.assertEqual([(p.box, p.can_apply, p.after) for p in nt.build_preview(lines, names, {"ミカ": "米香"})],
                         [(1, True, "米香小姐去接由美香小姐了。"), (2, True, "米香小姐，早上好。")])
        both = nt.build_preview(lines, names, {"ミカ": "米香", "ユミカ": "由米香"})
        self.assertEqual(both[0].after, "米香小姐去接由米香小姐了。")
        # Renaming 美子 leaves out the sentences that have only 久美子.
        lines, _ = self.stage([("彼女は久美子さんに会った", "她见到了久美子小姐"), ("美子さん、おはよう", "美子小姐，早上好。"),
                               ("久美子さんが来た", "久美子小姐来了")])
        names = nt.find_names(lines, nt.Memory([nt.Person({"美子": "美子"}), nt.Person({"久美子": "久美子"})]))
        self.assertEqual([(p.box, p.after) for p in nt.build_preview(lines, names, {"美子": "佳子"})],
                         [(2, "佳子小姐，早上好。")])
        # Two names written into each other: which one 香 belongs to is for the user to see.
        crossed = [nt.Line("1.png", 1, "ミカとカナ", "美香奈")]
        names = [nt.Name("ミカ", [0], before="美香", sure=True, known="美香", person=1),
                 nt.Name("カナ", [0], before="香奈", sure=True, known="香奈", person=2)]
        self.assertEqual([(p.can_apply, p.reason) for p in nt.build_preview(crossed, names, {"ミカ": "米香"})],
                         [(False, "「美香」和另一个人的译名「香奈」连在一起，请在精修中核对")])

    def test_teacher_does_not_become_a_confident_translation_of_yamada(self) -> None:
        lines, names = self.stage([("山田さん、先生は来ますか", "老师会来吗？"), ("山田さん、この先生を見て", "看这位老师！")])
        name = next(n for n in names if n.ja == "山田")
        self.assertFalse(name.sure)
        previews = nt.build_preview(lines, names, {"山田": "山田"})
        self.assertTrue(all(not p.can_apply for p in previews))
        self.assertEqual(len(previews), 2)
        out = self.confirm(lines, names, {"山田": "山田"}, approved=frozenset(p.key for p in previews))
        self.assertEqual((out.pages, out.sentences, len(out.unreplaced)), ([], 0, 2))

    def test_deferred_rows_survive_a_new_majority_and_only_the_reselected_box_changes(self) -> None:
        rows = [("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子在哪？"), ("夢子ちゃんだね", "是梦子酱。"),
                ("夢子またね", "明天见。")]
        lines, names = self.stage(rows)
        new = {"夢子": "由梅子"}
        self.confirm(lines, names, new, approved=frozenset([("page.png", 1), ("page.png", 2)]))
        data = json.loads(self.project.read_bytes())
        records = name_recovery.deferred_name_records(self.folder, data["pages"])
        note = records["page.png", 3]["夢子", "由梅子"]["proof"]
        self.assertEqual(note["hits"], [[1, "梦子"]])
        self.assertNotIn("是梦子酱", json.dumps(records["page.png", 3]["夢子", "由梅子"], ensure_ascii=False))
        _, lines, names, _ = nt.read_names(self.folder)
        self.assertEqual(next(n.before for n in names if n.ja == "夢子"), "由梅子")
        shown = nt.build_preview(lines, names, new, previous=records)
        self.assertEqual([(r.box, r.can_apply, r.after) for r in shown], [(3, True, "是由梅子酱。"), (4, False, "")])
        out = self.confirm(lines, names, new, shown=shown, approved=frozenset(p.key for p in shown))
        self.assertEqual(out.sentences, 1)
        self.assertEqual([r.translation for r in nt.chapter_lines(self.folder)],
                         ["由梅子，这边。", "由梅子在哪？", "是由梅子酱。", "明天见。"])
        records = name_recovery.deferred_name_records(self.folder, json.loads(self.project.read_bytes())["pages"])
        self.assertEqual(set(records), {("page.png", 4)})

    def test_legacy_note_recovers_literal_simplified_name_and_retains_an_unlocatable_row(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子在哪？"),
                                   ("夢子ちゃんだね", "是梦子酱。"), ("夢子またね", "明天见。")])
        choices = {"夢子": "由梅子"}
        self.confirm(lines, names, choices, approved=frozenset([("page.png", 1), ("page.png", 2)]))
        side = self.folder / name_recovery.FILE
        old = json.loads(side.read_bytes())
        for entry in old["notes"]["page.png"]:
            entry.pop("proof")
        side.write_text(json.dumps(old), encoding="utf-8")
        _, lines, names, _ = nt.read_names(self.folder)
        records = nt.read_preview_records(self.folder, json.loads(self.project.read_bytes())["pages"])
        shown = nt.build_preview(lines, names, choices, previous=records)
        self.assertEqual([(r.box, r.can_apply) for r in shown], [(3, True), (4, False)])
        self.assertEqual(shown[0].after, "是由梅子酱。")
        self.assertTrue(shown[1].reason)
        self.assertEqual(self.confirm(lines, names, choices, approved=frozenset([shown[0].key]),
                                      shown=shown).sentences, 1)

    def test_legacy_records_alone_cannot_unlock_an_embedded_name_or_a_role_word(self) -> None:
        unknown = {("p", 1): {("夢子", "美悠"): {}}}
        name = nt.Name("夢子", [0], before="美悠", known="美悠", sure=True)
        for spelling, valid in [("由梦子来了。", False), ("梦子，来。", True)]:
            [row] = nt.build_preview([nt.Line("p", 1, "夢子が来た", spelling)], [name], {"夢子": "美悠"}, previous=unknown)
            self.assertEqual(row.can_apply, valid)
        kana = nt.Name("みく", [0], before="美久", known="美久", sure=True)
        [row] = nt.build_preview([nt.Line("p", 1, "みくが来た", "老师来了")], [kana], {"みく": "美久"},
                                 previous={("p", 1): {("みく", "美久"): {}}})
        self.assertFalse(row.can_apply)

    def test_a_multi_name_lock_is_preserved_for_each_target_on_reopening(self) -> None:
        lines, _ = self.stage([("山田と田中", "山田中是谁？")])
        names = [nt.Name(ja, [0], before=ja, sure=True) for ja in ("山田", "田中")]
        choices = {"山田": "甲", "田中": "乙"}
        self.confirm(lines, names, choices)
        records = nt.read_preview_records(self.folder, json.loads(self.project.read_bytes())["pages"])
        for ja, zh in choices.items():
            [row] = nt.build_preview(lines, names, {ja: zh}, previous=records)
            self.assertFalse(row.can_apply)
            self.assertIn("重叠", row.reason)

    def test_historical_proof_matches_only_its_target_content_style_and_shown_proposal(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子在哪？"), ("夢子ちゃん", "是梦子酱。")])
        new = {"夢子": "由梅子"}
        self.confirm(lines, names, new, approved=frozenset([("page.png", 1), ("page.png", 2)]))
        data = json.loads(self.project.read_bytes())
        _, lines, names, _ = nt.read_names(self.folder)
        records = name_recovery.deferred_name_records(self.folder, data["pages"])
        [shown] = nt.build_preview(lines, names, new, previous=records)
        different = nt.build_preview(lines, names, {"夢子": "新名字"}, previous=records)
        self.assertFalse(next(r for r in different if r.box == 3).can_apply)
        stale = self.confirm(lines, names, {"夢子": "新名字"}, approved=frozenset([shown.key]), shown=[shown])
        self.assertEqual(stale.sentences, 0)
        changed = nt.Line(shown.page, shown.box, shown.source, shown.before, "<body><i>是梦子酱。</i></body>")
        self.assertFalse(nt.build_preview([changed], [nt.Name("夢子", [0], known="由梅子", before="由梅子")],
                                          new, previous=records)[0].can_apply)
        data["pages"]["page.png"][2]["translation"] = "我已改好"
        self.assertFalse(name_recovery.deferred_name_records(self.folder, data["pages"]).get(shown.key))

    def test_two_names_in_a_single_deferred_box_each_keep_their_own_original_range(self) -> None:
        rows, names = self.stage([("夢子、美咲だよ", "梦子，是美咲！"), ("夢子が来た", "梦子来了。"),
                                  ("美咲はどこ", "你看到美咲了吗？")])
        changes = {"夢子": "美咲子", "美咲": "美沙"}
        self.confirm(rows, names, changes, approved=frozenset([("page.png", 2), ("page.png", 3)]))
        records = name_recovery.deferred_name_records(self.folder, json.loads(self.project.read_bytes())["pages"])
        entry = records["page.png", 1]
        self.assertEqual(entry["夢子", "美咲子"]["proof"]["hits"], [[0, "梦子"]])
        self.assertEqual(entry["美咲", "美沙"]["proof"]["hits"], [[4, "美咲"]])
        _, rows, names, _ = nt.read_names(self.folder)
        shown = nt.build_preview(rows, names, changes, previous=records)
        self.assertEqual(shown[0].after, "美咲子，是美沙！")
        self.assertEqual(self.confirm(rows, names, changes, approved=frozenset([shown[0].key]), shown=shown).sentences, 1)

    def test_a_separate_japanese_common_noun_disables_a_name_hit_in_new_and_replayed_proposals(self) -> None:
        lines = [nt.Line("p", 1, "みくは自分の未来が心配だ。", "她担心自己的未来。"),
                 nt.Line("p", 2, "みくが来た。", "未来来了。")]
        name = nt.Name("みく", [0, 1], before="未来", known="未来", sure=True)
        future, person = nt.build_preview(lines, [name], {"みく": "美久"})
        self.assertIn("普通名词", future.reason)
        self.assertFalse(future.can_apply)
        self.assertEqual(person.after, "美久来了。")
        text = lines[0].translation
        proof = {"snapshot": nt._box_digest(lines[0].source, text, ""), "hits": [[text.index("未来"), "未来"]]}
        [reopened] = nt.build_preview(lines[:1], [nt.Name("みく", [], known="美久", before="美久")], {"みく": "美久"},
                                      previous={("p", 1): {("みく", "美久"): {"proof": proof}}})
        self.assertFalse(reopened.can_apply)
        self.assertIn("普通名词", reopened.reason)

    def test_repeated_form_of_address_is_not_a_kana_name_on_context_alone(self) -> None:
        lines, names = self.stage([("ミカさん", "老师，来一下。"), ("ミカさんが来た", "是老师！"),
                                   ("ミカさんですね", "看见老师了吗？")])
        name = next(n for n in names if n.ja == "ミカ")
        self.assertEqual((name.before, name.sure), ("老师", False))
        self.assertTrue(all(not row.can_apply for row in nt.build_preview(lines, names, {"ミカ": "美香"})))

    def test_default_never_changes_text_and_records_declined_boxes(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子呢？")])
        original = self.project.read_bytes()
        out = self.confirm(lines, names, {"夢子": "梦"})
        self.assertEqual(self.project.read_bytes(), original)
        self.assertEqual((out.pages, out.sentences, len(out.unreplaced)), ([], 0, 2))
        self.assertEqual(nt.load_memory().translations(), {"夢子": "梦"})
        pending, review = name_recovery.name_review(self.folder, json.loads(original)["pages"])
        self.assertFalse(pending)
        self.assertEqual([box for box, reason in review["page.png"]], [1, 2])

    def test_returning_to_existing_spelling_retires_only_its_old_reminders(self) -> None:
        lines, names = self.stage([("夢子、美咲だよ", "梦子，是美咲！"), ("夢子が来た", "梦子来了。"),
                                   ("美咲はどこ", "你看到美咲了吗？")])
        self.confirm(lines, names, {"夢子": "由梅子", "美咲": "美沙"})
        _, lines, names, _ = nt.read_names(self.folder)
        self.confirm(lines, names, {"夢子": "梦子"})
        records = nt.read_preview_records(self.folder, json.loads(self.project.read_bytes())["pages"])
        self.assertEqual(set(records), {("page.png", 1), ("page.png", 3)})
        self.assertEqual(set(records["page.png", 1]), {("美咲", "美沙")})

    def test_accepting_originals_retires_the_badge_and_preview_until_the_source_changes(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子呢？")])
        target = {"夢子": "由梅子"}
        shown = nt.build_preview(lines, names, target)
        original = self.project.read_bytes()
        out = self.confirm(lines, names, target, shown=shown, accepted=frozenset(r.key for r in shown))
        self.assertEqual((out.retained, out.sentences, out.pages, out.unreplaced), (2, 0, [], []))
        self.assertEqual(self.project.read_bytes(), original)
        data = json.loads(original)
        self.assertEqual(name_recovery.name_review(self.folder, data["pages"]), (set(), {}))
        _, lines, names, _ = nt.read_names(self.folder)
        records = nt.read_preview_records(self.folder, data["pages"])
        self.assertEqual(nt.undecided_names(lines, names, records), 0)
        self.assertEqual(nt.build_preview(lines, names, target, previous=records), [])
        data["pages"]["page.png"][1]["text"] = ["夢子はどこにいる？"]
        self.project.write_text(json.dumps(data), encoding="utf8")
        _, lines, names, _ = nt.read_names(self.folder)
        records = nt.read_preview_records(self.folder, data["pages"])
        self.assertEqual(nt.undecided_names(lines, names, records), 1)
        self.assertEqual([r.box for r in nt.build_preview(lines, names, target, previous=records)], [2])

    def test_deferred_manual_row_can_be_confirmed_as_intentionally_unchanged(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "她在哪？"),
                                   ("夢子だね", "是梦子吧。"), ("夢子またね", "梦子明天见。")])
        target = {"夢子": "由梅子"}
        self.confirm(lines, names, target, approved=frozenset(("page.png", box) for box in (1, 3, 4)))
        pages = json.loads(self.project.read_bytes())["pages"]
        _, lines, names, _ = nt.read_names(self.folder)
        shown = nt.build_preview(lines, names, target, previous=nt.read_preview_records(self.folder, pages))
        [row] = shown
        self.assertFalse(row.can_apply)
        self.assertIn("page.png", name_recovery.name_review(self.folder, pages)[1])
        out = self.confirm(lines, names, target, shown=shown, accepted=frozenset({row.key}))
        self.assertEqual((out.retained, out.unreplaced), (1, []))
        self.assertEqual(name_recovery.name_review(self.folder, pages), ({"page.png"}, {}))
        self.assertEqual(nt.chapter_lines(self.folder)[1].translation, "她在哪？")

    def test_keeping_two_names_in_one_box_and_applying_other_boxes_is_one_save(self) -> None:
        lines, names = self.stage([("夢子、美咲だよ", "梦子，是美咲！"), ("夢子が来た", "梦子来了。"),
                                   ("美咲はどこ", "你看到美咲了吗？")])
        target = {"夢子": "美咲子", "美咲": "美沙"}
        shown = nt.build_preview(lines, names, target)
        out = self.confirm(lines, names, target, shown=shown, accepted=frozenset({shown[0].key}),
                           approved=frozenset(r.key for r in shown[1:]))
        self.assertEqual((out.retained, out.sentences, out.pages, out.unreplaced), (1, 2, ["page.png"], []))
        _, lines, names, _ = nt.read_names(self.folder)
        self.assertEqual([r.translation for r in lines], ["梦子，是美咲！", "美咲子来了。", "你看到美沙了吗？"])
        records = nt.read_preview_records(self.folder, json.loads(self.project.read_bytes())["pages"])
        self.assertEqual(set(records[shown[0].key]), set(target.items()))
        self.assertEqual(nt.build_preview(lines, names, target, previous=records), [])
        changed = nt.build_preview(lines, names, {**target, "美咲": "美纱"}, previous=records)
        self.assertEqual(next(r.targets for r in changed if r.box == 1), (("美咲", "美纱"),))

    def test_unshown_changed_proposal_and_concurrent_text_edit_cannot_silence_reminders(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子呢？"),
                                   ("夢子ちゃんだね", "是梦子酱。")])
        target = {"夢子": "由梅子"}
        shown = nt.build_preview(lines, names, target)
        old = nt.build_preview(lines, names, {"夢子": "悠美子"})
        data = json.loads(self.project.read_bytes())
        data["pages"]["page.png"][2]["translation"] = "我刚刚改过这句"
        self.project.write_text(json.dumps(data), encoding="utf8")
        out = self.confirm(lines, names, target, shown=[old[1], shown[2]], accepted=frozenset(r.key for r in shown))
        self.assertEqual((out.retained, len(out.unreplaced)), (0, 3))
        self.assertEqual(json.loads(self.project.read_bytes()), data)
        _, review = name_recovery.name_review(self.folder, data["pages"])
        self.assertEqual([box for box, _ in review["page.png"]], [1, 2, 3])

    def test_stale_text_source_or_styles_are_never_overwritten(self) -> None:
        for field, value in [("translation", "我刚刚改过这句"), ("text", ["別の台詞"]),
                             ("rich_text", "<body><b>梦子，这边。</b></body>")]:
            with self.subTest(field):
                lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子呢？")])
                data = json.loads(self.project.read_bytes())
                data["pages"]["page.png"][0][field] = value
                self.project.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
                out = self.confirm(lines, names, {"夢子": "梦"}, approved=frozenset([("page.png", 1)]))
                self.assertEqual(out.sentences, 0)
                self.assertEqual(json.loads(self.project.read_bytes()), data)
                self.assertIn(("page.png", 1, "夢子", "梦"), out.unreplaced)

    def test_metadata_write_failures_change_neither_the_project_nor_the_other_settings(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子呢？")])
        original = self.project.read_bytes()
        glossary = self.folder / nt.CHAPTER_GLOSSARY
        glossary.write_bytes("一->一\r\n".encode("utf8"))
        for failing in ["_store_glossary", "save_memory"]:
            with self.subTest(failing), mock.patch.object(nt, failing, side_effect=PermissionError("read only")):
                with self.assertRaises(PermissionError):
                    self.confirm(lines, names, {"夢子": "梦"}, glossary="二->二\n",
                                 approved=frozenset([("page.png", 1)]))
            self.assertEqual(self.project.read_bytes(), original)
            self.assertEqual(glossary.read_bytes(), "一->一\r\n".encode("utf8"))
            self.assertFalse(self.history.exists())
            self.assertFalse(name_recovery.pending_name_pages(self.folder))
        out = self.confirm(lines, names, {"夢子": "梦"}, approved=frozenset([("page.png", 1)]))
        self.assertEqual((out.pages, out.sentences), (["page.png"], 1))

    def test_final_project_replace_failure_restores_existing_history_glossary_and_pending_work(self) -> None:
        lines, names = self.stage([("夢子、こっち", "梦子，这边。"), ("夢子はどこ", "梦子呢？")])
        recovery = self.folder / name_recovery.FILE
        recovery.write_bytes(b'{"pages":["older.png"],"notes":{}}')
        glossary = self.folder / nt.CHAPTER_GLOSSARY
        glossary.write_bytes("一->一\r\n".encode("utf8"))
        nt.save_memory(nt.Memory([nt.Person({"佐藤": "佐藤"})]))
        before = {path: path.read_bytes() for path in (recovery, glossary, self.history, self.project)}
        real_replace = nt.os.replace

        def fail_project(source, destination) -> None:
            if Path(destination) == self.project:
                raise PermissionError("project busy")
            real_replace(source, destination)

        with mock.patch.object(nt.os, "replace", fail_project), self.assertRaises(PermissionError):
            self.confirm(lines, names, {"夢子": "梦"}, approved=frozenset([("page.png", 1)]))
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        self.assertFalse(list(self.folder.glob("*.tmp")))

    @unittest.skipUnless(os.name == "nt", "Windows read-only file attribute")
    def test_readonly_project_preserves_original_backup_and_can_retry_with_a_legacy_readonly_backup(self) -> None:
        lines, names = self.stage([("夢子、どうぞ", "梦子，请。"), ("夢子はどこ", "梦子在哪？")])
        original = self.project.read_bytes()
        backup = self.project.with_name(self.project.name + ".改名前")
        args = {"approved": frozenset([("page.png", 1)])}
        self.project.chmod(stat.S_IREAD)
        with self.assertRaisesRegex(PermissionError, "只读"):
            self.confirm(lines, names, {"夢子": "梦"}, **args)
        self.assertFalse(backup.exists())
        backup.write_bytes(b"previous successful generation")
        backup.chmod(stat.S_IREAD)
        with self.assertRaisesRegex(PermissionError, "只读"):
            self.confirm(lines, names, {"夢子": "梦"}, **args)
        self.assertEqual(self.project.read_bytes(), original)
        self.assertEqual(backup.read_bytes(), b"previous successful generation")
        self.assertTrue(self.project.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
        self.assertTrue(backup.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
        self.assertFalse(self.history.exists())
        self.assertFalse((self.folder / nt.CHAPTER_GLOSSARY).exists())
        # Only the real project gets unlocked by the user. A read-only backup from v1
        # must neither block this edit nor leave a read-only backup for the following edit.
        self.project.chmod(stat.S_IWRITE)
        self.assertEqual(self.confirm(lines, names, {"夢子": "梦"}, **args).pages, ["page.png"])
        self.assertEqual(backup.read_bytes(), original)
        self.assertFalse(backup.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
        self.assertFalse(list(self.folder.glob("*.previous")))
        self.assertFalse(list(self.folder.glob("*.tmp")))

    @unittest.skipUnless(os.name == "nt", "Windows denies replacement of open files")
    def test_project_lock_restores_preexisting_backup_contents_and_readonly_attribute(self) -> None:
        lines, names = self.stage([("夢子、どうぞ", "梦子，请。"), ("夢子はどこ", "梦子在哪？")])
        original = self.project.read_bytes()
        backup = self.project.with_name(self.project.name + ".改名前")
        backup.write_bytes(b"irreplaceable old backup")
        backup.chmod(stat.S_IREAD)
        with self.project.open("rb"), self.assertRaises(PermissionError):
            self.confirm(lines, names, {"夢子": "梦"}, approved=frozenset([("page.png", 1)]))
        self.assertEqual(self.project.read_bytes(), original)
        self.assertEqual(backup.read_bytes(), b"irreplaceable old backup")
        self.assertTrue(backup.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
        self.assertFalse(list(self.folder.glob("*.tmp")))
        self.assertFalse(list(self.folder.glob("*.previous")))

    @unittest.skipUnless(os.name == "nt", "Windows read-only file attribute")
    def test_readonly_history_leaves_no_new_temp_and_preserves_unrelated_staging_file(self) -> None:
        lines, names = self.stage([("夢子、どうぞ", "梦子，请。"), ("夢子はどこ", "梦子在哪？")])
        nt.save_memory(nt.Memory())
        self.history.chmod(stat.S_IREAD)
        old = self.history.with_suffix(".tmp")
        old.write_bytes(b"existing, not created by this attempt")
        original = self.project.read_bytes()
        with self.assertRaises(PermissionError):
            self.confirm(lines, names, {"夢子": "梦"}, approved=frozenset([("page.png", 1)]))
        self.assertEqual(self.project.read_bytes(), original)
        self.assertEqual(old.read_bytes(), b"existing, not created by this attempt")
        self.assertEqual(list(self.history.parent.glob("*.tmp")), [old])
        self.assertFalse((self.folder / nt.CHAPTER_GLOSSARY).exists())

    @unittest.skipUnless(os.name == "nt", "Windows sharing and read-only behavior")
    def test_failed_rollback_names_the_file_in_the_visible_confirmation_error(self) -> None:
        with mock.patch.dict(os.environ, BT_PORTABLE_TOOLS=str(Path(nt.__file__).parent)):
            from ballontranslator.ui.portable_chapter_ui import PortableChapter

        lines, names = self.stage([("夢子、どうぞ", "梦子，请。"), ("夢子はどこ", "梦子在哪？")])
        glossary = self.folder / nt.CHAPTER_GLOSSARY
        glossary.write_text("一->一\n", encoding="utf-8")
        real_record = name_recovery.record_name_work

        def lock_glossary_after_record(*args, **kwargs) -> None:
            real_record(*args, **kwargs)
            glossary.chmod(stat.S_IREAD)

        with self.project.open("rb"), mock.patch.object(name_recovery, "record_name_work", lock_glossary_after_record), \
                self.assertLogs(nt.LOGGER, "ERROR"), self.assertRaises(PermissionError) as caught:
            self.confirm(lines, names, {"夢子": "梦"}, approved=frozenset([("page.png", 1)]))
        error = caught.exception
        self.assertTrue(any(str(glossary) in note for note in error.__notes__))
        self.assertFalse(self.history.exists(), "one failed rollback must not block the others")
        self.assertFalse(name_recovery.pending_name_pages(self.folder))
        window = SimpleNamespace(_take_task=lambda: SimpleNamespace(folder=self.folder, error=error),
                                 end_names=mock.Mock(), start_name_render=mock.Mock())
        PortableChapter.on_names_confirmed(window)
        self.assertIn(str(glossary), window.end_names.call_args.args[1])
        self.assertIn(str(error), window.end_names.call_args.args[1])
        window.start_name_render.assert_not_called()

    def test_rich_text_requires_agreement_and_keeps_markups_unchanged(self) -> None:
        n = nt.Name("夢子", [0], before="梦子", sure=True)
        fmt = '<html><head><title>梦子</title></head><body><p style="color: red;">%s</p></body></html>'
        for rich, expected in [
            (fmt % "A &amp; <span>梦子</span>", fmt % "A &amp; <span>梦</span>"),
            (fmt % "A &amp; <b>梦</b>子", None), (fmt % "Z <span>梦子</span>", None),
        ]:
            [r] = nt.build_preview([nt.Line("p", 1, "夢子", "A & 梦子", rich)], [n], {"夢子": "梦"})
            self.assertEqual(r.can_apply, expected is not None)
            if expected:
                self.assertEqual(r.rich_after, expected)
