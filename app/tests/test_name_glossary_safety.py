"""Round trips for human-owned glossary lines, Japanese names, and their translation prompts."""
from pathlib import Path
import base64
import hashlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import name_table as nt
from ballontranslator.modules.context.glossary import auto_name_marker, load_glossary, parse_text_glossary, select_glossary
from ballontranslator.modules.context.translation_context import RequestContext
from ballontranslator.modules.translators.llm_translation_contract import TranslationPromptSpec, assemble_translation_request


class NameGlossarySafety(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / nt.CHAPTER_GLOSSARY
        self.memory = nt.Memory([nt.Person({"愛": "小爱"}), nt.Person({"夢子": "梦子"})])
        self.lines = [nt.Line("1.png", 1, "恋愛について語った", ""),
                      nt.Line("1.png", 2, "愛ちゃんと夢子ちゃんです", "")]

    def plan(self, choices: dict, rejected: tuple = (), edit: str = None, before: bool = False):
        return nt.plan_name_glossary(self.folder, self.lines, self.memory, choices, rejected,
                                     edit, before_translation=before)

    def test_manual_override_and_note_survive_unrelated_confirmation_and_rejection(self) -> None:
        old = "夢子->小梦 #本章幼年时的称呼\n"
        self.path.write_text(old, encoding="utf-8")
        edit = old + "学園->学院\n"
        self.assertEqual(self.plan({"夢子": "梦子"}, edit=edit), edit)
        self.assertEqual(self.path.read_text("utf-8"), old)  # planning never writes
        self.assertIsNone(self.plan({}, ("夢子",)))

    def test_generated_mapping_can_change_or_be_rejected_but_an_edited_note_is_manual(self) -> None:
        text = self.plan({"夢子": "梦子"})
        self.path.write_text(text, encoding="utf-8")
        self.assertEqual(self.plan({}, ("夢子",)), "")
        self.assertIn("夢子->小梦 #人名", self.plan({"夢子": "小梦"}))
        edited = text.replace("#人名\n", "#人名，幼年专用\n", 1)
        after = self.plan({"夢子": "新名"}, edit=edited)
        self.assertEqual(after, "夢子->梦子 #人名，幼年专用\n")
        self.path.write_text(after, encoding="utf-8")
        self.assertIsNone(self.plan({}, ("夢子",)))

    def test_old_checksums_are_read_without_migrating_until_a_save_or_real_translation_change(self) -> None:
        row = "夢子->梦子 #人名"
        legacy = auto_name_marker(row) + "\n" + row + "\n"
        self.path.write_text(legacy, encoding="utf-8")
        self.assertEqual(nt.managed_glossary_view(legacy), (row + "\n", {row}))
        self.assertIsNone(self.plan({"夢子": "梦子"}, before=True))
        self.assertEqual(self.path.read_text("utf-8"), legacy)
        saved = self.plan({"夢子": "梦子"})
        self.assertTrue(saved.startswith(row + "\n# Crimson Comics 自动人名原稿"))
        self.assertNotIn(auto_name_marker(row), saved)
        self.assertEqual(nt.managed_glossary_view(saved), nt.managed_glossary_view(legacy))
        self.assertIn("愛->小爱", self.plan({"愛": "小爱", "夢子": "梦子"}, before=True))

    def test_reserved_comments_stay_hidden_but_unrelated_user_comments_and_mappings_survive(self) -> None:
        stored = self.plan({"夢子": "梦子"})
        row = "夢子->梦子 #人名"
        footer = stored.splitlines()[1:]
        truncated = "\n".join([row, *footer[:-1], "学園->学院", "# 自己的备注"]) + "\n"
        tampered = stored.replace("梦子", "小梦")  # editor's Replace All changes both the body and the record
        self.assertEqual(nt.managed_glossary_view(truncated), (row + "\n学園->学院\n# 自己的备注\n", {row}))
        for text, visible in ((tampered, "夢子->小梦 #人名\n"),
                              (row + "\n# 原稿：普通注释\n", row + "\n# 原稿：普通注释\n"),
                              (auto_name_marker(row) + "\n# 个人备注\n", "# 个人备注\n"),
                              (auto_name_marker("# 普通注释") + "\n# 普通注释\n", "# 普通注释\n")):
            self.assertEqual(nt.managed_glossary_view(text), (visible, set()))
            self.assertEqual(nt.glossary_with_names(text, {}, {"夢子"}), visible)
        duplicate = stored + row + "\n"
        body, managed = nt.managed_glossary_view(duplicate)
        self.assertEqual((body, managed), ((row + "\n") * 2, set()))
        # Without an ownership marker even an identical legacy annotation could be handwritten.
        self.path.write_text("夢子->梦子 #人名\n", encoding="utf-8")
        self.assertIsNone(self.plan({}, ("夢子",)))

    @staticmethod
    def old_block(body: str, rows: list[str]) -> str:
        checksum = base64.urlsafe_b64encode(hashlib.sha256("\n".join(rows).encode()).digest()).decode().rstrip("=")
        return (body + "# Crimson Comics 自动人名原稿（只需在上方编辑术语；这里供程序核对手写修改）\n" +
                "".join("# 原稿：" + row + "\n" for row in rows) + "# 自动人名原稿结束；整段校验值：" + checksum + "\n")

    def test_one_lost_or_changed_record_can_only_affect_its_own_mapping(self) -> None:
        a, b = rows = ["愛->小爱 #人名", "光->小光 #人名"]
        body = "# 自己的注释\n" + a + "\n" + b + "\n"
        current = nt.with_managed_glossary_records(body, rows)
        damaged_line = next(line for line in current.splitlines() if line.startswith("# 自动人名原稿：" + b))
        for damaged in (current.replace(damaged_line + "\n", ""), current.replace(damaged_line, damaged_line[:-1] + "!")):
            self.assertEqual(nt.managed_glossary_view(damaged), (body, {a}))
            changed = nt.glossary_with_names(damaged, {"愛": ("小艾", "人名"), "光": ("阿光", "人名")})
            self.assertEqual(nt.managed_glossary_view(changed), (body.replace("小爱", "小艾"), {a.replace("小爱", "小艾")}))
            self.assertEqual(nt.glossary_with_names(damaged, {}, {"愛", "光"}), "# 自己的注释\n" + b + "\n")

    def test_old_group_checksum_can_prove_a_missing_record_without_claiming_a_handwritten_name(self) -> None:
        a, manual, b = "愛->小爱 #人名", "桜井->樱井 #人名", "光->小光 #人名"
        body = "\n".join((a, manual, b, "# 这条由我写", "# 原稿：我的备忘")) + "\n"
        old = self.old_block(body, [a, b])
        for damage in (old.replace("# 原稿：" + b + "\n", ""),
                       old.replace("# 原稿：" + b, "# 原稿：光->改坏了 #人名")):
            self.assertEqual(nt.managed_glossary_view(damage), (body, {a, b}))
            self.assertIn(manual, nt.glossary_with_names(damage, {}, {"愛", "光", "桜井"}))
        damaged_hash = old.rstrip("\n")[:-1] + "!\n"
        self.assertEqual(nt.managed_glossary_view(damaged_hash), (body, set()))
        self.assertEqual(nt.glossary_with_names(damaged_hash, {}, {"愛", "光", "桜井"}), body)

    def test_single_character_must_be_a_name_in_this_chapter_and_this_request(self) -> None:
        self.assertEqual(nt.typed_name(self.lines, "愛").lines, [1])
        self.path.write_text(self.plan({"愛": "小爱", "夢子": "梦子"}, before=True), encoding="utf-8")
        entries = load_glossary(self.path)
        for mode in ("matching", "all"):
            for texts, hits in ((["恋愛する"], []), (["愛ちゃん"], ["1"]),
                                (["恋愛する", "愛ちゃん", "愛してる"], ["2"])):
                actual = [entry for entry in select_glossary(entries, texts, mode) if entry.source == "愛"]
                self.assertEqual([entry.source for entry in actual], ["愛"] if hits else [])
                if hits:
                    self.assertIn("第" + hits[0] + "项", actual[0].note)
            req = RequestContext((), glossary=entries, glossary_mode=mode)
            spec = TranslationPromptSpec("Japanese", "Chinese", "translate", False)
            for queries, expected in ((("恋愛する",), False), (("恋愛する", "愛ちゃんです"), True)):
                messages, prompt = assemble_translation_request(queries, prompt_spec=spec, request_context=req)
                self.assertEqual("小爱" in prompt, expected)
                self.assertFalse(any("小爱" in msg["content"] for msg in messages if msg["role"] == "system"))
            _, grouped = assemble_translation_request(("恋愛する", "愛ちゃんです", "愛してる"),
                                                      prompt_spec=spec, request_context=req, part_counts=(2, 1))
            self.assertIn("本次仅适用于第1项第2段", grouped)
        # Handwritten one-character mappings retain the user's full-glossary choice.
        handwritten = parse_text_glossary("愛->爱意 #抽象名词", "test.txt")
        self.assertEqual(select_glossary(handwritten, ["恋愛"], "matching"), handwritten)
        foreign = parse_text_glossary("A->Alice #人名", "personal-glossary.txt")
        self.assertEqual(select_glossary(foreign, ["A"], "all"), foreign)
        self.lines.pop()
        after = self.plan({"愛": "小爱"}, before=True)
        self.assertNotIn("小爱", after)

    def test_a_kana_name_is_found_and_sent_only_where_it_stands_as_a_word(self) -> None:
        # あい is inside まあいいわ; it is the person only as a word of its own.
        self.memory = nt.Memory([nt.Person({"あい": "小爱"})])
        self.lines = [nt.Line("01.png", 1, "まあいいわ", "算了"), nt.Line("02.png", 1, "あいちゃん、おはよう", "小爱，早上好")]
        name = next(name for name in nt.find_names(self.lines, self.memory) if name.ja == "あい")
        self.assertEqual((name.lines, nt.typed_name(self.lines, "あい").lines), ([1], [1]))
        self.path.write_text(self.plan({"あい": "小爱"}, before=True), encoding="utf-8")
        entries = load_glossary(self.path)
        for texts, sent in ((["まあいいわ"], False), (["あいさつして"], False), (["まあいいわ", "あいは元気"], True)):
            with self.subTest(texts=texts):
                self.assertEqual([entry.source for entry in select_glossary(entries, texts, "matching")],
                                 ["あい"] if sent else [])
        # A new chapter that has it only inside other words does not get it before it is translated.
        self.path.unlink()
        self.lines.pop()
        self.assertNotIn("小爱", self.plan({"あい": "小爱"}, before=True) or "")

    def test_a_remembered_kana_name_counts_before_an_honorific_the_dictionary_joins_to_it(self) -> None:
        # The dictionary splits そうたくん as そう|たくん and りおさん as り|おさん.
        self.memory = nt.Memory([nt.Person({"そうた": "宗太"}), nt.Person({"りお": "莉央"})])
        self.lines = [nt.Line("1.png", 1, "そうたくん、おはよう", "宗太君，早上好"), nt.Line("1.png", 2, "りおさん、待って", "莉央，等等")]
        found = {name.ja: name.lines for name in nt.find_names(self.lines, self.memory)}
        self.assertEqual((found.get("そうた"), found.get("りお")), ([0], [1]))
        self.path.write_text(self.plan({"そうた": "宗太", "りお": "莉央"}, before=True), encoding="utf-8")
        sent = select_glossary(load_glossary(self.path), [line.source for line in self.lines], "matching")
        self.assertEqual(sorted(entry.source for entry in sent), ["そうた", "りお"])

    def test_a_word_of_the_dictionary_ending_like_an_honorific_is_not_a_kana_name(self) -> None:
        # たくさん (many) and かんたん (easy) are read as one word each, not たく and かん with さん, たん.
        self.memory = nt.Memory([nt.Person({"たく": "阿拓"}), nt.Person({"かん": "阿宽"})])
        self.lines = [nt.Line("1.png", 1, "たくさんの人が来た。", "来了很多人。"), nt.Line("1.png", 2, "かんたんだよ。", "很简单啊。"),
                      nt.Line("2.png", 1, "たくくん、かんさん、おはよう", "阿拓、阿宽，早上好")]
        found = {name.ja: name.lines for name in nt.find_names(self.lines, self.memory)}
        self.assertEqual((found.get("たく"), found.get("かん")), ([2], [2]))
        self.path.write_text(self.plan({"たく": "阿拓", "かん": "阿宽"}, before=True), encoding="utf-8")
        entries = load_glossary(self.path)
        for text in ("たくさんの人が来た。", "かんたんだよ。"):
            with self.subTest(text=text):
                self.assertEqual([entry.source for entry in select_glossary(entries, [text], "matching")], [])

    def test_a_remembered_name_inside_a_longer_name_is_neither_added_nor_sent(self) -> None:
        # 美子 was 佳子; 久美子 is someone else.
        self.memory = nt.Memory([nt.Person({"美子": "佳子"})])
        self.lines = [nt.Line("1.png", 1, "久美子さんが来た", "久美子来了")]
        # A chapter with only 久美子 does not get 美子 before it is translated.
        self.assertNotIn("佳子", self.plan({"美子": "佳子"}, before=True) or "")
        # One that has both sends 美子 only with the sentences that have her as herself.
        self.lines.append(nt.Line("1.png", 2, "美子さん、おはよう", "佳子，早上好"))
        self.path.write_text(self.plan({"美子": "佳子"}, before=True), encoding="utf-8")
        entries = load_glossary(self.path)
        for texts, sent in ((["久美子さんが来た"], []), (["久美子は？", "美子さん、おはよう"], ["美子"])):
            with self.subTest(texts=texts):
                self.assertEqual([entry.source for entry in select_glossary(entries, texts, "matching")], sent)

    def test_a_kana_name_does_not_absorb_the_start_of_a_particle(self) -> None:
        for short, long, source in (("あい", "あいか", "あいから手紙が来た。"), ("ゆみ", "ゆみか", "ゆみから聞いたよ。")):
            with self.subTest(source=source):
                choices = {short: "小爱", long: "爱佳"}
                self.memory = nt.Memory([nt.Person({ja: zh}) for ja, zh in choices.items()])
                self.lines = [nt.Line("1.png", 1, source, "")]
                self.assertEqual([n.ja for n in nt.find_names(self.lines, self.memory) if n.known], [short])
                planned = parse_text_glossary(self.plan(choices, before=True) or "", str(self.path))
                self.assertEqual([e.source for e in planned], [short])
                both = parse_text_glossary(self.plan(choices), str(self.path))
                for text, expected in ((source, [short]), (long + "さん", [long]), (long + "さんと" + source, [short, long])):
                    self.assertEqual([e.source for e in select_glossary(both, [text], "matching")], expected)

    def test_a_kana_prefix_is_not_a_person_when_a_longer_candidate_is_invalid(self) -> None:
        entries = parse_text_glossary("あい->小爱 #人名\nあいか->爱佳 #人名\n", str(self.path))
        self.assertFalse(select_glossary(entries, ["君はあいかわらずだね。", "あいかたを探す"], "matching"))

    def test_a_single_character_needs_name_evidence_outside_the_longer_name(self) -> None:
        choices = {"優": "小优", "太郎": "太郎", "優太郎": "优太郎"}
        self.memory = nt.Memory([nt.Person({ja: zh}) for ja, zh in choices.items()])
        # 優 in 優太郎 is tagged as a person. The unrelated 優 in 優秀 gives it no independent evidence.
        self.lines = [nt.Line("1.png", 1, "優太郎さんと優秀な人", "")]
        planned = parse_text_glossary(self.plan(choices, before=True) or "", str(self.path))
        self.assertEqual([e.source for e in planned], ["優太郎"])
        self.lines.append(nt.Line("1.png", 2, "優太郎さんと優さんと太郎さん", ""))
        entries = parse_text_glossary(self.plan(choices, before=True), str(self.path))
        self.assertEqual([e.source for e in select_glossary(entries, [self.lines[0].source], "matching")], ["優太郎"])
        for mode in ("matching", "all"):
            selected = select_glossary(entries, [line.source for line in self.lines], mode, ["甲", "乙"])
            self.assertEqual([e.source for e in selected], list(choices))
            self.assertIn("乙", selected[0].note)
            self.assertNotIn("甲", selected[0].note)
            context = RequestContext((), glossary=entries, glossary_mode=mode)
            messages, prompt = assemble_translation_request(
                tuple(line.source for line in self.lines), request_context=context,
                prompt_spec=TranslationPromptSpec("Japanese", "Chinese", "translate", False), part_counts=(2,))
            self.assertIn("仅适用于第1项第2段", prompt)
            self.assertNotIn("第1项第1段", prompt)
            self.assertTrue(any("优太郎" in message["content"] for message in messages))

    def test_retranslation_reports_only_the_conflicting_name_at_its_own_position(self) -> None:
        terms = "ユミカ->由美加 #人名\nミカ->美香 #人名\n優太郎->优太郎 #人名\n優->小优 #人名\n"
        choices = {"ミカ": "米香", "優": "小悠"}
        self.assertEqual(nt.glossary_conflicts(terms, choices, "ユミカさんと優太郎さん"), [])
        self.assertEqual(nt.glossary_conflicts(terms, choices, "ユミカさんとミカさん"), [("ミカ", "美香", "米香")])

    def test_matching_a_chapter_name_ignores_latin_case_and_keeps_the_original_spelling(self) -> None:
        self.memory = nt.Memory([nt.Person({"Alice": "爱丽丝"})])
        self.lines = [nt.Line("1.png", 1, "ALICEさん", "")]
        self.assertIn("Alice->爱丽丝", self.plan(self.memory.translations(), before=True) or "")
        entries = parse_text_glossary("Alice->爱丽丝 #人名\nMalice->玛丽丝 #人名\n", str(self.path))
        self.assertFalse(select_glossary(entries[:1], ["MALICEとは悪意です。", "alice2"], "matching"))
        for text, expected in (("ALICEさん", ["Alice"]), ("mALIceさん", ["Malice"]),
                               ("ALICEとMALICE", ["Alice", "Malice"])):
            with self.subTest(text=text):
                self.assertEqual([e.source for e in select_glossary(entries, [text], "matching")], expected)

    def test_reject_then_prepare_another_chapter_removes_only_generated_entries(self) -> None:
        self.path.write_text(self.plan({"夢子": "梦子"}) + "桜井->樱井 #人名\n", encoding="utf-8")
        self.memory.reject("夢子")
        self.memory.reject("桜井")
        with (mock.patch.object(nt, "load_memory", return_value=self.memory),
              mock.patch.object(nt, "chapter_lines", return_value=[])):
            nt.add_remembered_names(self.folder)
        self.assertEqual(self.path.read_text("utf-8"), "桜井->樱井 #人名\n")

    def test_sakura_and_galtransl_prompts_limit_generated_names_to_numbered_lines(self) -> None:
        from ballontranslator.modules.translators.trans_local_novel import LocalGalTransl, LocalSakura
        from ballontranslator.utils.config import pcfg
        entries = parse_text_glossary(self.plan({"愛": "小爱"}), "test.txt")
        for template in (LocalSakura, LocalGalTransl):
            model = template("日本語", "简体中文")
            for mode in ("all", "matching"):
                for lines in (["恋愛について"], ["恋愛について", "愛ちゃんです"]):
                    response = {"done": True, "done_reason": "stop", "response": "\n".join("译文" for _ in lines)}
                    with (mock.patch.object(pcfg.module, "llm_glossary_mode", mode),
                          mock.patch.object(model, "_generate", return_value=response) as infer):
                        model._group(lines, entries, [], None, "unused")
                    prompt = infer.call_args.args[-1]
                    self.assertEqual("愛->小爱" in prompt, len(lines) == 2)
                    if len(lines) == 2:
                        self.assertIn("仅适用于第2项", prompt)

    def test_damaged_records_never_send_one_character_person_names_for_ordinary_words_in_any_model(self) -> None:
        from ballontranslator.modules.translators.trans_local_novel import LocalGalTransl, LocalSakura
        from ballontranslator.utils.config import pcfg
        rows = ["愛->小爱 #人名", "光->小光 #人名"]
        body = "\n".join(rows) + "\n"
        old = self.old_block(body, rows)
        new = nt.with_managed_glossary_records(body, rows)
        record = next(line for line in new.splitlines() if line.startswith("# 自动人名原稿：" + rows[0]))
        inputs = {
            "old checksum damaged": old.rstrip("\n")[:-1] + "!\n",
            "old record deleted": old.replace("# 原稿：" + rows[0] + "\n", ""),
            "new record deleted": new.replace(record + "\n", ""),
            "new checksum damaged": new.replace(record, record[:-1] + "!"),
            "unattributed name note": body,
        }
        for label, text in inputs.items():
            entries = parse_text_glossary(text, "术语表.txt")
            for mode in ("matching", "all"):
                for lines in (("恋愛、光線について",), ("恋愛、光線について", "愛ちゃんと光くんです")):
                    with self.subTest(damage=label, mode=mode, lines=len(lines)):
                        req = RequestContext((), glossary=entries, glossary_mode=mode)
                        messages, qwen = assemble_translation_request(lines,
                            prompt_spec=TranslationPromptSpec("Japanese", "Chinese", "translate", False), request_context=req)
                        self.assertFalse(any("小爱" in m["content"] or "小光" in m["content"]
                                             for m in messages if m["role"] == "system"))
                        prompts = [qwen]
                        for template in (LocalSakura, LocalGalTransl):
                            model = template("日本語", "简体中文")
                            response = {"done": True, "done_reason": "stop", "response": "\n".join("译文" for _ in lines)}
                            with (mock.patch.object(pcfg.module, "llm_glossary_mode", mode),
                                  mock.patch.object(model, "_generate", return_value=response) as infer):
                                model._group(list(lines), entries, [], None, "unused")
                            prompts.append(infer.call_args.args[-1])
                        for prompt in prompts:
                            self.assertEqual(("小爱" in prompt, "小光" in prompt), (len(lines) > 1,) * 2)
                            if len(lines) > 1:
                                self.assertEqual(prompt.count("仅适用于第2项"), 2)

    def test_manual_split_survives_reopen_and_siblings_are_not_automatically_merged(self) -> None:
        def groups(texts: list[str], memory: nt.Memory):
            lines = [nt.Line("1.png", i, source, "") for i, source in enumerate(texts, 1)]
            return {n.ja: n.person for n in nt.find_names(lines, memory)}
        corpus = ["山田太郎が来た。"]
        empty = nt.Memory()
        self.assertEqual(len(set(groups(corpus, empty).values())), 1)
        split = nt.Memory([nt.Person({"山田": "山田"}), nt.Person({"太郎": "太郎"})])
        self.assertEqual(len(set(groups(corpus, split).values())), 2)
        corpus.append("山田花子も来た。")
        self.assertEqual(len(set(groups(corpus, empty).values())), 3)
        previous = nt.Memory([nt.Person({"山田": "山田", "太郎": "太郎"})])
        sibling = groups(corpus[-1:], previous)
        self.assertNotEqual(sibling["山田"], sibling["花子"])
        self.assertEqual(len(set(groups(["太郎花子"], empty).values())), 2)


if __name__ == "__main__":
    unittest.main()
