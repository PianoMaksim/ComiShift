"""Whole-chapter reruns keep the source project, edits and exports intact."""

from dataclasses import fields
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import pillow_jxl  # noqa: F401 - register JPEG XL with Pillow

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

import launch  # noqa: E402
from chapter_rerun import create_rerun  # noqa: E402
from page_archive import ARCHIVE_DIR, archive_pages  # noqa: E402

CONFIG = {"intermediate_imgsave_ext": ".png", "imgsave_ext": ".png"}


def snapshot(folder: Path) -> dict[Path, bytes]:
    return {file.relative_to(folder): file.read_bytes() for file in folder.rglob("*") if file.is_file()}


class ChapterRerunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(launch, "PROJECTS", self.root / "工程"))
        self.enterContext(patch.object(launch, "OUTPUT", self.root / "翻译结果"))
        self.original = self.root / "原稿"
        self.original.mkdir()
        for page in ("01.png", "02.png", "03.png"):
            Image.new("RGB", (20, 30), "white").save(self.original / page)
        self.source, = launch.import_inputs([self.original])[0]
        self.project = self.source / f"imgtrans_{self.source.name}.json"
        self.mask = self.source / "mask" / "01.png"
        self.mask.parent.mkdir()
        Image.new("L", (20, 30), 255).save(self.mask)
        self.data = {
            "pages": {
                "01.png": [{
                    "xyxy": [0, 0, 10, 10], "text": ["こんにちは"], "translation": "手工精修",
                    "rich_text": "<b>手工精修</b>", "text_alpha_mask": {"version": 1},
                    "fontformat": {"font_size": 12, "vertical": True, "text_effects": ["old"]},
                }],
                "02.png": [], "03.png": [],
            },
            "image_info": {
                "01.png": {"finish_code": 15, "width": 20, "height": 30, "translation_target": "简体中文",
                           "llm_visual_summary": {"old": True}},
                "02.png": {"finish_code": 3}, "03.png": {"finish_code": 15},
            },
            "current_img": "03.png", "llm_compact_memory": {"old": True},
        }
        launch.write(self.project, self.data)
        (self.source / "术语表.txt").write_bytes("青木->青木\r\n".encode("utf-8"))
        for relative in ("result/01.png", "inpainted/01.png", "assets/edit.png", "排版复核.json", ".人名复核.json"):
            path = self.source / relative
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"old")
        archive_pages(self.source, ["03.png"], launch.PROJECTS)
        self.output = launch.chapter_output(self.source)
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "01.png").write_bytes(b"finished")

    def test_retranslation_starts_at_translation_with_only_the_current_inputs(self) -> None:
        before = snapshot(self.root)
        copy = create_rerun(self.source, CONFIG, from_scratch=False)
        self.assertFalse(launch.read(copy / launch.MARKER)["complete"])
        self.assertEqual(launch.chapter_status(copy, CONFIG)["stage"], 2)
        self.assertEqual(launch.protected_pages(copy, CONFIG), set())
        self.assertEqual(launch.stage_targets(copy, 8, CONFIG, set()), (["01.png", "02.png"], set()))
        self.assertEqual((copy / "mask" / self.mask.name).read_bytes(), self.mask.read_bytes())
        self.assertEqual((copy / "术语表.txt").read_bytes(), (self.source / "术语表.txt").read_bytes())
        native = launch.read(copy / f"imgtrans_{copy.name}.json")
        self.assertEqual(native["directory"], str(copy))
        self.assertEqual(native["current_img"], "01.png")
        self.assertEqual(native["image_info"], {"01.png": {"finish_code": 3, "width": 20, "height": 30},
                                                 "02.png": {"finish_code": 3}})
        self.assertNotIn("llm_compact_memory", native)
        block, = native["pages"]["01.png"]
        self.assertEqual((block["text"], block["xyxy"]), (["こんにちは"], [0, 0, 10, 10]))
        self.assertEqual((block["translation"], block["rich_text"]), ("", ""))
        self.assertNotIn("text_alpha_mask", block)
        self.assertEqual(block["fontformat"], {"font_size": 12, "vertical": True})
        self.assertEqual({p.name for p in copy.iterdir()}, {"01.png", "02.png", "术语表.txt", "mask",
                                                            launch.MARKER, f"imgtrans_{copy.name}.json"})
        self.assertNotEqual(launch.chapter_output(copy), self.output)
        self.assertEqual(launch.import_inputs([self.original])[0], [self.source])
        self.assertEqual(launch.import_inputs([copy])[0], [copy])
        self.assertEqual(before, {p: (self.root / p).read_bytes() for p in before})

    def test_retranslation_keeps_detection_geometry_styles_and_original_ink(self) -> None:
        from ballontranslator.utils.erase_mask import pack_mask
        from ballontranslator.utils.textblock import TextBlock

        style = dict(font_size=9, vertical=True, alignment=2, vertical_alignment=1,
                     frgb=[210, 30, 20], srgb=[255, 255, 255], stroke_width=0.14)
        # This bubble was moved away from the original ink. The panel is a
        # legacy box without a record. The pasted overlay explicitly owns none.
        bubble = dict(
            xyxy=[12, 15, 19, 26], _bounding_rect=[11, 14, 9, 14], text=["雨"], language="ja",
            lines=[[[12, 15], [19, 15], [19, 26], [12, 26]]], src_is_vertical=True,
            angle=5, distance=[1], vec=[0, 1], norm=1, merged=True, region_mask=[[255]],
            det_model="koharu", label="text", _detected_font_size=9, _detected_font_name="Noto",
            _detected_font_confidence=0.8, text_layout_version=1, keep_original=False,
            bubble_layout=True, bubble_shape=dict(
                frame=[11, 14, 9, 14], nodes=[[x, y] * 3 for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))],
            ),
            erase_mask=pack_mask([[1, 1], [1, 0]], 1, 2),
        )
        panel = dict(xyxy=[11, 0, 20, 12], text=["雪"], label="text", src_is_vertical=True,
                     plain_text_panel=True, panel_column_pitch=14.5, kept_mask=pack_mask([[1, 0, 1]], 14, 2))
        overlay = dict(xyxy=[0, 12, 10, 30], text=["空"], label="text", src_is_vertical=True,
                       overlay_columns=[[6, 12, 9, 30], [0, 12, 4, 22]], overlay_layout_scale=None,
                       overlay_marks=[[9, 15, 10, 16]], erase_mask=[], fontformat=style)
        discarded = dict(text_alpha_mask={"version": 1}, region_inpaint_dict=None, deprecated_attributes={})
        reset = dict(translation="", rich_text="")
        # Every new TextBlock field needs a deliberate rerun policy, including
        # optional fields absent from a default block's serialized dictionary.
        self.assertEqual({f.name for f in fields(TextBlock)}, set(bubble | panel | overlay | discarded | reset))

        data = launch.read(self.project)
        source = [bubble, panel, overlay]
        blocks = [dict(b, **discarded, translation="旧译", rich_text="<b>旧译</b>") for b in source]
        blocks[-1]["fontformat"] = dict(style, italic=True, text_effects=["old"], text_transform=["old"])
        data["pages"]["01.png"] = blocks
        launch.write(self.project, data)
        copy = create_rerun(self.source, CONFIG, from_scratch=False)
        copied = launch.checked_project(copy)[0]["01.png"]
        for expected, actual in zip(source, copied, strict=True):
            with self.subTest(text=expected["text"]):
                self.assertEqual(actual, expected | reset)
        moved, caption, title = (TextBlock(**b) for b in copied)
        self.assertTrue(moved.bubble_layout)
        self.assertTrue(caption.uses_panel_layout)
        self.assertTrue(title.uses_overlay_layout)
        self.assertIsNone(title.overlay_layout_scale)
        self.assertEqual([moved.erase_mask, caption.erase_mask, title.erase_mask], [bubble["erase_mask"], None, []])

    def test_restart_copies_active_originals_only_and_allocates_independent_names(self) -> None:
        self.project.write_bytes(b"invalid")
        occupied = launch.OUTPUT / "重跑" / (self.source.name + " · 重跑")
        occupied.mkdir(parents=True)
        fresh = [create_rerun(self.source, CONFIG, from_scratch=True) for _ in range(2)]
        self.assertEqual(len(set(fresh)), 2)
        self.assertEqual(len({self.output, occupied, *map(launch.chapter_output, fresh)}), 4)
        self.assertEqual({tuple(folders) for _, folders in launch.chapter_groups()},
                         {(self.source,), (fresh[0],), (fresh[1],)})
        for copy in fresh:
            self.assertEqual({p.name for p in copy.iterdir()}, {launch.MARKER, "01.png", "02.png", "术语表.txt"})
            self.assertEqual(launch.stage_targets(copy, 1, CONFIG, set()), (["01.png", "02.png"], set()))
            self.assertFalse((copy / "01.png").samefile(self.source / "01.png"))
            self.assertEqual((copy / "01.png").read_bytes(), (self.source / "01.png").read_bytes())

    def test_retranslation_refuses_missing_input_or_invalid_progress_without_falling_back(self) -> None:
        for code in (0, 1, None, "3", -1):
            with self.subTest(code=code):
                self.data["image_info"]["01.png"]["finish_code"] = code
                launch.write(self.project, self.data)
                with self.assertRaisesRegex(ValueError, "01.png"):
                    create_rerun(self.source, CONFIG, from_scratch=False)
        self.data["image_info"]["01.png"]["finish_code"] = 15
        self.data["pages"]["01.png"][0]["text"] = [" "]
        launch.write(self.project, self.data)
        with self.assertRaisesRegex(ValueError, "第 1 框"):
            create_rerun(self.source, CONFIG, from_scratch=False)
        self.data["pages"]["01.png"][0]["text"] = ["原文"]
        launch.write(self.project, self.data)
        self.mask.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "蒙版"):
            create_rerun(self.source, CONFIG, from_scratch=False)
        self.assertEqual(list(launch.PROJECTS.iterdir()), [self.source])

    def test_mixed_masks_use_latest_pixels_in_the_queue_format(self) -> None:
        data = launch.read(self.project)
        data["pages"]["02.png"] = data["pages"]["01.png"]
        launch.write(self.project, data)
        pixels = bytes(range(200)) * 3
        Image.frombytes("L", (20, 30), pixels).save(self.mask)
        older = self.mask.with_name("02.png")
        Image.new("L", (20, 30), 0).save(older)
        os.utime(older, (1000, 1000))
        latest = older.with_suffix(".jxl")
        Image.frombytes("L", (20, 30), pixels[::-1]).save(latest, lossless=True)
        before = snapshot(self.source)
        for ext in (".png", ".jxl"):
            with self.subTest(ext=ext):
                config = dict(CONFIG, intermediate_imgsave_ext=ext)
                copy = create_rerun(self.source, config, from_scratch=False)
                self.assertEqual(launch.chapter_status(copy, config)["stage"], 2)
                masks = copy / "mask"
                self.assertEqual({p.name for p in masks.iterdir()}, {"01" + ext, "02" + ext})
                for source, expected in ((self.mask, pixels), (latest, pixels[::-1])):
                    target = masks / (source.stem + ext)
                    if source.suffix == ext:
                        self.assertEqual(target.read_bytes(), source.read_bytes())
                    with Image.open(target) as image:
                        self.assertEqual(image.format, Image.registered_extensions()[ext])
                        self.assertEqual(image.convert("L").tobytes(), expected)
        self.assertEqual(snapshot(self.source), before)

    def test_corrupt_latest_mask_never_falls_back_or_publishes_a_copy(self) -> None:
        self.mask.with_suffix(".jxl").write_bytes(b"invalid")
        os.utime(self.mask, (1000, 1000))
        before = snapshot(self.root)
        for ext in (".png", ".jxl"):
            with self.subTest(ext=ext), self.assertRaisesRegex(ValueError, "01.jxl"):
                create_rerun(self.source, dict(CONFIG, intermediate_imgsave_ext=ext), from_scratch=False)
        self.assertEqual(list(launch.PROJECTS.iterdir()), [self.source])
        self.assertEqual(snapshot(self.root), before)

    def test_truncated_same_format_mask_is_rejected_even_with_a_valid_older_mask(self) -> None:
        older = self.mask.with_suffix(".jxl")
        Image.new("L", (20, 30), 0).save(older, lossless=True)
        os.utime(older, (1000, 1000))
        # Keep the PNG and IDAT headers but remove the compressed pixels.
        png = self.mask.read_bytes()
        self.mask.write_bytes(png[:png.index(b"IDAT") + 4])
        with Image.open(self.mask) as image:
            self.assertEqual(image.size, (20, 30))
            with self.assertRaises(OSError):
                image.load()

        before = snapshot(self.root)
        with self.assertRaisesRegex(ValueError, r"01\.png"):
            create_rerun(self.source, CONFIG, from_scratch=False)
        self.assertEqual(list(launch.PROJECTS.iterdir()), [self.source])
        self.assertEqual(snapshot(self.root), before)

    def test_interrupted_copy_and_failed_publication_leave_no_draft(self) -> None:
        before = snapshot(self.root)
        for target in ("chapter_rerun.shutil.copyfile", "chapter_rerun.Path.rename"):
            with self.subTest(target=target), patch(target, side_effect=OSError("full")):
                with self.assertRaisesRegex(OSError, "full"):
                    create_rerun(self.source, CONFIG, from_scratch=False)
                self.assertEqual(list(launch.PROJECTS.iterdir()), [self.source])
                self.assertEqual(before, snapshot(self.root))

    def test_rejects_unmanaged_sources_and_interrupted_page_moves(self) -> None:
        with self.assertRaisesRegex(ValueError, "工程"):
            create_rerun(self.original, CONFIG, from_scratch=True)
        (self.source / ARCHIVE_DIR / ".移出中").mkdir()
        with self.assertRaisesRegex(ValueError, "移出"):
            create_rerun(self.source, CONFIG, from_scratch=True)
        self.assertEqual(list(launch.PROJECTS.iterdir()), [self.source])

    def test_linked_inputs_are_not_copied(self) -> None:
        for path in (self.mask, self.source / "术语表.txt", self.source / "01.png", self.project):
            with self.subTest(path=path):
                # A Windows junction/symlink check must also work in accounts
                # which cannot create symbolic links.
                with patch.object(Path, "is_symlink", lambda file: file == path):
                    with self.assertRaisesRegex(ValueError, "链接"):
                        create_rerun(self.source, CONFIG, from_scratch=False)
        self.assertEqual(list(launch.PROJECTS.iterdir()), [self.source])
