"""Create a separate chapter for an explicit whole-chapter restart."""

from pathlib import Path
import shutil
import tempfile
import time
from uuid import uuid4

from PIL import Image
import pillow_jxl  # noqa: F401 - register JPEG XL with Pillow

from ballontranslator.utils.chapter_glossary import CHAPTER_GLOSSARY
import launch
from page_archive import ARCHIVE_DIR


# A retranslation skips detection and OCR. Carry the measured layout and
# original ink positions even if the translated frame has since moved.
# Old rich text, effects and transforms belong to the previous translation.
_SOURCE_FIELDS = (
    "xyxy", "lines", "language", "distance", "angle", "vec", "norm", "merged",
    "text", "_bounding_rect", "src_is_vertical", "det_model", "label", "region_mask",
    "bubble_shape", "bubble_layout", "_detected_font_size", "_detected_font_name",
    "_detected_font_confidence", "text_layout_version", "keep_original",
    "plain_text_panel", "panel_column_pitch", "overlay_columns", "overlay_marks", "overlay_layout_scale",
    "erase_mask", "kept_mask",
)
_SOURCE_STYLE = ("font_size", "vertical", "alignment", "vertical_alignment", "frgb", "srgb", "stroke_width")


def _source_block(block: dict, page: str, number: int) -> dict:
    if not isinstance(block, dict):
        raise ValueError(f"{page} 第 {number} 框的记录有误，请检查工程。")
    text = block.get("text")
    if not (isinstance(text, str) or isinstance(text, list) and all(isinstance(s, str) for s in text)) \
            or not launch._block_text(block).strip():
        raise ValueError(f"{page} 第 {number} 框缺少日文原文，请先补齐或从头重跑。")
    source = {key: block[key] for key in _SOURCE_FIELDS if key in block}
    # A translation typed over a preserved box takes precedence even after
    # the new chapter drops the old translation text.
    if "keep_original" in source:
        if not isinstance(source["keep_original"], bool):
            raise ValueError(f"{page} 第 {number} 框的原图保留标记有误，请检查工程。")
        source["keep_original"] = launch.keeps_original(block)
    style = block.get("fontformat")
    if isinstance(style, dict):
        source["fontformat"] = {key: style[key] for key in _SOURCE_STYLE if key in style}
    source.update(translation="", rich_text="")
    return source


def _copy_mask(mask: Path, target: Path) -> None:
    # Decode even a same-format mask before publishing the new chapter.
    try:
        with Image.open(mask) as image:
            image.load()
            if mask.suffix != target.suffix:
                image.convert("L").save(target, quality=100, lossless=True, effort=3)
                return
    except (OSError, ValueError, SyntaxError, RuntimeError) as error:
        raise ValueError(f"无法读取或转换蒙版 {mask.name}：{error}") from error
    shutil.copyfile(mask, target)


def _translation_inputs(folder: Path, files: list[Path], draft: Path, config: dict) -> dict:
    ext = config.get("intermediate_imgsave_ext", ".png")
    if ext not in (".png", ".jxl"):
        raise ValueError("请先将中间图片格式设为 PNG 或 JXL。")
    launch.reject_project_links(folder, [f"imgtrans_{folder.name}.json", "mask"])
    try:
        pages, info = launch.checked_project(folder)
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError("工程的页面或进度记录损坏，请先检查工程。") from error
    if not pages or not isinstance(info, dict):
        raise ValueError("本章还没有检测和识别结果，请先完成识别或从头重跑。")

    (draft / "mask").mkdir()
    sources, progress = {}, {}
    for page in files:
        name = page.name
        blocks = pages.get(name)
        record = info.get(name)
        code = record.get("finish_code") if isinstance(record, dict) else None
        if not isinstance(blocks, list) or type(code) is not int or code < 0 or code & 3 != 3:
            raise ValueError(f"{name} 未完成检测或识别，请先补齐或从头重跑。")
        sources[name] = [_source_block(block, name, i) for i, block in enumerate(blocks, 1)]
        progress[name] = {key: record[key] for key in ("width", "height") if key in record}
        progress[name]["finish_code"] = 3  # Detection + OCR only. Inpaint and typesetting run together.
        # The editor reads the latest mask, while the queue checks the configured
        # extension. Never use a stale mask if the user changed the image format.
        masks = [folder / "mask" / (page.stem + suffix) for suffix in (".jxl", ".png")]
        launch.reject_project_links(folder / "mask", [p.name for p in masks])
        mask = max((p for p in masks if p.is_file()), key=lambda p: p.stat().st_mtime, default=None)
        if mask is None and not blocks:
            continue
        if mask is None or not launch.result_available(mask):
            raise ValueError(f"{name} 缺少有效蒙版，请先补齐或从头重跑。")
        _copy_mask(mask, draft / "mask" / (page.stem + ext))
    return {"pages": sources, "image_info": progress, "current_img": files[0].name}


def create_rerun(folder: Path, config: dict, *, from_scratch: bool) -> Path:
    """Publish an independent chapter only after its complete inputs have been copied.

    >>> create_rerun(Path("工程/示例").resolve(), {}, from_scratch=False)  # doctest: +SKIP
    WindowsPath('工程/示例 · 重译')
    """
    if folder.resolve() != folder or folder not in launch._library():
        raise ValueError("只能重跑「工程」中的本地章节。")
    launch.reject_project_links(folder, [launch.MARKER, CHAPTER_GLOSSARY, ARCHIVE_DIR])
    if (folder / ARCHIVE_DIR / ".移出中").exists():
        raise ValueError("本章有未完成的页面移出操作，请先重新打开原工程。")
    files = launch.image_files(folder)
    if not files or len({file.stem.casefold() for file in files}) != len(files):
        raise ValueError("本章没有可用页面或页面同名，请检查工程。")
    launch.reject_project_links(folder, [p.name for p in files])
    glossary = folder / CHAPTER_GLOSSARY
    label = folder.name + (" · 重跑" if from_scratch else " · 重译")
    # An independent identity also prevents the legacy import-by-identical-pages
    # migration from claiming this copy when the user drops the source again.
    token = uuid4().hex
    source = {"rerun": token}
    with tempfile.TemporaryDirectory(prefix=".rerun-", dir=launch.PROJECTS) as temp:
        draft = Path(temp) / "chapter"
        draft.mkdir()
        project = None if from_scratch else _translation_inputs(folder, files, draft, config)
        if glossary.exists():
            shutil.copyfile(glossary, draft / CHAPTER_GLOSSARY)
        for page in files:
            if not launch.result_available(page):
                raise ValueError(f"原图缺失或为空：{page.name}")
            shutil.copyfile(page, draft / page.name)

        # Resolve both names after the slow copies, under the same lock as imports
        # and output migrations. No output directory is created on failure.
        with launch._OUTPUT_ASSIGNMENT:
            dest, exists = launch.import_destination(label, source, [])
            if exists or dest.exists() or dest.is_symlink() or dest.is_junction():
                raise FileExistsError(f"章节目录已被占用：{dest.name}")
            claims = launch.OutputClaims()
            item = "rerun:" + token
            output = claims.root("重跑", dest.name, item)
            if project is not None:
                project["directory"] = str(dest)
                launch.write(draft / f"imgtrans_{dest.name}.json", project)
            launch.write(draft / launch.MARKER, {
                "complete": False, "import_source": source, "imported_at": time.time(),
                "drop_index": 0, "output_item": item, "output": output,
            })
            draft.rename(dest)
    return dest
