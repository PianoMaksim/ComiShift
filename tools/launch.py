"""Chapter import, status, stage planning and exports shared by the portable editor."""
from datetime import datetime
import filecmp
import glob
from collections import Counter
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from threading import Lock
from typing import Callable, Optional
import zipfile
import zlib

from natsort import natsort_keygen, natsorted

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portable import ROOT
from page_archive import ARCHIVE_DIR, archived_images, recover_page_move
from name_recovery import FILE as NAME_WORK_FILE, NameWork, WAITING, name_review, read_name_work
from ballontranslator.utils.review_marks import PAGE_MARKS, dialogue_stamp, still_acknowledged


STAGES = ((1, "检测"), (2, "OCR"), (8, "翻译"), (4, "修补与嵌字"))
EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".webp", ".jxl"}
ARCHIVES = {".zip", ".cbz", ".7z", ".cb7"}
IMPORTABLE = EXTENSIONS | ARCHIVES | {".pdf"}
PROJECTS = ROOT / "工程"
# Finished pages, sorted by the kind of item each drop brought in.
OUTPUT = ROOT / "翻译结果"
MARKER = ".本地进度.json"
LAYOUT_REPORT = "排版复核.json"
# The reason listed for a page marked 待完成 on which the checks found nothing.
MARKED_TODO = "手动标为待完成"
# The queue creates this file to pause a stage: the stage process stops at its
# next stop check and exits, instead of being killed in the middle of GPU work.
STAGE_STOP = ROOT / "cache/stage-stop"
# Project outputs and archives live inside a chapter; they are never chapters.
_CHAPTER_OUTPUTS = {"mask", "inpainted", "result", ARCHIVE_DIR}
_natural = natsort_keygen()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def image_files(folder):
    return natsorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
                     key=lambda p: p.name)


def reopen_chapter(folder: Path) -> Path:
    recover_page_move(folder)
    if image_files(folder) or archived_images(folder):
        return folder
    raise ValueError("本章没有可处理的页面。")


def import_destination(name, source, files):
    """Where a chapter imported as ``name`` goes, and whether it is already there.

    A chapter imported before from the same source is reopened. A new one beside
    a namesake becomes 「name (2)」, 「name (3)」…; chapters imported before that
    naming keep their 「同名章节 (n)/name」 folders.
    """
    direct = PROJECTS / name
    numbered = re.compile(re.escape(name) + r" \((\d+)\)")
    candidates = [direct, *sorted((path for path in PROJECTS.glob(f"{glob.escape(name)} (*)")
                                   if numbered.fullmatch(path.name)),
                                  key=lambda path: int(numbered.fullmatch(path.name)[1]))]
    for group in sorted(PROJECTS.glob("同名章节 (*)")):
        if (group == direct or not group.is_dir() or group.resolve() != group
                or (group / MARKER).exists() or any(group.glob("imgtrans_*.json")) or image_files(group)):
            continue
        candidates.append(group / name)

    for dest in candidates:
        marker = dest / MARKER
        if dest.resolve() != dest or not marker.is_file():
            continue
        state = read(marker)
        previous = state.get("import_source")
        if previous == source:
            return dest, True
        # Older imports have no source record. Claim one only when its original
        # page names and bytes all match; edited translations and masks stay intact.
        if previous is None and files and "project_folder" not in source:
            recover_page_move(dest)
            copies = {page.name: page for page in archived_images(dest)}
            copies.update({page.name: page for page in image_files(dest)})
            if (copies.keys() == {page.name for page in files}
                    and all(filecmp.cmp(page, copies[page.name], shallow=False) for page in files)):
                state["import_source"] = source
                write(marker, state)
                return dest, True

    number = 1
    while True:
        dest = direct if number == 1 else PROJECTS / f"{name} ({number})"
        if not dest.exists() and not dest.is_symlink():
            return dest, False
        number += 1


def reject_project_links(directory, names):
    for name in names:
        path = Path(directory) / name
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"工程内有指向其他位置的链接，无法完整复制：{path}")
    return ()


def copy_existing_chapter(folder, draft):
    shutil.copytree(folder, draft, ignore=reject_project_links, copy_function=shutil.copyfile)
    project = draft / f"imgtrans_{folder.name}.json"
    if project.is_file():
        data = read(project)
        pages = data.get("pages") if isinstance(data, dict) else None
        if not isinstance(pages, dict) or any(
                not isinstance(blocks, list) or any(not isinstance(block, dict) for block in blocks)
                for blocks in pages.values()):
            raise ValueError(f"工程文件的页面或文字框格式有误：{project.name}")
        info = data.get("image_info", {})
        if not isinstance(info, dict) or any(not isinstance(record, dict) for record in info.values()):
            raise ValueError(f"工程文件的页面状态格式有误：{project.name}")
    marker = draft / MARKER
    if not marker.is_file():
        # A native-only project may contain hand edits without completion flags;
        # the queue protects such pages instead of overwriting them.
        return {"complete": False}
    state = read(marker)
    if not isinstance(state, dict) or not isinstance(state.get("complete"), bool):
        raise ValueError(f"本章的 {MARKER} 格式有误。")
    return state


def _publish(name: str, source: dict, files: list[Path], fill: Callable[[Path], dict],
             imported_at: Optional[float], drop: Optional[dict]) -> Path:
    """Reopen the chapter imported from ``source``, or write a new one with ``fill``."""
    dest, existing = import_destination(name, source, files)
    if existing:
        return reopen_chapter(dest)
    # Publish the project only after every page was written successfully.
    with tempfile.TemporaryDirectory(prefix=".import-", dir=PROJECTS) as temp:
        draft = Path(temp) / "chapter"
        state = fill(draft)
        # The editor finds a project by its folder's name, and a copied project
        # can get a new one, e.g. 「卷1 · 第1话」 or a numbered name beside a namesake.
        own = draft / f"imgtrans_{dest.name}.json"
        natives = [path for path in draft.glob("imgtrans_*.json") if path != own]
        if not own.exists() and len(natives) == 1:
            natives[0].rename(own)
        state["import_source"] = source
        # One drop shares a timestamp so its chapters stay together and in order.
        state["imported_at"] = imported_at or time.time()
        state.update(drop or {})
        # A library scan may have migrated an old chapter into the planned path while this PDF was rendering.
        with _OUTPUT_ASSIGNMENT:
            if drop and (wanted := _recorded_output(drop)) and _safe_output(wanted).exists():
                state["output"] = OutputClaims().free_leaf(wanted)
            write(draft / MARKER, state)
            dest.parent.mkdir(exist_ok=True)
            draft.rename(dest)
    return dest


def project_for_inputs(paths, imported_at=None, drop: Optional[dict] = None,
                       name: Optional[str] = None, source: Optional[dict] = None):
    """Return the chapter copy for one folder, one set of images or one PDF, importing it once.

    ``name`` and ``source`` replace the ones derived from the paths, as for pages
    unpacked from an archive; ``drop`` adds the drop's fields to a new chapter.
    """
    selected = list(dict.fromkeys(Path(path).resolve() for path in paths))
    if not selected:
        raise ValueError("请拖入一个漫画文件夹，或选择要处理的图片。")
    PROJECTS.mkdir(exist_ok=True)
    if len(selected) == 1 and selected[0].suffix.lower() == ".pdf" and selected[0].is_file():
        pdf = selected[0]

        def render(draft: Path) -> dict:
            draft.mkdir()
            render_pdf(pdf, draft)
            return {"complete": False}

        return _publish(name or pdf.stem or "漫画", source or {"pdf": os.path.normcase(str(pdf))}, [],
                        render, imported_at, drop)
    folder_drop = len(selected) == 1 and selected[0].is_dir()
    if folder_drop:
        folders = selected
    else:
        if not all(page.is_file() and page.suffix.lower() in EXTENSIONS for page in selected):
            raise ValueError("请一次拖入一个文件夹，或一组 BMP、JPG、PNG、WebP、JXL 图片。")
        folders = list(dict.fromkeys(page.parent for page in selected))

    external_project = None
    for folder in folders:
        managed = (folder / MARKER).is_file()
        native = folder / f"imgtrans_{folder.name}.json"
        if not native.is_file() and any(folder.glob("imgtrans_*.json")):
            raise ValueError(f"工程文件名与章节目录不匹配。请确认原工程文件名为 {native.name}。")
        if not managed and not native.is_file():
            continue
        if not folder.is_relative_to(PROJECTS):
            if not folder_drop:
                raise ValueError("请拖入已有工程的整个章节文件夹，以保留译文、蒙版和排版。")
            if PROJECTS.is_relative_to(folder):
                raise ValueError("请拖入单独的章节目录。所选目录包含本程序的工程库。")
            external_project = folder
            continue
        if len(selected) == 1:
            return reopen_chapter(folder)

    files = image_files(selected[0]) if folder_drop else selected
    if not files and not (external_project and archived_images(external_project)):
        raise ValueError("所选文件夹中没有支持的漫画图片。请直接选择含页面图片的那一级文件夹。")
    if len({page.stem.casefold() for page in files}) != len(files):
        raise ValueError("所选页面去掉扩展名后有重名。请给图片副本改成不同的文件名后再导入。")
    if name is None:
        if folder_drop:
            name = selected[0].name
        elif len(files) == 1:
            name = files[0].stem
        else:
            name = folders[0].name if len(folders) == 1 else "所选页面"
    name = name or "漫画"
    if external_project:
        source = {"project_folder": os.path.normcase(str(external_project))}
    elif source is None:
        source = ({"folder": os.path.normcase(str(selected[0]))} if folder_drop
                  else {"files": sorted(os.path.normcase(str(page)) for page in files)})

    def copy_pages(draft: Path) -> dict:
        if external_project:
            return copy_existing_chapter(external_project, draft)
        draft.mkdir()
        for page in files:
            shutil.copyfile(page, draft / page.name)
        return {"complete": False}

    return _publish(name, source, files, copy_pages, imported_at, drop)


def checked_project(folder):
    file = folder / f"imgtrans_{folder.name}.json"
    if not file.exists():
        return {}, {}
    data = read(file)
    pages, info = data["pages"], data.get("image_info", {})
    active = {f.name for f in image_files(folder)}
    missing = pages.keys() - active
    if missing and missing <= {path.name for path in archived_images(folder)}:
        # The native editor intentionally retains records for temporarily absent
        # images. Keep them available for restoration, outside the active run.
        pages = {name: blocks for name, blocks in pages.items() if name in active}
    if pages.keys() != active:
        raise RuntimeError("工程内页面与图片文件不一致。请在编辑器中检查后保存。")
    return pages, info


def result_available(path: Path) -> bool:
    """A missing or empty file is neither a completed stage nor an export."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def pending(folder, bit, config, project=None):
    pages, info = project if project is not None else checked_project(folder)
    if not pages:
        return [p.name for p in image_files(folder)]
    intermediate = config.get("intermediate_imgsave_ext", ".png")
    ext = config.get("imgsave_ext", ".png")
    missing = []
    for name, blocks in pages.items():
        if not info.get(name, {}).get("finish_code", 0) & bit:
            missing.append(name)
            continue
        stem = Path(name).stem
        needed = []
        if bit == 1 and blocks:
            needed.append(folder / "mask" / (stem + intermediate))
        elif bit == 4:
            needed.append(folder / "result" / (stem + ext))
            if blocks:
                needed.append(folder / "inpainted" / (stem + intermediate))
        if any(not result_available(file) for file in needed):
            missing.append(name)
    return missing


def _block_text(block) -> str:
    source = block.get("text") or ""
    return "".join(source) if isinstance(source, list) else source


def keeps_original(block: dict) -> bool:
    """Match the editor when a saved choice conflicts with a manual translation."""
    return block.get("keep_original") is True and not (block.get("translation") or block.get("rich_text"))


def pages_missing_text(folder, page_names=None, project=None) -> dict[str, list[int]]:
    pages, _ = project if project is not None else checked_project(folder)
    missing = {}
    if page_names is None:
        page_names = pages
    for page in page_names:
        for i, block in enumerate(pages[page], 1):
            if not _block_text(block).strip() or not (
                    str(block.get("translation") or "").strip() or keeps_original(block)):
                missing.setdefault(page, []).append(i)
    return missing


def verify_text(folder, page_names=None):
    missing = pages_missing_text(folder, page_names)
    if missing:
        examples = [f"{page} 第 {i} 框" for page, numbers in missing.items() for i in numbers]
        raise ValueError("这些框缺原文或译文，请在编辑器中补齐，或删除要保留原样的框。\n" + "\n".join(examples[:12]))


def _time_name(stamp: float) -> str:
    """A drop's time as a file name, e.g. ``2026-12-03 15.42``."""
    return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H.%M")


def _member_path(name: str) -> Optional[tuple[str, ...]]:
    """Relative parts of an archive member, or None for metadata and unsafe paths.

    >>> _member_path('卷1\\\\第1话/001.jpg'), _member_path('../x.jpg'), _member_path('__MACOSX/a.jpg')
    (('卷1', '第1话', '001.jpg'), None, None)
    """
    if name.startswith(("/", "\\")):
        return None
    parts = [part for part in name.replace("\\", "/").split("/") if part not in ("", ".")]
    if (not parts or ".." in parts or ":" in parts[0] or parts[0] == "__MACOSX"
            or any(part.startswith(".") for part in parts)):
        return None
    # Windows cannot store these characters, nor names ending in dots or spaces.
    return tuple(re.sub(r'[<>:"|?*\x00-\x1f]', "_", part).rstrip(". ") or "_" for part in parts)


def _zip_name(info: zipfile.ZipInfo) -> str:
    """A member's name; archives without the UTF-8 flag usually hold Japanese or Chinese names."""
    if info.flag_bits & 0x800:
        return info.filename
    raw = info.filename.encode("cp437")
    for codec in ("utf-8", "cp932", "gbk"):
        try:
            return raw.decode(codec)
        except UnicodeDecodeError:
            pass
    return info.filename


def unpack_archive(archive: Path, staging: Path) -> Path:
    """Extract an archive's images and PDFs; return the folder holding its content.

    A single folder wrapping everything is skipped, so ``第1话.zip`` holding
    ``第1话/001.jpg`` is one chapter rather than a group of one.
    """
    wanted = EXTENSIONS | {".pdf"}
    locked = "压缩包有密码，请先解压后拖入文件夹。"
    staging.mkdir(parents=True)
    try:
        if archive.suffix.lower() in (".zip", ".cbz"):
            with zipfile.ZipFile(archive) as bundle:
                for info in bundle.infolist():
                    parts = None if info.is_dir() else _member_path(_zip_name(info))
                    if parts is None or Path(parts[-1]).suffix.lower() not in wanted:
                        continue
                    if info.flag_bits & 0x1:
                        raise ValueError(locked)
                    target = staging.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(info) as source, target.open("wb") as copy:
                        shutil.copyfileobj(source, copy)
        else:
            import py7zr
            from py7zr import exceptions
            try:
                with py7zr.SevenZipFile(archive) as bundle:
                    if bundle.needs_password():
                        raise ValueError(locked)
                    names = [name for name in bundle.getnames() if _member_path(name)
                             and Path(name).suffix.lower() in wanted]
                    raw = staging / ".7z"
                    if names:
                        bundle.extract(path=raw, targets=names)
            except (exceptions.ArchiveError, exceptions.Bad7zFile, exceptions.CrcError,
                    exceptions.DecompressionError, exceptions.PasswordRequired,
                    exceptions.UnsupportedCompressionMethodError, exceptions.AbsolutePathError) as error:
                raise ValueError(f"压缩包无法读取：{error}") from error
            for file in [path for path in raw.rglob("*") if path.is_file()] if raw.is_dir() else []:
                parts = _member_path(file.relative_to(raw).as_posix())
                if parts is not None:
                    target = staging.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    file.replace(target)
            shutil.rmtree(raw, ignore_errors=True)
    except (zipfile.BadZipFile, EOFError, zlib.error) as error:
        raise ValueError(f"压缩包无法读取（可能已损坏）：{error}") from error
    except NotImplementedError as error:
        raise ValueError("压缩包用了不支持的压缩方式，请先解压后拖入文件夹。") from error
    except RuntimeError as error:
        # zipfile reports encrypted members it cannot open this way.
        raise ValueError(locked) from error
    content = staging
    while True:
        entries = [entry for entry in content.iterdir() if not entry.name.startswith(".")]
        if len(entries) != 1 or not entries[0].is_dir():
            return content
        content = entries[0]


def _keep_scan(page, stem: Path) -> bool:
    """Save a page's only image unchanged when it is a JPEG filling the page."""
    import pypdfium2.raw as pdfium_c
    from PIL import Image
    if page.get_rotation():
        return False
    images = []
    for item in page.get_objects():
        if item.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            images.append(item)
        # Scans often carry invisible OCR text; any other drawing must be rendered.
        elif item.type != pdfium_c.FPDF_PAGEOBJ_TEXT:
            return False
    if len(images) != 1 or images[0].get_filters() != ["DCTDecode"]:
        return False
    image = images[0]
    left, bottom, right, top = image.get_bounds()
    width, height = page.get_size()
    a, b, c, d, _, _ = image.get_matrix().get()
    if b or c or a <= 0 or d <= 0 or (right - left) * (top - bottom) < 0.97 * width * height:
        return False
    target = stem.with_suffix(".jpg")
    with target.open("wb") as copy:
        image.extract(copy)
    with Image.open(target) as check:
        # CMYK and other JPEG colour models do not survive the editor unchanged.
        if check.mode in ("L", "RGB"):
            return True
    target.unlink()
    return False


def render_pdf(pdf: Path, folder: Path) -> None:
    """Write each page of a PDF into ``folder`` as 001.jpg/001.png and so on.

    Scanned pages keep their original JPEG; other pages render at 300 dpi with
    the long side capped at 2400 pixels.
    """
    import pypdfium2 as pdfium
    try:
        document = pdfium.PdfDocument(pdf)
    except pdfium.PdfiumError as error:
        raise ValueError(f"PDF 无法打开（可能有密码或已损坏）：{error}") from error
    try:
        count = len(document)
        if not count:
            raise ValueError("PDF 里没有页面。")
        digits = max(3, len(str(count)))
        for index in range(count):
            page = document[index]
            try:
                stem = folder / f"{index + 1:0{digits}d}"
                if not _keep_scan(page, stem):
                    width, height = page.get_size()
                    scale = min(300 / 72, 2400 / max(width, height, 1))
                    page.render(scale=scale).to_pil().convert("RGB").save(stem.with_suffix(".png"))
            finally:
                page.close()
    finally:
        document.close()


def chapter_sources(folder: Path, depth: int = 3) -> list[tuple[tuple[str, ...], Path]]:
    """Chapters under a folder as (name parts, source) in natural order.

    A folder holding a project is one chapter whose outputs are never searched.
    Otherwise its own pages form one chapter, and every PDF, archive and
    subfolder beside them adds its own.
    """
    if (folder / MARKER).is_file() or any(folder.glob("imgtrans_*.json")):
        return [((), folder)]
    found = [((), folder)] if image_files(folder) else []
    if depth == 0:
        return found
    for entry in natsorted(folder.iterdir(), key=lambda entry: entry.name):
        if entry.name.startswith("."):
            continue
        if entry.is_dir() and entry.name not in _CHAPTER_OUTPUTS:
            found.extend(((entry.name, *parts), source) for parts, source in chapter_sources(entry, depth - 1))
        elif entry.is_file() and entry.suffix.lower() in ARCHIVES | {".pdf"}:
            found.append(((entry.stem,), entry))
    return found


def _library() -> list[Path]:
    found = []
    if not PROJECTS.is_dir():
        return found
    for entry in PROJECTS.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if (entry / MARKER).is_file():
            found.append(entry)
        elif entry.name.startswith("同名章节 ("):
            found.extend(child for child in entry.iterdir() if child.is_dir() and (child / MARKER).is_file())
    return found


_SHARED_OUTPUT_NOTE = ".旧版共用译图.txt"
_OUTPUT_ASSIGNMENT = Lock()


def _recorded_output(state: dict) -> Optional[str]:
    value = state.get("output") if isinstance(state, dict) else None
    parts = _member_path(value) if isinstance(value, str) else None
    if parts and len(parts) >= 2 and "/".join(parts) == value:
        return value
    return None


def _safe_output(relative: str) -> Path:
    path = OUTPUT / relative
    if path.resolve() != path:
        raise ValueError(f"译图目录指向其他位置，请检查：{path}")
    return path


def _directory_spelling(relative: str, *, keep_existing: bool = False) -> str:
    """Leave the filename namespace below each dropped item available for rendered pages."""
    parts = relative.split("/")
    for i in range(2, len(parts)):
        if Path(parts[i]).suffix.lower() in EXTENSIONS:
            if not keep_existing or not _safe_output("/".join(parts[:i+1])).is_dir():
                parts[i] += " (章节)"
    return "/".join(parts)


class OutputClaims:
    """Index dropped-item roots and full chapter paths for one import or library scan.

    >>> claims = OutputClaims()
    >>> claims.register("文件夹/示例/章A", "source", Path("示例章节"))
    >>> Path("示例章节") in claims.chapters["文件夹/示例/章a"]
    True
    """

    def __init__(self) -> None:
        self.roots: dict[str, str] = {}
        self.chapters: dict[str, set[Path]] = {}
        self.folders = _library()
        self.unresolved_stems: set[str] = set()
        self.isolated: set[str] = set()
        for folder in self.folders:
            try:
                state = read(folder / MARKER)
                if not isinstance(state, dict) or ("output" in state and not _recorded_output(state)):
                    raise ValueError("无效的输出目录记录")
            except (OSError, ValueError) as error:
                logging.getLogger(__name__).warning("无法读取章节的译图位置 %s：%s", folder / MARKER, error)
                # A broken legacy record may hide another claim on the exact same pages.
                try:
                    self.unresolved_stems.update(p.stem.casefold() for p in image_files(folder) + archived_images(folder))
                except (OSError, ValueError) as scan_error:
                    logging.getLogger(__name__).warning("无法核对本章的旧页面：%s", scan_error)
                continue
            if output := _recorded_output(state):
                self.register(output, state.get("output_item", ""), folder)
                if state.get("isolated_output") == output:
                    self.isolated.add(output.casefold())

    def register(self, output: str, item: str, folder: Path) -> None:
        key = output.casefold()
        self.roots.setdefault("/".join(key.split("/")[:2]), item)
        self.chapters.setdefault(key, set()).add(folder)

    def root(self, kind: str, name: str, item: str) -> str:
        stem = f"{kind}/{name.lstrip('.') or '_'}"
        candidate, number = stem, 2
        while True:
            key = candidate.casefold()
            if key in self.roots:
                if self.roots[key] == item:
                    break
            elif not _safe_output(candidate).exists():
                break
            candidate, number = f"{stem} ({number})", number + 1
        self.roots[key] = item
        return candidate

    def free_leaf(self, wanted: str) -> str:
        candidate, number = wanted, 2
        while (candidate.casefold() in self.chapters or _safe_output(candidate).exists()
               or candidate != wanted and candidate.casefold() in self.roots):
            candidate, number = f"{wanted} ({number})", number + 1
        return candidate

    def shared(self, relative: str) -> bool:
        path = _safe_output(relative)
        key = relative.casefold()
        owners = self.chapters.get(key, set())
        if len(owners) > 1 or (path / _SHARED_OUTPUT_NOTE).exists():
            return True
        if self.unresolved_stems and key not in self.isolated and owners and path.is_dir():
            native = next(iter(owners)) / "result"
            for page in image_files(path):
                if page.stem.casefold() in self.unresolved_stems:
                    source = native / page.name
                    if not source.is_file() or not filecmp.cmp(source, page, shallow=False):
                        return True
        return False

    def preserve_shared(self, relative: str) -> None:
        # A surviving chapter must still recognize old shared images after
        # the other claimant has migrated, or its project has been recycled.
        path = _safe_output(relative)
        if path.is_dir():
            try:
                with (path / _SHARED_OUTPUT_NOTE).open("x", encoding="utf-8") as note:
                    note.write("此目录曾由多个章节共用或旧译图归属不明。旧图已保留，各章会分别导出到新目录。\n")
            except FileExistsError:
                pass


def chapter_output(folder: Path, *, claims: Optional[OutputClaims] = None, blocked: Optional[Path] = None) -> Path:
    """Find the chapter's exclusive export path, including older projects."""
    claims = claims if claims is not None else OutputClaims()
    marker = folder / MARKER
    state = read(marker)
    output = _recorded_output(state)
    if (output and _directory_spelling(output, keep_existing=True) == output
            and _safe_output(output) != blocked and not claims.shared(output)):
        return _safe_output(output)
    # Only legacy assignments need a fresh inventory. Parallel scans, the open-folder
    # button and imports may have claimed the next suffix since this scan started.
    with _OUTPUT_ASSIGNMENT:
        current = OutputClaims()
        state = read(marker)
        output = _recorded_output(state)
        if output:
            wanted = _directory_spelling(output, keep_existing=True)
            if current.shared(output):
                current.preserve_shared(output)
            elif wanted == output and _safe_output(output) != blocked:
                return _safe_output(output)
            item = state.get("output_item", "")
        else:
            source = state.get("import_source")
            when = state.get("imported_at")
            if isinstance(source, dict) and "files" in source and isinstance(when, (int, float)):
                kind, name = "图片", _time_name(when)
            else:
                kind, name = "文件夹", folder.name
            item = "chapter:" + os.path.normcase(str(folder))
            wanted = current.root(kind, name, item)
        new_output = current.free_leaf(wanted)
        path = _safe_output(new_output)
        path.mkdir(parents=True)
        state.update(output=new_output, output_item=item, isolated_output=new_output)
        try:
            write(marker, state)
        except OSError:
            _remove_empty_parents(path / MARKER, OUTPUT)
            raise
        if output:
            logging.getLogger(__name__).warning("已为「%s」分配独立译图目录 %s，原位置 %s 已保留。", folder.name, new_output, output)
        return path


def name_render_candidates(folder: Path, names, info: dict) -> set[str]:
    """Pages already at the last stage or with a non-empty, hand-saved result."""
    result = folder / "result"
    existing = {p.stem for p in result.iterdir() if p.suffix.lower() in EXTENSIONS and result_available(p)} if result.is_dir() else set()
    return {name for name in names if info.get(name, {}).get("finish_code", 0) & 4 or Path(name).stem in existing}


def _copy_result(source: Path, target: Path, made: os.stat_result) -> None:
    """Publish a complete private copy beside its destination, including its mtime."""
    fd, name = tempfile.mkstemp(prefix=".export-", suffix=".part", dir=target.parent)
    os.close(fd)
    temp = Path(name)
    try:
        shutil.copy2(source, temp)
        size = temp.stat().st_size
        after = source.stat()
        if size == 0 or size != made.st_size or (made.st_ino, made.st_mtime_ns, size) != (after.st_ino, after.st_mtime_ns, after.st_size):
            raise OSError(f"{source.name} 的成品图未写完。")
        os.replace(temp, target)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError as error:
            logging.getLogger(__name__).warning("未能清理导出临时文件 %s：%s", temp, error)


def _chapter_renders(folder: Path, archived: list[Path]) -> set[str]:
    """Filenames that have a native render, including renders filed with removed pages."""
    render_dirs = {folder / "result", *(page.parent / "result" for page in archived)}
    return {path.name.casefold() for directory in render_dirs if directory.is_dir()
            for path in directory.iterdir() if path.suffix.lower() in EXTENSIONS and path.is_file()}


class ChapterScan:
    """Project and name records shared by a single list refresh of one chapter.

    >>> ChapterScan(Path('book')).folder == Path('book')
    True
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._revision: Optional[tuple] = None
        self._records: Optional[tuple[tuple[dict, dict], NameWork]] = None

    def records(self) -> tuple[tuple[dict, dict], NameWork]:
        # Saves replace the JSON files. Moving a page also changes the chapter directory.
        # Check again at export, after calculating status or migrating a legacy output path.
        revision = []
        for path in (self.folder, self.folder / f"imgtrans_{self.folder.name}.json", self.folder / NAME_WORK_FILE):
            try:
                stat = path.stat()
            except FileNotFoundError:
                revision.append(None)
            except OSError:
                break
            else:
                revision.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
        # Archived pages are nested by batch. Editing a batch does not touch the chapter directory.
        key = tuple(revision) if len(revision) == 3 and not (self.folder / ARCHIVE_DIR).is_dir() else None
        if key is None or self._records is None or self._revision != key:
            self._records = checked_project(self.folder), read_name_work(self.folder)
            self._revision = key
        return self._records


def export_results(folder: Path, config: dict, *, rendered_names: Optional[set[str]] = None,
                   claims: Optional[OutputClaims] = None, scan: Optional[ChapterScan] = None) -> int:
    """Copy the chapter's finished pages to its 翻译结果 folder; return how many changed.

    Pages deleted from the chapter leave the output too. Unfinished pages keep
    an earlier export until they are finished again.
    """
    # A library refresh also assigns legacy output paths to unfinished chapters.
    output = chapter_output(folder, claims=claims) if scan is not None else None
    (pages, info), recovery = scan.records() if scan is not None else (checked_project(folder), read_name_work(folder))
    ext = config.get("imgsave_ext", ".png")
    if not isinstance(ext, str) or ext.lower() not in EXTENSIONS:
        raise ValueError(f"无法导出这个图片格式：{ext}")
    ext = ext.lower()
    if rendered_names is not None and recovery.problem:
        raise ValueError(f'{recovery.problem} 请先在章节详情点「更新译图」修复记录。')
    # With an unreadable list there is no reliable way to select old results for delivery.
    # Keep existing exports in place until the user backs up the record and regenerates the images.
    waiting = (set(pages) if recovery.unknown_pages else set(recovery.data["pages"])) if rendered_names is None else set()
    finished = [Path(name).stem for name in pages
                if (name in rendered_names if rendered_names is not None else info.get(name, {}).get("finish_code", 0) & 4)
                and name not in waiting
                and result_available(folder / "result" / (Path(name).stem + ext))]
    if rendered_names is not None:
        missing = {Path(name).stem for name in rendered_names} - set(finished)
        if missing:
            raise OSError(f"{min(missing)} 的成品图未写完，请重试。")
    archived = archived_images(folder) if rendered_names is None else []
    active_stems = {Path(name).stem.casefold() for name in pages}
    removed = {page.stem for page in archived if page.stem.casefold() not in active_stems}
    if not finished and not removed:
        return 0
    if output is None:
        output = chapter_output(folder, claims=claims)
    filenames = {(stem + ext).casefold() for stem in finished}
    if output.is_dir() and any(p.name.casefold() in filenames and p.is_dir() for p in output.iterdir()):
        # An old child chapter or a user directory already occupies a required page filename.
        output = chapter_output(folder, claims=claims, blocked=output)
    renders = _chapter_renders(folder, archived)
    changed = 0
    for stem in finished:
        source, target = folder / "result" / (stem + ext), output / (stem + ext)
        made, kept = source.stat(), target.stat() if target.is_file() else None
        if rendered_names is not None or kept is None or (kept.st_size, kept.st_mtime_ns) != (made.st_size, made.st_mtime_ns):
            output.mkdir(parents=True, exist_ok=True)
            _copy_result(source, target, made)
            changed += 1
        for other in EXTENSIONS - {ext}:
            if (stem + other).casefold() in renders and (output / (stem + other)).is_file():
                (output / (stem + other)).unlink(missing_ok=True)
    for stem in removed:
        for other in EXTENSIONS:
            if (stem + other).casefold() in renders and (output / (stem + other)).is_file():
                (output / (stem + other)).unlink(missing_ok=True)
    return changed


# SHFileOperationW to the Recycle Bin, without Windows' own progress and error windows,
# but asking before anything that cannot be recycled is deleted for good.
_FO_DELETE = 3
_RECYCLE_FLAGS = 0x40 | 0x10 | 0x4 | 0x400 | 0x4000  # ALLOWUNDO NOCONFIRMATION SILENT NOERRORUI WANTNUKEWARNING


def recycle(path: Path) -> None:
    """Move a file or folder to the Recycle Bin."""
    import ctypes
    from ctypes import wintypes

    class Operation(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                    ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]

    if not path.exists():
        raise OSError(f"找不到：{path.name}")
    ole32 = ctypes.windll.ole32
    ole32.CoInitializeEx.restype = ctypes.c_long
    # The shell wants a single-threaded apartment, which worker threads do not start with.
    initialized = ole32.CoInitializeEx(None, 2) >= 0
    try:
        # The source list ends with an extra NUL.
        operation = Operation(None, _FO_DELETE, str(path) + "\0", None, _RECYCLE_FLAGS, False, None, None)
        result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    finally:
        if initialized:
            ole32.CoUninitialize()
    if operation.fAnyOperationsAborted:
        raise OSError(f"已取消，没有删除：{path.name}")
    if result:
        raise OSError(f"没能移到回收站（错误 0x{result:X}），可能有文件正被其他程序打开：{path.name}")


def chapter_export_files(folders: list[Path], claims: Optional[OutputClaims] = None) -> dict[Path, tuple[Path, ...]]:
    """Snapshot the direct published files that can be attributed to each chapter."""
    claims = claims if claims is not None else OutputClaims()
    result = {}
    for folder in folders:
        relative = _recorded_output(read(folder / MARKER))
        if not relative or claims.shared(relative):
            result[folder] = ()
            continue
        output = _safe_output(relative)
        archived = archived_images(folder)
        stems = {p.stem.casefold() for p in [*image_files(folder), *archived]}
        renders = _chapter_renders(folder, archived)
        result[folder] = tuple(path for path in output.iterdir()
                               if path.stem.casefold() in stems and path.name.casefold() in renders
                               and (relative.casefold() in claims.isolated or path.stem.casefold() not in claims.unresolved_stems)
                               and path.is_file() and path.resolve() == path) if output.is_dir() else ()
    return result


def output_pages(folders: list[Path]) -> int:
    return sum(map(len, chapter_export_files(folders).values()))


def _remove_empty_parents(path: Path, stop: Path) -> None:
    parent = path.parent
    try:
        while parent != stop and parent.is_relative_to(stop) and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent
    except OSError:
        pass


def delete_chapters(folders: list[Path], outputs: bool, *,
                    confirmed: Optional[dict[Path, tuple[Path, ...]]] = None) -> tuple[list[Path], list[str]]:
    """Move chapters to the Recycle Bin, and with ``outputs`` their translated pages too.

    Returns the chapters gone from 工程 and what could not be deleted. A
    同名章节 group or 翻译结果 folder left empty goes as well.
    """
    deleted, errors = [], []
    claims = OutputClaims()
    for folder in folders:
        # Only chapter folders of 工程 are ever deleted.
        if folder not in claims.folders or folder.resolve() != folder or not (folder / MARKER).is_file():
            errors.append(f"不是「工程」里的章节，没有删除：{folder}")
            continue
        try:
            try:
                relative = _recorded_output(read(folder / MARKER))
            except (OSError, ValueError):
                # Confirmation can still recycle the chapter itself when its output record is unreadable.
                relative = None
            if relative and claims.shared(relative):
                claims.preserve_shared(relative)
            files = chapter_export_files([folder], claims)[folder] if outputs and relative else ()
            if confirmed is not None:
                allowed = set(confirmed.get(folder, ()))
                files = tuple(path for path in files if path in allowed)
            recycle(folder)
        except (OSError, ValueError) as error:
            errors.append(str(error))
            continue
        deleted.append(folder)
        _remove_empty_parents(folder, PROJECTS)
        for path in files:
            try:
                recycle(path)
                _remove_empty_parents(path, OUTPUT)
            except OSError as error:
                errors.append(f"译图 {path.name}：{error}")
    return deleted, errors


def purge_removed_pages(folder: Path) -> int:
    """Move the pages deleted from a chapter (已移出页面) to the Recycle Bin; return how many.

    Their records leave the project file first: the editor keeps the records of
    absent pages so they can be restored, and records with neither an image nor
    an archived copy would make the chapter fail its consistency check.
    """
    recover_page_move(folder)
    removed = {path.name for path in archived_images(folder)}
    gone = removed - {path.name for path in image_files(folder)}
    project = folder / f"imgtrans_{folder.name}.json"
    if gone and project.is_file():
        data = read(project)
        pages, info = data.get("pages"), data.get("image_info")
        if isinstance(pages, dict) and gone & pages.keys():
            data["pages"] = {name: blocks for name, blocks in pages.items() if name not in gone}
            if isinstance(info, dict):
                data["image_info"] = {name: record for name, record in info.items() if name not in gone}
            write(project, data)
    archive = folder / ARCHIVE_DIR
    if archive.is_dir():
        recycle(archive)
    return len(removed)


def _item_chapters(item: Path, staging: Path) -> tuple[str, str, list[tuple[tuple[str, ...], list[Path], Optional[dict]]]]:
    """Kind, name and chapters of one dropped folder, PDF or archive.

    Each chapter is (name parts, pages to import, source record); a record of
    None lets ``project_for_inputs`` derive it from the pages.
    """
    suffix = item.suffix.lower()
    if item.is_dir():
        if PROJECTS.is_relative_to(item):
            raise ValueError("所选目录包含本程序的工程库，请拖入单独的章节目录。")
        kind, found = "文件夹", chapter_sources(item)
        if not found:
            raise ValueError("没有找到支持的漫画图片、PDF 或压缩包。")
    elif suffix == ".pdf":
        return "PDF", item.stem, [((), [item], None)]
    elif suffix in ARCHIVES:
        kind, found = "压缩包", [((), item)]
    elif suffix in (".rar", ".cbr"):
        raise ValueError("RAR 压缩包暂不支持，请先解压后拖入文件夹。")
    else:
        raise ValueError("不支持这种文件。可以拖入文件夹、图片、PDF，或 ZIP、CBZ、7Z 压缩包。")
    chapters = []
    for parts, source in found:
        if source.is_dir() or source.suffix.lower() == ".pdf":
            chapters.append((parts, [source], None))
            continue
        content = unpack_archive(source, staging / str(len(list(staging.iterdir()))))
        inside = chapter_sources(content)
        if not inside:
            raise ValueError(f"{source.name} 里没有支持的漫画图片或 PDF。")
        archive = os.path.normcase(str(source))
        names = Counter("/".join(sub).casefold() for sub, _ in inside)
        for sub, pages in inside:
            if pages.is_file() and pages.suffix.lower() in ARCHIVES:
                raise ValueError(f"{source.name} 里还有压缩包，请先解压。")
            entry = "/".join(sub)
            record = {"archive": archive, "entry": entry}
            if names[entry.casefold()] > 1:
                # A folder and a PDF inside the same archive can share their display name.
                record["member"] = pages.relative_to(content).as_posix()
            chapters.append(((*parts, *sub), [pages], record))
    name = item.name if item.is_dir() else item.stem
    return kind, name, chapters


def library_chapters(item: Path) -> list[Path]:
    """Chapters already in 工程 that a dropped folder there stands for, kept as they are.

    The whole 工程 folder gives every chapter in list order, a 同名章节 group
    its chapters, and a chapter folder itself.
    """
    if item == PROJECTS:
        return chapter_folders()
    if (item / MARKER).is_file() and item.resolve() == item:
        recover_page_move(item)
        return [item]
    if item.parent == PROJECTS and item.name.startswith("同名章节 ("):
        return natsorted((child for child in item.iterdir() if child.is_dir() and (child / MARKER).is_file()),
                         key=lambda child: child.name)
    raise ValueError("这里是「工程」里的中间文件。请拖入「工程」里的章节文件夹，或整个「工程」文件夹。")


def import_inputs(paths) -> tuple[list[Path], list[str]]:
    """Import every chapter in one drop and report failures without stopping the rest.

    Each dropped folder, archive and PDF is listed apart, and the drop's loose
    images together form one chapter of their own. A folder or archive adds the
    chapters inside it. Every chapter records its item, which names its list
    row and its folder under 翻译结果, sorted by the kind of item. Folders inside
    工程 are its chapters, returned in place with their progress.
    """
    imported_at = time.time()
    selected = list(dict.fromkeys(Path(path).resolve() for path in paths))
    images = [path for path in selected if path.is_file() and path.suffix.lower() in EXTENSIONS]
    items = natsorted((path for path in selected if path not in images), key=lambda path: path.name)
    if not items and not images:
        return [], []
    PROJECTS.mkdir(exist_ok=True)
    folders, errors = [], []
    for item in [item for item in items if item.is_dir() and item.is_relative_to(PROJECTS)]:
        items.remove(item)
        try:
            folders.extend(folder for folder in library_chapters(item) if folder not in folders)
        except (OSError, ValueError) as error:
            errors.append(f"{item.name}：{error}")
    if not items and not images:
        return folders, errors
    claims = OutputClaims()
    with tempfile.TemporaryDirectory(prefix=".import-", dir=PROJECTS) as temp:
        plans = [("图片", _time_name(imported_at), f"images:{imported_at}", [((), images, None)])] if images else []
        for item in items:
            try:
                kind, name, chapters = _item_chapters(item, Path(temp))
            except (OSError, ValueError, RuntimeError) as error:
                errors.append(f"{item.name}：{error}")
                continue
            plans.append((kind, name, os.path.normcase(str(item)), chapters))
        index = 0
        for kind, name, item, chapters in plans:
            base = claims.root(kind, name, item)
            for parts, pages, source in chapters:
                drop = {"group_name": name, "drop_index": index, "output_item": item}
                index += 1
                label = " · ".join(parts) or (name if kind != "图片" else None)
                try:
                    drop["output"] = claims.free_leaf(_directory_spelling("/".join((base, *parts))))
                    folder = project_for_inputs(pages, imported_at, drop, label, source)
                    # Reopening reuses its saved path; reserve only the actual assignment.
                    saved = read(folder / MARKER)
                    if assigned := _recorded_output(saved):
                        claims.register(assigned, saved.get("output_item", ""), folder)
                except (OSError, ValueError, RuntimeError) as error:
                    errors.append(f"{' / '.join((name, *parts)) if kind != '图片' else '所选图片'}：{error}")
                    continue
                if folder not in folders:
                    folders.append(folder)
    return folders, errors


def chapter_groups() -> list[tuple[str, list[Path]]]:
    """Imported chapters as list rows: one per dropped folder, archive, PDF or set of images.

    Rows follow the drops, oldest first, and the order of items within a drop.
    Chapters imported before items were recorded keep one row per drop.
    """
    records = []
    for folder in _library():
        try:
            state = read(folder / MARKER)
        except ValueError:
            state = {}
        state = state if isinstance(state, dict) else {}
        when = state.get("imported_at")
        when = when if isinstance(when, (int, float)) else folder.stat().st_ctime
        index = state.get("drop_index")
        index = index if isinstance(index, int) else 0
        # Older chapters gain an output item later, which must not split their drop.
        item = state.get("output_item") if isinstance(state.get("drop_index"), int) else None
        records.append((when, index, _natural(folder.name), folder, item, state.get("group_name")))
    records.sort(key=lambda record: record[:3])
    groups = []
    for when, _, _, folder, item, name in records:
        if groups and groups[-1][0] == (when, item):
            groups[-1][2].append(folder)
        else:
            groups.append(((when, item), name, [folder]))
    return [(name if isinstance(name, str) and name and len(folders) > 1
             else folders[0].name if len(folders) == 1 else f"{folders[0].name} 等 {len(folders)} 章", folders)
            for _, name, folders in groups]


def chapter_folders() -> list[Path]:
    """Every imported chapter in list order: oldest drop first."""
    return [folder for _, folders in chapter_groups() for folder in folders]


def layout_review(folder: Path, names, pages: Optional[dict] = None) -> tuple[dict[str, list[tuple[int, str]]], dict[str, dict]]:
    """Layout notes and manual marks of the listed pages, from the chapter's layout report.

    Notes are box number and reasons, pages without notes left out; entries the
    editor cannot place (not a box number with reasons) are skipped. A mark is
    ``{'done': False}`` for a page marked 待完成, or ``{'done': True, 'seen': places}``
    for a page marked 已完成 with the (box, reason) places it showed then. A mark
    that cannot be read is skipped, and so is such a place of a mark.
    """
    report = folder / LAYOUT_REPORT
    data = read(report) if report.is_file() else {}
    if not isinstance(data, dict):
        logging.getLogger(__name__).warning('%s 的格式无法识别，原文件会保留', report)
        data = {}
    notes = {}
    for name, entries in data.items():
        if name not in names or not isinstance(entries, list):
            continue
        for entry in entries:
            box = entry.get("文字框") if isinstance(entry, dict) else None
            reasons = entry.get("请检查") if isinstance(entry, dict) else None
            if isinstance(box, int) and box > 0 and isinstance(reasons, list) and reasons:
                notes.setdefault(name, []).append((box, "；".join(map(str, reasons))))
    marks = {}
    stored = data.get(PAGE_MARKS)
    if PAGE_MARKS in data and not isinstance(stored, dict):
        logging.getLogger(__name__).warning('%s 的人工标记格式无法识别，原记录会保留', report)
    for name, entry in stored.items() if isinstance(stored, dict) else ():
        state = entry.get("状态") if isinstance(entry, dict) else None
        if name not in names:
            continue
        if state not in ("已完成", "待完成"):
            logging.getLogger(__name__).warning('%s 中 %s 的标记无法识别，保留原记录', report, name)
            continue
        marks[name] = {"done": state == "已完成"}
        if state == "已完成":
            seen = entry.get("当时的提示")
            marks[name]["seen"] = set()
            if not isinstance(seen, list):
                logging.getLogger(__name__).warning('%s 中 %s 的已读提示无法识别，保留原记录', report, name)
                continue
            for place in seen:
                if not isinstance(place, dict) or type(place.get("文字框")) is not int or not isinstance(place.get("请检查"), str):
                    logging.getLogger(__name__).warning('%s 中 %s 有一条无法识别的已读提示', report, name)
                    continue
                box = place["文字框"]
                if '内容校验' in place and not isinstance(place['内容校验'], str):
                    logging.getLogger(__name__).warning('%s 中 %s 有一条无法识别的逐框内容校验', report, name)
                    continue
                if pages is not None and '内容校验' in place and box > 0:
                    blocks = pages.get(name, [])
                    if box > len(blocks) or not still_acknowledged(place, _saved_stamp(blocks[box - 1])):
                        continue
                marks[name]["seen"].add((box, place["请检查"]))
    return notes, marks


def _saved_stamp(block: dict) -> str:
    return dialogue_stamp(block.get('text', []), block.get('translation', ''))


def mark_page(folder: Path, name: str, mark: Optional[dict]) -> None:
    """Store a page's manual mark in the chapter's layout report; ``None`` takes the mark off.

    The rest of the report stays as it is. A report that cannot be read is left
    alone and the error raised, so a passing fault never empties it.
    """
    report = folder / LAYOUT_REPORT
    data = read(report) if report.is_file() else {}
    if not isinstance(data, dict):
        raise ValueError(f"{LAYOUT_REPORT} 不是预期的格式。")
    stored = data.get(PAGE_MARKS, {})
    if not isinstance(stored, dict):
        raise ValueError(f"{LAYOUT_REPORT} 中的人工标记格式无法识别，已保留全部原记录。")
    if mark is None:
        stored.pop(name, None)
    elif mark["done"]:
        blocks = checked_project(folder)[0].get(name, []) if any(box > 0 for box, _ in mark["seen"]) else []
        stored[name] = {"状态": "已完成", "当时的提示": [
            {"文字框": box, "请检查": reason, **({"内容校验": _saved_stamp(blocks[box - 1])} if 0 < box <= len(blocks) else {})}
            for box, reason in sorted(mark["seen"])]}
    else:
        stored[name] = {"状态": "待完成"}
    data[PAGE_MARKS] = stored
    if not stored:
        del data[PAGE_MARKS]
    if data or report.is_file():
        write(report, data)


def toggled_mark(mark: Optional[dict], done: bool, places) -> Optional[dict]:
    """A page's mark after 已完成 (``done``) or 待完成 is chosen for it.

    ``places`` are the (box, reason) places the checks find on the page now; a
    page marked 已完成 remembers them. Choosing the mark the page already shows
    takes it off.

    >>> toggled_mark(None, True, [(2, '字号过小')])
    {'done': True, 'seen': {(2, '字号过小')}}
    >>> toggled_mark({'done': True, 'seen': {(2, '字号过小')}}, True, [(2, '字号过小')]) is None
    True
    """
    places = set(places)
    if mark is not None and mark["done"] == done and (not done or places <= mark["seen"]):
        return None
    return {"done": True, "seen": places} if done else {"done": False}


def open_places(found, marks: dict[str, dict]) -> list[tuple[str, int, str]]:
    """The places a person still has to look at: what the checks found, with the pages' marks applied.

    ``found`` lists (page, box, reason). A page marked 已完成 lists nothing while
    every place found on it was already there when it was marked; a page marked
    待完成 is listed even when nothing is found on it. Pages come in natural order.

    >>> marks = {'1.png': {'done': True, 'seen': {(2, '字号过小')}}, '3.png': {'done': False}}
    >>> open_places([('1.png', 2, '字号过小'), ('2.png', 1, '缺原文或译文')], marks)
    [('2.png', 1, '缺原文或译文'), ('3.png', 0, '手动标为待完成')]
    """
    pages: dict[str, list] = {name: [] for name, mark in marks.items() if not mark["done"]}
    for name, box, reason in found:
        pages.setdefault(name, []).append((name, box, reason))
    places = []
    for name in natsorted(pages):
        here, mark = pages[name], marks.get(name)
        if mark is None or not mark["done"]:
            places += here or [(name, 0, MARKED_TODO)]
        elif not {place[1:] for place in here} <= mark["seen"]:
            places += here
    return places


_MISSING = {1: "缺检测", 2: "缺识别", 8: "缺翻译", 4: "缺嵌字"}


def _whole_page_reason(step: str) -> str:
    return f"{step} · 本页有手动改过的内容，队列不会覆盖"


def retire_stage_acknowledgements(folder: Path, names: set[str], bit: int, *,
                                  verify_saved: Optional[dict] = None) -> None:
    """Retire only a resolved stage reminder. For a pause, verify the named pages on disk."""
    report = folder / LAYOUT_REPORT
    if not names or not report.is_file():
        return
    reason = _whole_page_reason(_MISSING[bit])
    try:
        data = read(report)
        marks = data.get(PAGE_MARKS) if isinstance(data, dict) else None
        if not isinstance(marks, dict):
            return
        resolved = {}
        for name in names.intersection(marks):
            entry = marks[name]
            if not isinstance(entry, dict) or entry.get('状态') != '已完成':
                continue
            seen = entry.get('当时的提示')
            if not isinstance(seen, list):
                continue
            kept = [p for p in seen if not (isinstance(p, dict) and type(p.get('文字框')) is int
                                            and p['文字框'] == 0 and p.get('请检查') == reason)]
            if len(kept) != len(seen):
                resolved[name] = kept
        if resolved and verify_saved is not None:
            # Most pauses have no acknowledged stage reminder. Only a matching
            # entry warrants reading progress and checking that page's outputs.
            pages, info = checked_project(folder)
            targets = {name: pages[name] for name in resolved if name in pages}
            if not targets:
                return
            complete = targets.keys() - set(pending(folder, bit, verify_saved, (targets, info)))
            resolved = {name: resolved[name] for name in complete}
        if resolved:
            for name, kept in resolved.items():
                marks[name]['当时的提示'] = kept
            write(report, data)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RuntimeError) as error:
        # The stage already succeeded. An unreadable report must survive intact.
        logging.getLogger(__name__).warning('未能更新 %s 的整页复核标记（%s）', report, error)


def translation_problem(blocks: list[dict], info: dict) -> Optional[tuple[int, str]]:
    """A saved queue failure applies only to an unfinished, unchanged dialogue.

    >>> translation_problem([], {'finish_code': 3, 'translation_failure': {'box': 0, 'reason': '格式异常'}})
    (0, '翻译失败 · 格式异常')
    """
    note = info.get('translation_failure')
    if not isinstance(note, dict) or info.get('finish_code', 0) & 8:
        return None
    box, reason = note.get('box'), note.get('reason')
    if (type(box) is not int or box < 0
            or not isinstance(reason, str) or not reason.strip()):
        return None
    if box:
        stamp = note.get('stamp')
        if not isinstance(stamp, str) or not stamp:
            return None
        if box > len(blocks) or _saved_stamp(blocks[box - 1]) != stamp:
            # Removing or reordering earlier boxes can move the same dialogue.
            matches = [i for i, block in enumerate(blocks, 1) if _saved_stamp(block) == stamp]
            if len(matches) != 1:
                return None
            box = matches[0]
    return box, '翻译失败 · ' + reason.strip()[:120]


def pending_text_checks(blocks: list[dict], flags: int, empty: list[int]) -> list[int]:
    """Before translation, report actual OCR gaps, not every unprocessed box.

    >>> pending_text_checks([{'text': ['あ']}, {'text': []}], 3, [1, 2])
    [2]
    """
    if flags & 8:
        return empty
    if not flags & 2:
        return []
    return [box for box in empty if not _block_text(blocks[box - 1]).strip()]


def chapter_status(folder: Path, config: dict, *, scan: Optional[ChapterScan] = None) -> dict:
    """Derive a chapter's list state from its files.

    A finished chapter can lose a stage again: a page step rerun in the editor
    clears the later stages, and an export can go missing. ``resume`` lists the
    pages a queued run would finish; ``review`` lists pages a person must look
    at: layout notes, empty boxes, and text the queue must not overwrite, such
    as a translation kept after the page's OCR was redone. ``checks`` lists
    each place to look at in page order as (page, box number or 0 for the
    whole page, reason). Both follow the pages' manual ``marks``: a page marked
    已完成 drops out and one marked 待完成 is listed (see ``open_places``);
    ``found`` lists the places before the marks. ``name_pages`` are the pages
    of ``review`` listed only because of a names change. ``missing`` names the
    first missing step of each unfinished page.

    >>> chapter_status(Path('工程/第1话'), config)['resume']  # doctest: +SKIP
    ['03.png']
    """
    state = read(folder / MARKER)
    project, recovery = scan.records() if scan is not None else (checked_project(folder), read_name_work(folder))
    pages, info = project
    names = list(pages) or [page.name for page in image_files(folder)]
    waiting = [pending(folder, bit, config, project) for bit, _ in STAGES]
    stage = next((index for index, pages_left in enumerate(waiting) if pages_left), None)
    # Unlike the queue, a retranslation copy can use the other mask format.
    other_ext = ".jxl" if config.get("intermediate_imgsave_ext", ".png") == ".png" else ".png"
    can_retranslate = bool(pages) and not waiting[1] and all(
        info.get(name, {}).get("finish_code", 0) & 1
        and result_available(folder / "mask" / (Path(name).stem + other_ext))
        for name in waiting[0]
    )
    complete = bool(names) and (state.get("complete") is True or stage is None)
    review, resume, missing, empty = set(), set(), {}, {}
    notes, marks = layout_review(folder, set(names), pages)
    waiting_names, name_notes = name_review(folder, pages, state=recovery)
    for name, extra in name_notes.items():
        notes.setdefault(name, []).extend(extra)
    review.update(name_notes)
    # Local failures are actionable even after pausing the first run of a chapter.
    for name in names:
        failure = translation_problem(pages.get(name, []), info.get(name, {}))
        if failure:
            notes.setdefault(name, []).append(failure)
            review.add(name)
    if complete:
        for (bit, _), pages_left in reversed(list(zip(STAGES, waiting))):
            missing.update(dict.fromkeys(pages_left, _MISSING[bit]))
        # Empty boxes on any page, finished ones too: fill them in or delete the box.
        empty = pages_missing_text(folder, None, project)
        if missing:
            # The same pages the queue would skip or hold back (plan_next_stage).
            manual = protected_pages(folder, config, project) & set(missing)
            gaps = [name for name, step in missing.items() if step == _MISSING[4] and name in empty]
            for name in gaps:
                missing[name] = "有空框"
                manual.add(name)
            resume = set(missing) - manual
            for name in resume.intersection(empty):
                gaps = pending_text_checks(pages[name], info.get(name, {}).get('finish_code', 0), empty[name])
                if gaps:
                    empty[name] = gaps
                else:
                    del empty[name]
            review = manual
        review |= set(notes) | set(empty)
    found = []
    for name in natsorted(review):
        places = [(box, "缺原文或译文") for box in empty.get(name, [])] + notes.get(name, [])
        # Text the queue must not overwrite: the whole page needs its missing step by hand.
        places = places or [(0, _whole_page_reason(missing.get(name, '需检查')))]
        found.extend((name, box, reason) for box, reason in sorted(places))
    checks = open_places(found, marks)
    # A mark can acknowledge dialogue, but cannot turn an old image into a new export.
    checks.extend((page, 0, WAITING) for page in natsorted(waiting_names))
    # Pages listed for nothing but a names change: their thumbnails say so rather than 查排版.
    from_names = {(name, box, reason) for name, extra in name_notes.items() for box, reason in extra}
    other_pages = {name for name, box, reason in checks if reason != WAITING and (name, box, reason) not in from_names}
    return {
        "pages": len(names),
        # Pages deleted from the chapter and kept in 已移出页面.
        "removed": len(archived_images(folder)),
        "started": any(info.get(name, {}).get("finish_code", 0) for name in names),
        "can_retranslate": can_retranslate,
        "complete": complete,
        "stage": stage,
        "review": natsorted({name for name, _, _ in checks}),
        "name_pages": natsorted({name for name, _, _ in checks} - other_pages),
        "checks": checks,
        "found": found,
        **({"name_renders": natsorted(waiting_names)} if waiting_names else {}),
        # A chapter-wide repair has no page or box. Page acknowledgements and F8 only address page checks.
        **({"name_warning": recovery.problem,
            "name_check": "已暂停导出译图" if recovery.unknown_pages else "部分人名提示丢失"} if recovery.problem else {}),
        "marks": marks,
        "resume": natsorted(resume),
        "missing": missing,
    }


def protected_pages(folder: Path, config: dict, project=None) -> set[str]:
    """Pages holding text that their stage flags do not account for.

    Older native projects can contain hand-made boxes, OCR or translations
    without the matching flags; a queued run must leave those pages alone.
    """
    project = project if project is not None else checked_project(folder)
    pages, info = project
    redetect = set(pending(folder, 1, config, project))
    protected = set()
    for name, blocks in pages.items():
        flags = info.get(name, {}).get("finish_code", 0)
        if blocks and (
            name in redetect
            or (not flags & 2 and any(_block_text(block).strip() for block in blocks))
            or (not flags & 8 and any(str(block.get("translation") or "").strip() for block in blocks))
        ):
            protected.add(name)
    return protected


def stage_targets(folder: Path, bit: int, config: dict, skip) -> tuple[list[str], set[str]]:
    """Pages one stage should process, and pages it must hand back for review."""
    project = checked_project(folder)
    names = [name for name in pending(folder, bit, config, project) if name not in skip]
    if bit != 4:
        return names, set()
    gaps = set(pages_missing_text(folder, names, project))
    return [name for name in names if name not in gaps], gaps


def prepare_stage(folder: Path, bit: int, names: list[str], config: dict) -> tuple[list[str], dict[str, str]]:
    """Write one headless stage's inputs; return its arguments and extra environment."""
    module = config["module"]
    for code, flag in ((1, "detect"), (2, "ocr"), (8, "translate"), (4, "inpaint")):
        module["enable_" + flag] = bit == code
    module["finish_code"] = bit
    stage_config = ROOT / "cache/stage.json"
    write(stage_config, config)
    page_list = ROOT / "cache/stage-pages.json"
    write(page_list, names)
    if bit == 8:
        # The translator reads the chapter's glossary: add the names the user confirmed in earlier chapters.
        try:
            from name_table import add_remembered_names
            add_remembered_names(folder)
        except Exception as error:
            logging.getLogger(__name__).warning('记住的人名没能写进「%s」的术语表（%s），这一章照常翻译', folder.name, error)
    # A pause request left by an earlier stage must not stop this one.
    STAGE_STOP.unlink(missing_ok=True)
    env = {"BT_STAGE_PAGES": str(page_list), "BT_STAGE_STOP": str(STAGE_STOP), "QT_QPA_PLATFORM": "offscreen"}
    if bit == 4:
        env["BT_CHECK_LAYOUT"] = "1"
        # The child records completion only after publishing the final image.
        # Keep any previous image intact while the new one is being encoded.
    args = ["-m", "ballontranslator", "--headless", "--config", str(stage_config), "--exec_dirs", str(folder)]
    return args, env


def discard_partial_outputs(folder: Path) -> None:
    """Remove abandoned image writes after the chapter's worker has stopped."""
    for output in ("mask", "inpainted", "result"):
        directory = folder / output
        try:
            if directory.is_symlink() or directory.is_junction():
                continue
            for part in directory.iterdir():
                if part.suffix.lower() != ".part" or not (
                    part.name.startswith(".bt-img-") or Path(part.stem).suffix.lower() in EXTENSIONS
                ):
                    continue
                try:
                    part.unlink(missing_ok=True)
                except OSError as error:
                    logging.getLogger(__name__).warning("未能清理临时图 %s（%s），留待下次清理。", part, error)
        except FileNotFoundError:
            continue
        except OSError as error:
            logging.getLogger(__name__).warning("未能检查临时图目录 %s（%s）。", directory, error)
