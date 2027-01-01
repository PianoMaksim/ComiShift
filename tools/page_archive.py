"""Move project-owned page images out of the native editor's scan path."""
from datetime import datetime
from pathlib import Path
from typing import Iterable


ARCHIVE_DIR = "已移出页面"
_STAGING = ".移出中"
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".jxl", ".webp", ".bmp"}
_OUTPUT_DIRS = ("mask", "inpainted", "result")


def _plain_path(path: Path) -> Path:
    if path.resolve() != path:
        raise ValueError(f"路径指向工程外或其他位置，无法移动：{path}")
    return path


def archived_images(folder: Path) -> list[Path]:
    """Recoverable project copies, inspected only when matching an older import."""
    archive = _plain_path(folder / ARCHIVE_DIR)
    if not archive.is_dir():
        return []
    return [
        image
        for batch in archive.glob("移出-*")
        if batch.resolve() == batch and batch.is_dir()
        for image in batch.iterdir()
        if image.suffix.lower() in _IMAGE_EXTENSIONS and image.is_file()
    ]


def recover_page_move(folder: Path) -> None:
    """Roll back a move interrupted before the batch directory was published."""
    stage = _plain_path(folder / ARCHIVE_DIR / _STAGING)
    if not stage.is_dir():
        return
    moved = []
    for path in stage.iterdir():
        _plain_path(path)
        if path.is_dir() and path.name in _OUTPUT_DIRS:
            moved.extend(path.iterdir())
        elif path.is_file():
            moved.append(path)
        else:
            raise OSError(f"请检查未完成的页面移出目录：{stage}")
    pairs = []
    for path in moved:
        target = _plain_path(folder / path.relative_to(stage))
        if (not _plain_path(path).is_file() or path.suffix.lower() not in _IMAGE_EXTENSIONS | {".tif", ".tiff"}
                or target.exists()):
            raise OSError(f"请检查未完成的页面移出记录：{path}。文件均已保留。")
        pairs.append((path, target))
    for path, target in pairs:
        path.rename(target)
    for path in stage.iterdir():
        path.rmdir()
    stage.rmdir()


def archive_pages(folder: Path, names: Iterable[str], projects: Path) -> Path:
    """Archive the selected source copies and their renders; preserve the project JSON.

    The native project keeps records for absent images. Copying a batch back
    into the chapter and reopening reattaches its translations and layout.
    """
    folder = _plain_path(folder)
    if not folder.is_relative_to(projects.resolve()) or folder == projects.resolve():
        raise ValueError("只能从「工程」中的章节副本移出页面。")
    names = list(dict.fromkeys(names))
    if not names or any(Path(name).name != name or Path(name).suffix.lower() not in _IMAGE_EXTENSIONS
                        for name in names):
        raise ValueError("请选择工程内的漫画页面。")
    recover_page_move(folder)
    files = [_plain_path(folder / name) for name in names]
    if not all(page.is_file() for page in files):
        raise FileNotFoundError("页面已经移动，请重新打开工程。")
    selected = set(files)
    stems = {page.stem.casefold() for page in files}
    # Older native projects can contain two extensions with a shared render.
    # A native TIFF preview is also regenerated on open while its source exists.
    for page in folder.iterdir():
        if page in selected or not page.is_file():
            continue
        if page.suffix.lower() in _IMAGE_EXTENSIONS:
            stems.discard(page.stem.casefold())
        elif page.suffix.lower() in {".tif", ".tiff"} and page.with_name(page.stem + "_thumb.jpg") in selected:
            files.append(_plain_path(page))
    for subdirectory in _OUTPUT_DIRS:
        output = _plain_path(folder / subdirectory)
        if output.is_dir():
            files.extend(_plain_path(path) for path in output.iterdir()
                         if path.is_file() and path.stem.casefold() in stems
                         and path.suffix.lower() in _IMAGE_EXTENSIONS)
    archive = _plain_path(folder / ARCHIVE_DIR)
    archive.mkdir(exist_ok=True)
    stage = archive / _STAGING
    batch = archive / datetime.now().strftime("移出-%Y%m%d-%H%M%S-%f")
    stage.mkdir()
    try:
        for path in files:
            target = stage / path.relative_to(folder)
            target.parent.mkdir(exist_ok=True)
            path.rename(target)
        stage.rename(batch)
    except BaseException:
        recover_page_move(folder)
        raise
    return batch


def restore_batch(folder: Path, batch: Path) -> None:
    """Move one archived batch back; the project JSON still holds its pages."""
    folder, batch = _plain_path(folder), _plain_path(batch)
    if batch.parent != folder / ARCHIVE_DIR or not batch.is_dir():
        raise FileNotFoundError("这批页面已不在「已移出页面」中。")
    pairs = []
    for path in batch.rglob("*"):
        if path.is_file():
            target = _plain_path(folder / path.relative_to(batch))
            if target.exists():
                raise FileExistsError(f"工程里已有同名文件，未恢复：{target.name}")
            pairs.append((path, target))
    for path, target in pairs:
        target.parent.mkdir(exist_ok=True)
        path.rename(target)
    for directory in sorted((path for path in batch.rglob("*") if path.is_dir()), reverse=True):
        directory.rmdir()
    batch.rmdir()
