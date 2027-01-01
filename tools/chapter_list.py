"""The chapter list beside the workbench, kept apart from the 工程 library.

工程 holds each chapter's files. This list holds which chapters are shown,
their rows and order, which stacks are open and the names the user gave.
A chapter removed from the list stays in 工程 until it is deleted, and its
folder dropped into the window brings it back as it was.

>>> chapters = ChapterList([Row('第1卷', [Path('a'), Path('b')]), Row('c', [Path('c')])])
>>> chapters.move_row(1, 0); [row.name for row in chapters.rows]
['c', '第1卷']
"""
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import time
from typing import Callable, Optional

import launch
from launch import MARKER, read, write
from portable import APP

LIST_FILE = APP / "config" / "章节列表.json"
VERSION = 1

# The dropped item a chapter came from, its place within that drop, and the item's name.
DropKey = Optional[tuple[float, Optional[str]]]
DropInfo = tuple[DropKey, int, Optional[str]]


@dataclass
class Row:
    """One line of the list: a chapter, or a stack of chapters from one dropped item."""
    name: str
    chapters: list[Path]
    expanded: bool = False


@dataclass
class ChapterList:
    rows: list[Row] = field(default_factory=list)
    titles: dict[Path, str] = field(default_factory=dict)

    def folders(self) -> list[Path]:
        return [folder for row in self.rows for folder in row.chapters]

    def title(self, folder: Path) -> str:
        return self.titles.get(folder, folder.name)

    def remove(self, folders) -> None:
        gone = set(folders)
        for row in self.rows:
            row.chapters = [folder for folder in row.chapters if folder not in gone]
        self.rows = [row for row in self.rows if row.chapters]
        for folder in gone:
            self.titles.pop(folder, None)

    def take(self, folders) -> list[tuple[Row, int, int, Path, Optional[str]]]:
        """Remove chapters, returning where each was for ``put_back``."""
        gone = set(folders)
        records = [(row, number, place, folder, self.titles.get(folder))
                   for number, row in enumerate(self.rows)
                   for place, folder in enumerate(row.chapters) if folder in gone]
        self.remove(gone)
        return records

    def put_back(self, records: list[tuple[Row, int, int, Path, Optional[str]]]) -> list[Path]:
        """Return chapters to the rows and places ``take`` found them in; return those put back."""
        listed, back = set(self.folders()), []
        for row, number, place, folder, title in records:
            if folder in listed:
                continue
            if not any(row is kept for kept in self.rows):
                self.rows.insert(min(number, len(self.rows)), row)
            row.chapters.insert(min(place, len(row.chapters)), folder)
            if title:
                self.titles[folder] = title
            listed.add(folder)
            back.append(folder)
        return back

    def move_row(self, source: int, target: int) -> None:
        """Move a row before the row at ``target`` (``len(rows)`` moves it to the end)."""
        row = self.rows.pop(source)
        self.rows.insert(target - 1 if target > source else target, row)

    def move_chapter(self, row: int, source: int, target: int) -> None:
        """Move a chapter within its stack; chapters never change rows."""
        chapters = self.rows[row].chapters
        folder = chapters.pop(source)
        chapters.insert(target - 1 if target > source else target, folder)

    def rename(self, folder: Optional[Path], row: Optional[Row], name: str) -> None:
        """Name a chapter or a stack; an empty name gives a chapter back its folder name."""
        name = name.strip()
        if folder is None:
            if name and row is not None:
                row.name = name
        elif name and name != folder.name:
            self.titles[folder] = name
        else:
            self.titles.pop(folder, None)

    def place(self, folders: list[Path], info: Callable[[Path], DropInfo]) -> list[Path]:
        """List chapters that are not listed yet; return them.

        A chapter joins the row holding chapters of the same dropped item, in
        its place within that drop, so a chapter removed from a stack goes back
        into it. Others form new rows at the end, one per dropped item.
        """
        listed = set(self.folders())
        added, fresh = [], {}
        for folder in dict.fromkeys(folders):
            if folder in listed:
                continue
            listed.add(folder)
            added.append(folder)
            key, index, group = info(folder)
            row = fresh.get(key) if key is not None else None
            if row is None and key is not None:
                row = next((row for row in self.rows if any(info(chapter)[0] == key for chapter in row.chapters)),
                           None)
            if row is None:
                row = Row(group or folder.name, [folder])
                self.rows.append(row)
                if key is not None:
                    fresh[key] = row
                continue
            if len(row.chapters) == 1 and group and row.name == row.chapters[0].name:
                # A single chapter's row showed its own name; as a stack it takes the item's.
                row.name = group
            position = 0
            for number, chapter in enumerate(row.chapters):
                if info(chapter)[1] < index:
                    position = number + 1
            row.chapters.insert(position, folder)
            fresh[key] = row
        return added

    def to_json(self) -> dict:
        def relative(folder: Path) -> str:
            return folder.relative_to(launch.PROJECTS).as_posix()

        return {
            "version": VERSION,
            "rows": [{"name": row.name, "chapters": [relative(folder) for folder in row.chapters],
                      "expanded": row.expanded} for row in self.rows],
            "titles": {relative(folder): name for folder, name in self.titles.items()},
        }


def drop_info(folder: Path) -> DropInfo:
    """Where a chapter came from, read from its marker; older chapters group by import time."""
    try:
        state = read(folder / MARKER)
    except (OSError, ValueError):
        state = {}
    state = state if isinstance(state, dict) else {}
    when, index, name = state.get("imported_at"), state.get("drop_index"), state.get("group_name")
    if not isinstance(when, (int, float)):
        return None, 0, None
    # The same grouping as chapter_groups: older chapters gain an item later, which must not split them.
    item = state.get("output_item") if isinstance(index, int) else None
    return (when, item), index if isinstance(index, int) else 0, name if isinstance(name, str) and name else None


def _folder(text) -> Optional[Path]:
    """A listed chapter path inside 工程, or None when it could point elsewhere."""
    if not isinstance(text, str):
        return None
    parts = text.split("/")
    if any(part in ("", ".", "..") or ":" in part or "\\" in part for part in parts):
        return None
    return launch.PROJECTS.joinpath(*parts)


def _is_chapter(folder: Path) -> bool:
    return folder.resolve() == folder and (folder / MARKER).is_file()


def _decode(data: dict) -> tuple[ChapterList, int, list[str]]:
    """Rows of a list file; returns the list, entries it could not read, and chapters gone from 工程."""
    chapters, skipped, gone, seen = ChapterList(), 0, [], set()
    for entry in data["rows"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) \
                or not isinstance(entry.get("chapters"), list):
            skipped += 1
            continue
        row = Row(entry["name"], [], entry.get("expanded") is True)
        for text in entry["chapters"]:
            folder = _folder(text)
            if folder is None or folder in seen:
                skipped += 1
            elif not _is_chapter(folder):
                gone.append(text)
            else:
                seen.add(folder)
                row.chapters.append(folder)
        if row.chapters:
            chapters.rows.append(row)
    titles = data.get("titles", {})
    if not isinstance(titles, dict):
        skipped += 1
        titles = {}
    for text, name in titles.items():
        folder = _folder(text)
        if folder in seen and isinstance(name, str) and name.strip():
            chapters.titles[folder] = name.strip()
        elif folder is None or not isinstance(name, str):
            skipped += 1
    return chapters, skipped, gone


def migrate() -> ChapterList:
    """The list of a library from before the list file: every chapter, one row per dropped item."""
    return ChapterList([Row(name, list(folders)) for name, folders in launch.chapter_groups()])


def load() -> tuple[ChapterList, list[str]]:
    """Read the list, or build it from 工程 the first time; return it and notes for the user.

    Unreadable entries and chapters whose folder is gone are left out and the
    file is rewritten. A file that cannot be read at all is kept beside a new one.
    """
    notes = []
    if not LIST_FILE.is_file():
        chapters = migrate()
        save(chapters)
        return chapters, notes
    try:
        data = read(LIST_FILE)
        if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
            raise ValueError("没有章节行")
    except (OSError, ValueError) as error:
        kept = LIST_FILE.with_name(f"章节列表.损坏-{datetime.now():%Y%m%d-%H%M%S}.json")
        os.replace(LIST_FILE, kept)
        chapters = migrate()
        save(chapters)
        notes.append(f"章节列表文件读不出来（{error}），已另存为「{kept.name}」，并按「工程」里的章节重新生成。")
        return chapters, notes
    if not isinstance(data.get("version"), int) or data["version"] > VERSION:
        notes.append("章节列表文件来自更新的版本，已尽量读取，看不懂的内容会被略过。")
    chapters, skipped, gone = _decode(data)
    if skipped:
        notes.append(f"章节列表文件里有 {skipped} 处内容无法识别，已略过。")
    if gone:
        names = "、".join(text.split("/")[-1] for text in gone[:5]) + (" 等" if len(gone) > 5 else "")
        notes.append(f"有 {len(gone)} 章的文件夹已不在「工程」里，已从列表移除：{names}。")
    if skipped or gone:
        save(chapters)
    return chapters, notes


def save(chapters: ChapterList) -> None:
    write_data(chapters.to_json())


def write_data(data: dict) -> None:
    """Write list data taken on the Qt thread; the file is replaced in one step.

    Windows refuses the replace while another program, such as a virus scanner,
    holds the file open for a moment, so a refused write is tried again.
    """
    LIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            write(LIST_FILE, data)
            return
        except PermissionError:
            if attempt == 4:
                LIST_FILE.with_suffix(".tmp").unlink(missing_ok=True)
                raise
            time.sleep(0.2)
