"""Unfinished name renders and box review notes; the chapter owns all editable text."""
import json
import logging
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

from ballontranslator.utils.review_marks import dialogue_stamp


FILE = ".人名复核.json"
WAITING = "译图还没更新 · 点「更新译图」"


@dataclass
class NameWork:
    data: dict
    problem: str = ""
    unknown_pages: bool = False


def _decode(raw: bytes) -> NameWork:
    empty = {"pages": [], "notes": {}}
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        return NameWork(empty, f"{FILE} 内容不完整或无法识别，已暂停导出译图。", True)
    if not isinstance(data, dict):
        return NameWork(empty, f"{FILE} 格式无法识别，已暂停导出译图。", True)
    pages, notes = data.get("pages"), data.get("notes")
    good_pages = [p for p in pages if isinstance(p, str) and p and Path(p).name == p] if isinstance(pages, list) else []
    unknown = not isinstance(pages, list) or len(good_pages) != len(pages)
    damaged_notes = not isinstance(notes, dict)
    good_notes = {}
    for page, entries in notes.items() if isinstance(notes, dict) else ():
        if not isinstance(entries, list):
            damaged_notes = True
            continue
        valid = [e for e in entries if isinstance(e, dict) and type(e.get("box")) is int and e["box"] > 0
                 and all(isinstance(e.get(k), str) for k in ("ja", "zh", "stamp"))]
        damaged_notes |= len(valid) != len(entries)
        for entry in valid:
            if "accepted" in entry and type(entry["accepted"]) is not bool:
                # A damaged decision must not silence an otherwise usable reminder.
                damaged_notes = True
                del entry["accepted"]
        if valid:
            good_notes[page] = valid
    if "reviewed_names" in data:
        stamps = data["reviewed_names"]
        valid_stamps = {}
        if isinstance(stamps, dict):
            valid_stamps = {ja: stamp for ja, stamp in stamps.items()
                            if ja and isinstance(stamp, str) and re.fullmatch(r"[0-9a-f]{64}", stamp)}
        if stamps != valid_stamps:
            logging.getLogger(__name__).warning("%s 中部分人名确认记录无效，相关名字将重新提示。", FILE)
        data["reviewed_names"] = valid_stamps
    detail = "待更新译图的页面记录不完整，已暂停导出译图" if unknown else "部分逐句记录无法读取" if damaged_notes else ""
    return NameWork({**data, "pages": good_pages, "notes": good_notes},
                    f"{FILE} 中{detail}，可识别的记录已保留。" if detail else "", unknown)


def read_name_work(folder: Path) -> NameWork:
    """Read optional records for display. An unknown page list blocks ordinary exports."""
    try:
        state = _decode((folder / FILE).read_bytes())
    except FileNotFoundError:
        return NameWork({"pages": [], "notes": {}})
    except OSError:
        state = NameWork({"pages": [], "notes": {}}, f"{FILE} 无法读取，已暂停导出译图。请检查文件权限或关闭占用它的程序。", True)
    if state.problem:
        logging.getLogger(__name__).warning("%s: %s", folder, state.problem)
    return state


def _read(folder: Path) -> dict:
    state = read_name_work(folder)
    if state.problem:
        raise ValueError(f"{state.problem} 原文件已保留，请在章节详情点「更新译图」修复。")
    return state.data


def write_name_record(path: Path, content: Optional[bytes], *, before_replace: Optional[Callable[[], None]] = None) -> None:
    """Replace a name record atomically. User-facing errors name the actual record."""
    temp = None
    try:
        if content is None:
            if before_replace is not None:
                before_replace()
            path.unlink(missing_ok=True)
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as file:
            temp = Path(file.name)
            file.write(content)
        if before_replace is not None:
            before_replace()
        os.replace(temp, path)
    except PermissionError as error:
        try:
            readonly = getattr(path.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY
        except OSError:
            readonly = False
        advice = "文件为只读，请取消只读属性后重试" if readonly else "请关闭占用文件的程序，确认目录可写后重试"
        raise PermissionError(f"无法更新「{path.name}」。{advice}。位置：{path}") from error
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _write(folder: Path, data: dict) -> None:
    keep = data["pages"] or data["notes"] or data.get("reviewed_names")
    content = json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8') if keep else None
    write_name_record(folder / FILE, content)


def pending_name_pages(folder: Path) -> set[str]:
    return set(_read(folder)["pages"])


def repair_name_work(folder: Path, candidates: Iterable[str]) -> Optional[Path]:
    """On explicit recovery, back up the exact bytes before salvaging notes and rebuilding pending work."""
    path = folder / FILE
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise OSError(f"无法读取并备份 {FILE}。请检查文件权限或关闭占用它的程序，再点「更新译图」。") from error
    state = _decode(raw)
    if not state.problem:
        return None
    if state.unknown_pages:
        state.data["pages"] = sorted(set(state.data["pages"]).union(candidates))
    with tempfile.NamedTemporaryFile(dir=folder, prefix=FILE + ".备份-", suffix=".bak", delete=False) as file:
        backup = Path(file.name)
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    _write(folder, state.data)
    return backup


def _with_pending_pages(folder: Path, pages: Iterable[str]) -> dict:
    data = _read(folder)
    data["pages"] = sorted(set(data["pages"]).union(pages))
    return data


def pending_record_bytes(folder: Path, pages: Iterable[str]) -> bytes:
    """Prepare the same pending-image record for a transactional text import."""
    return json.dumps(_with_pending_pages(folder, pages), ensure_ascii=False, indent=2).encode("utf-8")


def record_name_work(folder: Path, pages: Iterable[str], notes: list[tuple[str, int, str, str]],
                     project_pages: dict, *, evidence: Optional[dict] = None,
                     resolved: Iterable[tuple[str, int, str]] = (),
                     accepted: Iterable[tuple[str, int, str, str]] = (),
                     reviewed_names: Optional[dict[str, str]] = None) -> None:
    """Register pending renders, sentence decisions and chapter-only name confirmations."""
    pages = list(pages)
    resolved = list(resolved)
    accepted = list(accepted)
    if not pages and not notes and not resolved and not accepted and not reviewed_names:
        return
    data = _with_pending_pages(folder, pages)
    if reviewed_names:
        data.setdefault("reviewed_names", {}).update(reviewed_names)
    for page, box, ja in resolved:
        entries = data["notes"].get(page, [])
        entries[:] = [n for n in entries if (n["box"], n["ja"]) != (box, ja)]
        if not entries:
            data["notes"].pop(page, None)
    for keep, choices in ((False, notes), (True, accepted)):
        for page, box, ja, zh in choices:
            blocks = project_pages.get(page, [])
            if type(box) is not int or not 0 < box <= len(blocks):
                continue
            block = blocks[box - 1]
            stamp = dialogue_stamp(block.get("text"), block.get("translation"))
            entries = data["notes"].setdefault(page, [])
            entry = {"box": box, "ja": ja, "zh": zh, "stamp": stamp}
            proof = (evidence or {}).get((page, box, ja, zh))
            if keep:
                entry["accepted"] = True
                if proof is None:
                    proof = next((n.get("proof") for n in entries
                                  if (n["box"], n["ja"], n["zh"], n["stamp"]) == (box, ja, zh, stamp)), None)
            if proof is not None:
                entry["proof"] = proof
            entries[:] = [n for n in entries if (n["box"], n["ja"]) != (box, ja)]
            entries.append(entry)
    _write(folder, data)


def deferred_name_records(folder: Path, project_pages: dict, *,
                          state: Optional[NameWork] = None) -> dict[tuple[str, int], dict[tuple[str, str], dict]]:
    """Unchanged boxes and the original per-name decision evidence, including legacy entries."""
    data = (state or read_name_work(folder)).data
    choices = {}
    for page in data["notes"].keys() & project_pages.keys():
        blocks = project_pages[page]
        for entry in data["notes"][page]:
            box = entry["box"]
            if not 0 < box <= len(blocks):
                continue
            block = blocks[box - 1]
            if dialogue_stamp(block.get("text"), block.get("translation")) == entry["stamp"]:
                choices.setdefault((page, box), {})[(entry["ja"], entry["zh"])] = entry
    return choices


def unchanged_name_choices(folder: Path, project_pages: dict, *,
                           state: Optional[NameWork] = None) -> dict[tuple[str, int], set[tuple[str, str]]]:
    """Only show deferred names still awaiting a decision on this exact dialogue."""
    pending = {}
    for key, records in deferred_name_records(folder, project_pages, state=state).items():
        names = {pair for pair, entry in records.items() if entry.get("accepted") is not True}
        if names:
            pending[key] = names
    return pending


def name_review(folder: Path, project_pages: dict, *,
                state: Optional[NameWork] = None) -> tuple[set[str], dict[str, list[tuple[int, str]]]]:
    """Only show a suggestion while the corresponding original and translation still match."""
    state = state or read_name_work(folder)
    data = state.data
    found = {}
    for (page, box), names in unchanged_name_choices(folder, project_pages, state=state).items():
        for ja, zh in sorted(names):
            found.setdefault(page, []).append((box, f'人名没改：{ja} → {zh}'))
    return set(data["pages"]) & project_pages.keys(), found


def finish_name_pages(folder: Path, pages: Iterable[str]) -> None:
    """Forget the pages only after the images finished writing and exporting."""
    data = _read(folder)
    data["pages"] = sorted(set(data["pages"]).difference(pages))
    _write(folder, data)
