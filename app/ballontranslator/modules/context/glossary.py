"""Qt-free glossary loading, selection, and deterministic rendering."""

from dataclasses import dataclass, field, replace
from collections import Counter
from base64 import urlsafe_b64encode
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Iterable, List, Optional, Sequence, Tuple, Union


GLOSSARY_MODE_MATCHING = "matching"
GLOSSARY_MODE_ALL = "all"
GLOSSARY_MODES = (GLOSSARY_MODE_MATCHING, GLOSSARY_MODE_ALL)

_COMMENT_PREFIXES = ("#", "//", "\\\\")
_TEXT_SUFFIXES = (".txt", ".tsv")
_AUTO_NAME_PREFIX = "# Crimson Comics 自动人名 "
_ORIGINALS = "# Crimson Comics 自动人名原稿（只需在上方编辑术语；这里供程序核对手写修改）"
_ORIGINAL = "# 原稿："
_END_ORIGINALS = "# 自动人名原稿结束；整段校验值："
_PER_ROW_HEADER = "# Crimson Comics 自动人名原稿（逐条校验；只需在上方编辑术语）"
_PER_ROW = "# 自动人名原稿："
_ROW_SUM = "\t校验值："
_PER_ROW_END = "# Crimson Comics 自动人名原稿结束"

PathValue = Union[str, os.PathLike]


class GlossaryError(ValueError):
    """A configured glossary cannot be read or parsed."""


@dataclass(frozen=True)
class GlossaryEntry:
    """One immutable source-to-translation glossary mapping.

    >>> entry = GlossaryEntry("勇者", "Hero")
    >>> (entry.source, entry.translation, entry.note)
    ('勇者', 'Hero', '')
    """

    source: str
    translation: str
    note: str = ""
    single_person: bool = field(default=False, repr=False)
    # A person's name: matched only where it stands as a name of its own, not あい in まあいいわ nor 美子 in 久美子.
    whole_word: bool = field(default=False, repr=False)


def auto_name_marker(line: str) -> str:
    """An ignored comment identifying one exact generated glossary line (including its note)."""
    return _AUTO_NAME_PREFIX + hashlib.sha256(line.encode("utf-8")).hexdigest()


def is_auto_name_marker(line: str) -> bool:
    digest = line[len(_AUTO_NAME_PREFIX):]
    return line.startswith(_AUTO_NAME_PREFIX) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)


def _originals_end(rows: list[str]) -> str:
    return _END_ORIGINALS + _name_digest("\n".join(rows))


def _name_digest(text: str) -> str:
    return urlsafe_b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii").rstrip("=")


def _is_name_mapping(row: str) -> bool:
    source, arrow, target = row.partition("->")
    return bool(arrow and source.strip() and not source.lstrip().startswith(_COMMENT_PREFIXES)
                and " #人名" in target)


def _recover_old_originals(records: list[str], end: str, body_names: list[str]) -> set[str]:
    """Trust an old block only if its original full SHA-256 can still be reproduced."""
    digest = end[len(_END_ORIGINALS):]
    if len(digest) != 43 or not all(c.isascii() and (c.isalnum() or c in "-_") for c in digest):
        return set()
    def verified(rows: list[str]) -> bool:
        return bool(rows and len(set(rows)) == len(rows) and all(_is_name_mapping(r) for r in rows)
                    and _originals_end(rows) == end)

    if verified(records):
        return set(records)
    # One erased/altered footer record is recoverable from the unchanged body. A
    # manually added mapping can also look like a name. Only the exact checksum
    # decides. Bound speculative work on badly damaged or very large files.
    if verified(body_names):
        return set(body_names)
    present = set(records).intersection(body_names)
    choices = set(body_names).difference(present)
    if len(choices) <= 64 and len(body_names) <= 1000:
        for extra in choices:
            candidate = [r for r in body_names if r in present or r == extra]
            if verified(candidate):
                return set(candidate)
    return set()


def inspect_name_records(text: str) -> tuple[str, set[str], set[str]]:
    """Return editor text, verified owned rows, and rows unsuitable for legacy deletion offers.

    Only reserved machine comments are hidden. Neither a checksum nor any footer
    boundary is allowed to consume an actual mapping or an ordinary user comment.
    """
    chunks = text.splitlines(keepends=True)
    lines = [chunk.rstrip("\r\n") for chunk in chunks]
    hidden, originals, uncertain = set(), set(), set()
    body_names = [r for r in lines if _is_name_mapping(r)]
    old_records = None
    in_per_row_section = False
    for i, line in enumerate(lines):
        tail = line[len(_AUTO_NAME_PREFIX):]
        looks_like_legacy_hash = (line.startswith(_AUTO_NAME_PREFIX) and len(tail) >= 32 and tail.isascii()
                                  and sum(c in "0123456789abcdefABCDEF" for c in tail) * 4 >= len(tail) * 3
                                  and not any(c.isspace() for c in tail))
        if is_auto_name_marker(line) or looks_like_legacy_hash:
            hidden.add(i)
            if i + 1 < len(lines) and _is_name_mapping(lines[i + 1]):
                following = lines[i + 1]
                (originals if line == auto_name_marker(following) else uncertain).add(following)
        elif line in (_PER_ROW_HEADER, _PER_ROW_END):
            hidden.add(i)
            in_per_row_section = line == _PER_ROW_HEADER
        elif line.startswith(_PER_ROW):
            row, sep, digest = line[len(_PER_ROW):].rpartition(_ROW_SUM)
            if not sep:
                row = line[len(_PER_ROW):]
            if sep or in_per_row_section:
                hidden.add(i)
                (originals if sep and _is_name_mapping(row) and digest == _name_digest(row)
                 else uncertain).add(row)
        elif line == _ORIGINALS:
            hidden.add(i)
            old_records = []
        elif line.startswith(_END_ORIGINALS.rstrip("：")):
            hidden.add(i)
            if old_records is None:
                # Old header missing. Recognise only immediately preceding record-shaped comments.
                j = i - 1
                old_records = []
                while j >= 0 and lines[j].startswith(_ORIGINAL) and _is_name_mapping(lines[j][len(_ORIGINAL):]):
                    hidden.add(j)
                    old_records.append(lines[j][len(_ORIGINAL):])
                    j -= 1
                old_records.reverse()
            recovered = _recover_old_originals(old_records, line, body_names)
            originals.update(recovered)
            if not recovered:
                uncertain.update(body_names)
            old_records = None
        elif old_records is not None and line.startswith(_ORIGINAL):
            old_records.append(line[len(_ORIGINAL):])
            hidden.add(i)
    if old_records is not None:
        uncertain.update(body_names)
    body = "".join(chunk for i, chunk in enumerate(chunks) if i not in hidden)
    counts = Counter(body.splitlines())
    managed = {row for row in originals if counts[row] == 1}
    suspect_sources = {row.partition("->")[0] for row in uncertain}
    protected = originals | {row for row in body_names if row.partition("->")[0] in suspect_sources}
    return body, managed, protected


def managed_glossary_view(text: str) -> tuple[str, set[str]]:
    body, owned, _ = inspect_name_records(text)
    return body, owned


def with_managed_glossary_records(body: str, originals: Iterable[str]) -> str:
    """Store the exact surviving originals once, after the human-editable mappings."""
    owned = set(originals)
    lines = body.splitlines()
    count = Counter(lines)
    rows = [line for line in lines if line in owned and count[line] == 1]
    if not rows:
        return body
    end = "" if body.endswith(("\n", "\r")) else "\n"
    records = [_PER_ROW + row + _ROW_SUM + _name_digest(row) for row in rows]
    return body + end + "\n".join([_PER_ROW_HEADER, *records, _PER_ROW_END]) + "\n"


def normalize_glossary_path(path: Optional[PathValue]) -> str:
    """Expand and normalize a configured glossary path.

    An empty setting stays empty so callers can treat it as disabled.

    >>> normalize_glossary_path("")
    ''
    """

    if path is None:
        return ""
    raw_path = os.fspath(path)
    if isinstance(raw_path, bytes):
        raw_path = os.fsdecode(raw_path)
    raw_path = raw_path.strip()
    if not raw_path:
        return ""
    expanded = os.path.expandvars(os.path.expanduser(raw_path))
    return os.path.realpath(os.path.abspath(os.path.normpath(expanded)))


def load_glossary(path: Optional[PathValue]) -> Tuple[GlossaryEntry, ...]:
    """Load and validate a glossary, returning entries in file order.

    Parsed data is cached by normalized path, nanosecond modification time,
    and file size. An empty path disables the glossary.

    >>> load_glossary("")
    ()
    """

    normalized_path = normalize_glossary_path(path)
    if not normalized_path:
        return ()

    try:
        file_stat = os.stat(normalized_path)
    except FileNotFoundError:
        raise GlossaryError(
            'Glossary file not found: "{}".'.format(normalized_path)
        ) from None
    except OSError as exc:
        raise GlossaryError(
            'Could not access glossary "{}": {}.'.format(
                normalized_path, _os_error_message(exc)
            )
        ) from None

    if not stat.S_ISREG(file_stat.st_mode):
        raise GlossaryError(
            'Glossary path is not a file: "{}".'.format(normalized_path)
        )

    return _load_glossary_cached(
        normalized_path,
        file_stat.st_mtime_ns,
        file_stat.st_size,
    )


def select_glossary(
    entries: Iterable[GlossaryEntry],
    sources: Iterable[str],
    mode: str,
    source_labels: Optional[Sequence[str]] = None,
) -> Tuple[GlossaryEntry, ...]:
    """Select entries using deterministic literal matching.

    Matching is case-insensitive, considers the joined page sources, and
    returns each loaded entry at most once in file order.

    >>> entries = (GlossaryEntry("Hero", "勇者"), GlossaryEntry("Mage", "魔法使"))
    >>> select_glossary(entries, ["A HERO appears."], "matching")
    (GlossaryEntry(source='Hero', translation='勇者', note=''),)
    """

    ordered_entries = tuple(entries)
    if mode == GLOSSARY_MODE_ALL and not any(entry.single_person for entry in ordered_entries):
        return ordered_entries
    if mode not in GLOSSARY_MODES:
        raise GlossaryError(
            'Invalid glossary mode "{}"; expected "matching" or "all".'.format(
                mode
            )
        )

    lines = [sources] if isinstance(sources, str) else [str(source) for source in sources if source is not None]
    folded_lines = [line.casefold() for line in lines]
    folded_sources = "\n".join(folded_lines)
    single = {entry.source.casefold() for entry in ordered_entries if entry.single_person}
    matched = set()
    applicable = {}
    if single or any(entry.whole_word for entry in ordered_entries):
        from ballontranslator.utils.japanese_names import name_spans
        candidates = {entry.source.casefold() for entry in ordered_entries}
        for index, line in enumerate(folded_lines, 1):
            hits = name_spans(line, candidates)
            matched.update(hits)
            for name in single.intersection(hits):
                label = source_labels[index - 1] if source_labels else f"第{index}项"
                applicable.setdefault(name, []).append(label)
    selected = []
    for entry in ordered_entries:
        key = entry.source.casefold()
        if entry.single_person:
            if key in applicable:
                selected.append(replace(entry, note=entry.note + "；本次仅适用于" +
                                        "、".join(applicable[key]) + "中指人的用法"))
        elif entry.whole_word and mode != GLOSSARY_MODE_ALL:
            if key in matched:
                selected.append(entry)
        elif mode == GLOSSARY_MODE_ALL or key in folded_sources:
            selected.append(entry)
    return tuple(selected)


def render_glossary(entries: Sequence[GlossaryEntry]) -> str:
    """Render selected entries as stable compact JSON.

    >>> render_glossary([GlossaryEntry("勇者", "Hero", "title")])
    '{"glossary":[{"source":"勇者","translation":"Hero","note":"title"}]}'
    """

    if not entries:
        return ""
    payload = {
        "glossary": [
            {
                "source": entry.source,
                "translation": entry.translation,
                "note": entry.note,
            }
            for entry in entries
        ]
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


@lru_cache(maxsize=16)
def _load_glossary_cached(
    normalized_path: str,
    _mtime_ns: int,
    _size: int,
) -> Tuple[GlossaryEntry, ...]:
    try:
        text = Path(normalized_path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        line_number = exc.object[:exc.start].count(b"\n") + 1
        raise _line_error(
            normalized_path,
            line_number,
            "file is not valid UTF-8",
        ) from None
    except OSError as exc:
        raise GlossaryError(
            'Could not read glossary "{}": {}.'.format(
                normalized_path, _os_error_message(exc)
            )
        ) from None

    suffix = Path(normalized_path).suffix.casefold()
    if suffix == ".json":
        rows = _parse_json_rows(text, normalized_path)
    elif suffix in _TEXT_SUFFIXES:
        return parse_text_glossary(text, normalized_path)
    else:
        raise GlossaryError(
            'Unsupported glossary format for "{}"; expected .json, .txt, or .tsv.'.format(
                normalized_path
            )
        )
    return _deduplicate_rows(rows, normalized_path)


def parse_text_glossary(text: str, path: str) -> Tuple[GlossaryEntry, ...]:
    """Validate plain-text mappings before saving or using them for translation."""
    return _deduplicate_rows(_parse_text_rows(text, path, Path(path).suffix.casefold()), path)


def _parse_json_rows(
    text: str,
    path: str,
) -> List[Tuple[GlossaryEntry, str]]:
    try:
        decoded_rows = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _line_error(
            path,
            exc.lineno,
            "invalid JSON: {}".format(exc.msg),
        ) from None
    if not isinstance(decoded_rows, list):
        raise _line_error(path, 1, "expected a JSON array")

    rows: List[Tuple[GlossaryEntry, str]] = []
    for item_number, item in enumerate(decoded_rows, start=1):
        location = "entry {}".format(item_number)
        if not isinstance(item, dict):
            raise _location_error(path, location, "expected an object")
        if "src" not in item:
            raise _location_error(path, location, 'missing "src"')
        if "dst" not in item:
            raise _location_error(path, location, 'missing "dst"')
        rows.append(
            (
                _make_entry(
                    item["src"],
                    item["dst"],
                    item.get("info", ""),
                    path,
                    location,
                ),
                location,
            )
        )
    return rows


def _parse_text_rows(
    text: str,
    path: str,
    suffix: str,
) -> List[Tuple[GlossaryEntry, str]]:
    rows: List[Tuple[GlossaryEntry, str]] = []
    raw_lines = text.splitlines()
    body, managed = managed_glossary_view(text)
    # This module is also loaded by file path as a standalone stdlib parser.
    # The portable chapter convention is opt-in for unrelated custom glossaries.
    chapter_terms = Path(path).name == "术语表.txt" or body != text
    for line_number, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith(_COMMENT_PREFIXES):
            continue

        if suffix == ".tsv" or "\t" in line:
            fields = line.split("\t")
            if len(fields) not in (2, 3):
                raise _line_error(
                    path,
                    line_number,
                    "expected two or three tab-separated fields",
                )
            source, translation = fields[:2]
            note = fields[2] if len(fields) == 3 else ""
        else:
            if "->" not in line:
                raise _line_error(
                    path,
                    line_number,
                    'expected "source->translation #optional note" or tab-separated fields',
                )
            source, translation_and_note = line.split("->", 1)
            if "#" in translation_and_note:
                translation, note = translation_and_note.split("#", 1)
            else:
                translation, note = translation_and_note, ""

        location = "line {}".format(line_number)
        entry = _make_entry(source, translation, note, path, location)
        # Ownership controls automatic editing. An explicit 人名 note also limits
        # translation use even when its provenance is missing or damaged.
        name_note = (entry.note == "人名" or (entry.note.startswith("人名") and
                     (entry.note[2:3].isspace() or entry.note[2:3] in ("，", "；", "（", "：", ",", ";", "(", ":", "。"))))
        if raw_line in managed or (chapter_terms and name_note):
            if len(entry.source) == 1:
                entry = replace(entry, single_person=True)
            else:
                entry = replace(entry, whole_word=True)
        rows.append((entry, location))
    return rows


def _make_entry(
    source: object,
    translation: object,
    note: object,
    path: str,
    location: str,
) -> GlossaryEntry:
    if not isinstance(source, str):
        raise _location_error(path, location, 'field "src" must be a string')
    if not isinstance(translation, str):
        raise _location_error(path, location, 'field "dst" must be a string')
    if note is None:
        note = ""
    if not isinstance(note, str):
        raise _location_error(path, location, 'field "info" must be a string')

    source = source.strip()
    translation = translation.strip()
    note = note.strip()
    if not source:
        raise _location_error(path, location, "source must not be empty")
    if not translation:
        raise _location_error(path, location, "translation must not be empty")
    return GlossaryEntry(source, translation, note)


def _deduplicate_rows(
    rows: Iterable[Tuple[GlossaryEntry, str]],
    path: str,
) -> Tuple[GlossaryEntry, ...]:
    entries: List[GlossaryEntry] = []
    seen_rows = set()
    first_target_by_source = {}
    for entry, location in rows:
        source_key = entry.source.casefold()
        first_target = first_target_by_source.get(source_key)
        if first_target is not None and first_target[0] != entry.translation:
            previous_translation, previous_location = first_target
            raise _location_error(
                path,
                location,
                'source {!r} conflicts with {}: {!r} versus {!r}'.format(
                    entry.source,
                    previous_location,
                    previous_translation,
                    entry.translation,
                ),
            )
        if first_target is None:
            first_target_by_source[source_key] = (entry.translation, location)

        if entry in seen_rows:
            continue
        seen_rows.add(entry)
        entries.append(entry)
    return tuple(entries)


def _line_error(path: str, line_number: int, message: str) -> GlossaryError:
    return _location_error(path, "line {}".format(max(1, line_number)), message)


def _location_error(path: str, location: str, message: str) -> GlossaryError:
    return GlossaryError(
        'Invalid glossary "{}" at {}: {}.'.format(
            path,
            location,
            message.rstrip("."),
        )
    )


def _os_error_message(exc: OSError) -> str:
    return str(exc.strerror or exc).rstrip(".")
