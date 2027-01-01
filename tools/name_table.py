"""Person names of a chapter, and the names the user has confirmed.

A chapter's text is searched for person names. A name stays new until the user
confirms it in the names table: only confirmed names, and words the user said
are not names, are written to 人名表.json. Confirmed names go into a chapter's
术语表.txt before it is translated, and a name changed in the table is changed
in the chapter's translations.

>>> memory = Memory()
>>> memory.confirm({'宇佐美': '宇佐美', 'みく': '未来'}, set(), '第1话')
>>> memory.translations()
{'宇佐美': '宇佐美', 'みく': '未来'}
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
import html
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import TYPE_CHECKING, Iterable, Iterator, Optional

from launch import _block_text, checked_project, name_render_candidates, read
from portable import APP
from ballontranslator.modules.context.glossary import managed_glossary_view, parse_text_glossary, with_managed_glossary_records
from ballontranslator.utils.japanese_names import HONORIFICS, name_spans, name_words, placed_words, written_as_word
from ballontranslator.utils.chapter_glossary import CHAPTER_GLOSSARY
from name_recovery import NameWork, read_name_work, write_name_record

if TYPE_CHECKING:
    from opencc import OpenCC

NAMES_FILE = APP / "config" / "人名表.json"
VERSION = 1
LOGGER = logging.getLogger(__name__)

_KANJI = re.compile(r"[一-鿿々]+")
_CHINESE = re.compile(r"[一-鿿·]+")
# Common forms of address can recur in every line where a character appears. Without a
# previously confirmed mapping they are not adequate evidence for an editable person name.
_ROLE_TRANSLATIONS = frozenset((
    "老师 同学 教授 前辈 后辈 师傅 师父 先生 小姐 女士 哥哥 弟弟 姐姐 妹妹 爸爸 妈妈 爷爷 奶奶 "
    "叔叔 阿姨 大叔 医生 护士 警察 店长 社长 主任 部长 队长 客人 主人 大家 你们 我们 他们 她们"
).split())
# A title right after the old spelling (未来酱, 未来小姐) shows that the sentence means the person.
_TITLES_AFTER_NAME = ("酱", "君", "桑", "老师", "同学", "前辈", "先生", "小姐", "女士", "哥哥", "姐姐", "弟弟", "妹妹")
_COMMENTS = ("#", "//", "\\\\")
# The longest Chinese piece compared when looking for a name's translation.
_LONGEST = 6


@dataclass(frozen=True)
class Line:
    """One text box: its page, its number on the page from 1, the source and the translation."""
    page: str
    box: int
    source: str
    translation: str
    rich_text: str = ""


@dataclass
class Name:
    """One name found in a chapter, without its honorific.

    ``before`` is how the chapter translates it now as far as comparing its
    sentences can tell, and '' when it cannot; only a ``sure`` one is replaced
    when the user changes the name. ``known`` is the translation the user
    confirmed earlier, None for a name seen for the first time. Names with the
    same ``person`` number are one person.

    >>> Name('夢子', lines=[3], forms=['夢子ちゃん']).likely
    True
    """
    ja: str
    lines: list[int] = field(default_factory=list)
    forms: list[str] = field(default_factory=list)
    before: str = ""
    sure: bool = False
    known: Optional[str] = None
    person: int = 0
    # Per-box given names that must not become a surname replacement, including on legacy retries.
    given_names: dict[int, str] = field(default_factory=dict, repr=False)
    # Reviewed here without teaching other chapters a spelling.
    reviewed: bool = False

    @property
    def likely(self) -> bool:
        """Seen in two sentences or with an honorific: what real names have in common."""
        return len(self.lines) > 1 or bool(self.forms)

    @property
    def differs(self) -> bool:
        """A confirmed name that this chapter translates another way."""
        return self.known is not None and self.before != self.known

    @property
    def asks(self) -> bool:
        """Whether the user has something to decide about this name."""
        return self.differs if self.known is not None else self.likely

    @property
    def guessed(self) -> bool:
        """A first translation of a new name that only wording repeated in its sentences points to.

        Only a translation that writes every character of a kanji name, simplified,
        is the name itself (夢子, 梦子). One shared character can be chance (夢子, 孩子),
        and a kana name shares none (みく, 学校): the user confirms those.

        >>> [Name(ja, before=zh, sure=True).guessed for ja, zh in (('みく', '学校'), ('夢子', '孩子'), ('夢子', '梦子'))]
        [True, True, False]
        >>> Name('みく', before='未来', sure=True, known='未来').guessed
        False
        """
        return self.known is None and bool(self.before) and not (self.sure and _spelled_out(self.ja, self.before))


@dataclass
class Person:
    """One person: every name they go by, Japanese to Chinese, and the chapter they were first seen in."""
    names: dict[str, str]
    first_seen: str = ""


@dataclass
class Memory:
    """The names the user confirmed, and the words the user said are not names.

    >>> memory = Memory([Person({'宇佐美': '宇佐美', 'みく': '未来'}, '第1话')])
    >>> memory.confirm({'みく': '美久', 'ミック': '小美'}, {'宇佐美'}, '第2话')
    >>> [(person.names, person.first_seen) for person in memory.people]
    [({'宇佐美': '宇佐美'}, '第1话'), ({'みく': '美久', 'ミック': '小美'}, '第1话')]
    >>> memory.reject('ミック'); memory.translations(), sorted(memory.rejected)
    ({'宇佐美': '宇佐美', 'みく': '美久'}, ['ミック'])
    """
    people: list[Person] = field(default_factory=list)
    rejected: set[str] = field(default_factory=set)

    def translations(self) -> dict[str, str]:
        return {ja: zh for person in self.people for ja, zh in person.names.items()}

    def companions(self, ja: str) -> list[str]:
        """The other names of the person who goes by this name."""
        return next(([other for other in person.names if other != ja] for person in self.people if ja in person.names), [])

    def confirm(self, group: dict[str, str], apart: set[str], chapter: str) -> None:
        """Remember one person's names. ``apart`` are names decided to be someone else.

        People already remembered under one of the names become this person;
        their names not mentioned here stay with them.
        """
        merged, first_seen = {}, ""
        for person in [person for person in self.people if group.keys() & person.names.keys()]:
            merged.update({ja: zh for ja, zh in person.names.items() if ja not in apart})
            first_seen = first_seen or person.first_seen
            self.people.remove(person)
            # Names decided to be someone else stay remembered until their own group is confirmed.
            left = {ja: zh for ja, zh in person.names.items() if ja in apart}
            if left:
                self.people.append(Person(left, person.first_seen))
        merged.update(group)
        self.people.append(Person(merged, first_seen or chapter))
        self.rejected -= group.keys()

    def reject(self, ja: str) -> None:
        """Remember that this word is not a name."""
        for person in list(self.people):
            person.names.pop(ja, None)
            if not person.names:
                self.people.remove(person)
        self.rejected.add(ja)

    def to_json(self) -> dict:
        return {
            "version": VERSION,
            "说明": "这里只有在人名表里确认过的名字，和点过「不是人名」的词；没确认的不会写进来。",
            "人名": [{"名字": person.names, "首次出现": person.first_seen} for person in self.people],
            "不是人名": sorted(self.rejected),
        }


def load_memory() -> Memory:
    """Read the confirmed names. Entries that cannot be understood are skipped with a warning.

    A file that cannot be read at all raises, so that nothing gets saved over it.
    """
    if not NAMES_FILE.is_file():
        return Memory()
    data = read(NAMES_FILE)
    if not isinstance(data, dict) or not isinstance(data.get("人名", []), list):
        raise ValueError(f"{NAMES_FILE.name} 不是预期的格式，原文件已保留。")
    memory, skipped = Memory(), 0
    for entry in data.get("人名", []):
        names = entry.get("名字") if isinstance(entry, dict) else None
        if not isinstance(names, dict):
            skipped += 1
            continue
        kept = {ja: zh for ja, zh in names.items() if isinstance(zh, str) and ja.strip() and zh.strip()}
        skipped += len(names) - len(kept)
        if kept:
            first_seen = entry.get("首次出现")
            memory.people.append(Person(kept, first_seen if isinstance(first_seen, str) else ""))
    rejected = data.get("不是人名", [])
    if isinstance(rejected, list):
        memory.rejected = {word for word in rejected if isinstance(word, str)}
        skipped += len(rejected) - len(memory.rejected)
    else:
        skipped += 1
    if skipped:
        LOGGER.warning("%s 里有 %d 处内容无法识别，已略过", NAMES_FILE, skipped)
    return memory


def save_memory(memory: Memory) -> None:
    NAMES_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_name_record(NAMES_FILE, json.dumps(memory.to_json(), ensure_ascii=False, indent=2).encode("utf-8"))


def chapter_lines(folder: Path, pages: Optional[dict] = None) -> list[Line]:
    """Every text box of a chapter in page order."""
    if pages is None:
        pages, _ = checked_project(folder)
    return [Line(page, number, _block_text(block).replace("\n", ""), str(block.get("translation") or ""),
                 str(block.get("rich_text") or ""))
            for page, blocks in pages.items() for number, block in enumerate(blocks, 1)]


def shared_piece(own: list[str], others: list[str], like: str = "") -> str:
    """The Chinese piece most of a name's sentences share and other sentences do not, or ''.

    ``like`` is a name written in kanji. Its translation has as many
    characters, mostly the same ones, which tells it from the words around it.

    >>> shared_piece(['梦子酱的胸部', '看到梦子姐时', '梦子，过来'], ['过来看看', '胸部'])
    '梦子'
    >>> shared_piece(['是宇佐美未来小姐吧', '我是宇佐美未来'], [], '宇佐美')
    '宇佐美'
    >>> shared_piece(['只有一句梦子'], [])
    ''
    """
    if len(own) < 2:
        return ""
    sizes = [len(like)] if like else range(2, _LONGEST + 1)
    counts: dict[str, int] = {}
    for text in own:
        # In the order written, so that equal pieces are told apart the same way every time.
        for piece in dict.fromkeys(text[start:start + size] for size in sizes for start in range(len(text) - size + 1)):
            counts[piece] = counts.get(piece, 0) + 1
    best, best_score = "", .45
    for piece, count in counts.items():
        if count < max(2, len(own) * .5) or not _CHINESE.fullmatch(piece):
            continue
        elsewhere = sum(piece in text for text in others) / max(1, len(others))
        # Without the kanji to go by, a longer piece wins a tie: the whole name rather than a part of it.
        nudge = .05 * sum(character in like for character in piece) if like else .01 * len(piece)
        score = count / len(own) - 3 * elsewhere + nudge
        if score > best_score:
            best, best_score = piece, score
    return best


def _settled_edges(piece: str, texts: list[str]) -> bool:
    """Whether what stands next to a piece changes from sentence to sentence, which shows where it begins and ends.

    >>> _settled_edges('梦子', ['梦子，早上好', '看到梦子姐时'])
    True
    >>> _settled_edges('梅子', ['由梅子，早上好', '由梅子在哪里'])
    False
    """
    before, after = set(), set()
    for text in texts:
        for match in re.finditer(re.escape(piece), text):
            before.add(text[match.start() - 1:match.start()] if match.start() else "")
            after.add(text[match.end():match.end() + 1])
    # The start or end of a sentence and punctuation are edges by themselves.
    return all(len(side) > 1 or not _CHINESE.fullmatch(next(iter(side), "")) for side in (before, after))


def _translation_in_use(name: Name, own: list[str], others: list[str], explained: bool = False) -> None:
    """Set how a name's sentences translate it, and whether that is certain enough to replace.

    ``explained`` says the name always comes with the same company in the
    source, an honorific or the other half of a full name, so the same
    character next to its translation every time is no cause for doubt.
    """
    kanji = len(name.ja) > 1 and _KANJI.fullmatch(name.ja) is not None
    piece = shared_piece(own, others, name.ja) if kanji else ""
    name.before = piece or shared_piece(own, others)
    if piece:
        # Repeated wording can be an unrelated noun. An honorific in the source gives no
        # evidence that e.g. 山田 means 老师; it can only explain the boundary of a plausible name.
        # 鈴蘭 shares no character with 铃兰 until it is simplified.
        name.sure = bool(set(piece) & set("".join(_written_forms(name.ja)))) and (
            explained or piece == name.ja or _settled_edges(piece, own))
    else:
        name.sure = not kanji and bool(name.before) and len(own) > 2 and _settled_edges(name.before, own)
    if name.before in _ROLE_TRANSLATIONS and name.before != name.known:
        name.sure = False


def _split_full_name(first: Name, second: Name) -> None:
    """Give a surname and given name that always come together their own halves of the translation."""
    a, b = first.before, second.before
    if not a or not b:
        return
    if b.startswith(a) and len(b) > len(a):
        second.before = b[len(a):]
    elif a.endswith(b) and len(a) > len(b):
        first.before = a[:-len(b)]
    elif a == b:
        # Names written in kanji keep their length in Chinese: 加賀園子 is 加贺 and 园子.
        if _KANJI.fullmatch(first.ja) and len(a) > len(first.ja):
            first.before, second.before = a[:len(first.ja)], a[len(first.ja):]
        elif _KANJI.fullmatch(second.ja) and len(a) > len(second.ja):
            first.before, second.before = a[:-len(second.ja)], a[-len(second.ja):]


_KATAKANA_AFTER_NAME = re.compile(r"[ァ-ヺー]+")


def _name_samples(name: Name, lines: list[Line], occurrences: list[dict[str, list[tuple[int, int]]]],
                  translated: dict[int, str]) -> list[str]:
    """Keep the given name out of the evidence for a surname, even when the tagger missed it.

    Learn the boundary from repeated full spellings before discarding lines that already
    use a remembered surname. Otherwise only the abbreviated forms remain on reopening.

    >>> lines = [Line('p', i, '山田ミカ', zh) for i, zh in enumerate(['山田美香', '山田美香！', '美香？'], 1)]
    >>> translations = {i: line.translation for i, line in enumerate(lines)}
    >>> _name_samples(Name('山田', [0, 1, 2]), lines, [{'山田': [(0, 2)]}] * 3, translations)
    ['山田', '山田']
    """
    samples = {i: translated[i] for i in name.lines if i in translated}
    if len(samples) < 2 or len(name.ja) < 2 or not _KANJI.fullmatch(name.ja):
        return list(samples.values())
    joined: dict[str, list[int]] = {}
    for i in samples:
        spans = occurrences[i][name.ja]
        if len(spans) == 1 and (kana := _KATAKANA_AFTER_NAME.match(lines[i].source, spans[0][1])):
            joined.setdefault(kana.group(), []).append(i)
    for indices in joined.values():
        if len(indices) < 2:
            continue
        spellings = set(_written_forms(name.ja))
        if name.known:
            spellings.add(name.known)
        # Two characters are the shortest repeated piece considered by shared_piece.
        # Use a boundary only if separate boxes attest it for the same Japanese full name.
        seen, repeated = set(), set()
        for i in indices:
            text = samples[i]
            tails = {text[end:end + 2] for surname in spellings for _, end in _outside(text, surname, spellings)}
            tails = {tail for tail in tails if len(tail) == 2 and _CHINESE.fullmatch(tail)}
            repeated.update(seen & tails)
            seen.update(tails)
        if len(repeated) != 1:
            continue
        tail = repeated.pop()
        if any(tail in surname for surname in spellings):
            continue
        for i in indices:
            text = samples[i]
            if text.count(tail) != 1:
                continue
            # 山田美香 supplies 山田, 美香 supplies no surname, 山本美香 can still supply 山本.
            name.given_names[i] = tail
            prefix = text.partition(tail)[0]
            samples[i] = prefix if prefix and _CHINESE.fullmatch(prefix[-1]) else ""
    return [text for text in samples.values() if text.strip()]


def find_names(lines: list[Line], memory: Memory) -> list[Name]:
    """The person names in a chapter's text, in the order they first appear.

    A word counts as a name where the dictionary tags it as a person's name or
    an honorific follows it; confirmed names are found wherever they are
    written. Words the user said are not names are left out.
    """
    names: dict[str, Name] = {}
    pairs: list[tuple[str, str]] = []
    # Names written across several words, found as text instead of as one word.
    written: set[str] = set()
    known = memory.translations()
    parsed = [placed_words(line.source) for line in lines]
    candidates = set(known) | {w.name for words in parsed for w in words if w.name and w.name not in memory.rejected}
    occurrences = [name_spans(line.source, candidates) for line in lines]
    for words, spans in zip(parsed, occurrences):
        previous = ""
        for word in words:
            text = word.name
            # A dictionary token such as ミカ in ユ|ミカ must not create a row,
            # an honorific or a surname pairing on the strength of that split.
            if not text or (word.start, word.start + len(text)) not in spans.get(text, ()):
                previous = ""
                continue
            name = names.setdefault(text, Name(text))
            if text != word.text:
                written.add(text)
            elif word.title and text + word.title not in name.forms:
                name.forms.append(text + word.title)
            if previous and word.person == "名":
                pairs.append((previous, text))
            # Only a surname directly before a given name makes one person.
            previous = text if word.person == "姓" and not word.title else ""
    # A common surname cannot establish that two siblings are one person.
    neighbours: dict[str, set[str]] = {}
    for first, second in pairs:
        neighbours.setdefault(first, set()).add(second)
        neighbours.setdefault(second, set()).add(first)
    pairs = [(first, second) for first, second in pairs if first != second
             and len(neighbours[first]) == len(neighbours[second]) == 1]
    present = {ja for spans in occurrences for ja in spans}
    for ja, zh in known.items():
        if ja in present:
            names.setdefault(ja, Name(ja)).known = zh
            written.add(ja)
    for index, (words, spans) in enumerate(zip(parsed, occurrences)):
        for ja, positions in spans.items():
            if ja in names and (ja in written or any(
                    w.noun and w.text == ja and (w.start, w.end) in positions for w in words)):
                names[ja].lines.append(index)
    translated = {index: line.translation for index, line in enumerate(lines) if line.translation.strip()}
    paired = {ja for pair in pairs for ja in pair}
    for name in names.values():
        own = _name_samples(name, lines, occurrences, translated)
        different = [text for text in own if not name.known or name.known not in text]
        mine = set(name.lines)
        titled = bool(name.forms) and all(any(form in lines[index].source for form in name.forms) for index in mine)
        others = [text for index, text in translated.items() if index not in mine]
        explained = titled or name.ja in paired
        _translation_in_use(name, different, others, explained)
        if not name.before and name.known and len(name.known) < len(name.ja) and _KANJI.fullmatch(name.ja):
            # A short historical spelling can be inside the old one in every sentence (梦 in 梦子).
            # Require evidence for the extra characters from the Japanese name, not surrounding prose.
            longer = Name(name.ja)
            _translation_in_use(longer, own, others, explained)
            extra = longer.before.replace(name.known, "", 1)
            if (longer.sure and name.known in longer.before and extra
                    and all(character in name.ja for character in extra)):
                name.before, name.sure = longer.before, True
    for first, second in dict.fromkeys(pairs):
        if first in names and second in names and names[first].known is None and names[second].known is None:
            _split_full_name(names[first], names[second])
    for name in names.values():
        if name.known is not None and not name.before:
            # Nothing says otherwise: the chapter uses the confirmed translation wherever it names the person.
            name.before, name.sure = name.known, True
    # People: a surname with its given name, and the names remembered as one person.
    group = {ja: ja for ja in names}

    def root(ja: str) -> str:
        while group[ja] != ja:
            ja = group[ja]
        return ja

    # Manual identities are authoritative; new guesses must not bridge two of them.
    owners: set[str] = set()
    for person in memory.people:
        aliases = [ja for ja in person.names if ja in names]
        if aliases:
            group.update(dict.fromkeys(aliases, aliases[0]))
            owners.add(aliases[0])
    for first, second in dict.fromkeys(pairs):
        a, b = root(first), root(second)
        # Seeing a new given name next to yesterday's surname may be meeting a
        # sibling in a different chapter. Extending a confirmed identity is manual.
        if a == b or a in owners or b in owners:
            continue
        group[b] = a
    numbers: dict[str, int] = {}
    for name in names.values():
        name.person = numbers.setdefault(root(name.ja), len(numbers) + 1)
    return list(names.values())


def mentions(source: str, ja: str) -> bool:
    """Whether ``source`` names ``ja``: one character only where it is read as a person (not in 恋愛),
    kana only as whole words (not あい in まあいいわ).

    >>> mentions('夢子は？', '夢子'), mentions('恋愛は難しい', '愛'), mentions('愛さん、おはよう', '愛')
    (True, False, True)
    >>> mentions('まあいいわ', 'あい'), mentions('あいちゃん、おはよう', 'あい')
    (False, True)
    """
    return written_as_word(source, ja)


def typed_name(lines: list[Line], ja: str) -> Name:
    """A name the user typed into the table: found wherever it is written in the chapter."""
    name = Name(ja, [index for index, line in enumerate(lines) if mentions(line.source, ja)])
    mine = set(name.lines)
    own = [lines[index].translation for index in name.lines if lines[index].translation.strip()]
    _translation_in_use(name, own, [line.translation for index, line in enumerate(lines)
                                    if index not in mine and line.translation.strip()])
    return name


@dataclass(frozen=True)
class GlossarySource:
    r"""The exact glossary version a chapter operation started with, including a missing file.

    >>> GlossarySource(b'\xef\xbb\xbfA->B\r\n').text
    'A->B\n'
    """
    raw: Optional[bytes]

    @classmethod
    def read(cls, folder: Path) -> 'GlossarySource':
        try:
            return cls((folder / CHAPTER_GLOSSARY).read_bytes())
        except FileNotFoundError:
            return cls(None)

    @property
    def text(self) -> str:
        return (self.raw or b'').decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')

    def check(self, folder: Path) -> None:
        if self != self.read(folder):
            raise OSError(f'「{CHAPTER_GLOSSARY}」已在别处更改。请重新打开人名表，按最新内容核对后再试。')


def _review_stamp(lines: list[Line], name: Name, edits: dict[tuple[str, int], str], *, legacy: bool = False) -> str:
    """Match the displayed occurrences plus approved edits, independent of unrelated box numbers.

    >>> line = Line('1.png', 1, '夢子', '梦子')
    >>> name = Name('夢子', [0])
    >>> _review_stamp([line], name, {}) == _review_stamp([line], name, {('1.png', 1): '由梅子'})
    False
    """
    boxes = []
    for i in name.lines:
        line = lines[i]
        translation = edits.get((line.page, line.box), line.translation)
        # Only the original batch 44 format included the box number. Keep duplicate occurrences.
        if legacy:
            boxes.append((line.page, line.box, line.source, translation))
        else:
            boxes.append((line.page, line.source, translation))
    text = json.dumps([name.ja, name.known, sorted(boxes)], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_names(folder: Path, *, pages: Optional[dict] = None,
               state: Optional[NameWork] = None) -> tuple[Path, list[Line], list[Name], GlossarySource]:
    """A chapter's text, the names in it, and its glossary as written."""
    lines = chapter_lines(folder, pages)
    names = find_names(lines, load_memory())
    reviewed = (state or read_name_work(folder)).data.get("reviewed_names", {})
    for name in names:
        if stamp := reviewed.get(name.ja):
            name.reviewed = stamp == _review_stamp(lines, name, {}) or stamp == _review_stamp(lines, name, {}, legacy=True)
    return folder, lines, names, GlossarySource.read(folder)


def _mixed_spelling(lines: list[Line], name: Name, target: str) -> bool:
    """A matching majority is not evidence that every translated box uses the name."""
    return (any(target in lines[i].translation for i in name.lines)
            and any(lines[i].translation.strip() and target not in lines[i].translation for i in name.lines))


def needs_confirmation(lines: list[Line], name: Name, previous: dict) -> bool:
    """Use the same evidence for the chapter badge and its individual rows."""
    if name.reviewed:
        return False
    if name.known is None:
        return name.likely and any(lines[i].translation.strip() for i in name.lines)
    if not name.differs and not _mixed_spelling(lines, name, name.known):
        return False
    return any(lines[i].translation.strip() and name.known not in lines[i].translation
               and (name.ja, name.known) not in previous.get((lines[i].page, lines[i].box), {})
               for i in name.lines)


def undecided_names(lines: list[Line], names: list[Name], previous: dict) -> int:
    """How many names still wait for the user: likely new ones, and confirmed ones a sentence
    translates another way that was not already left as it was at an earlier confirmation.

    ``previous`` maps (page, box) to the (name, translation) pairs left unchanged there.

    >>> lines = [Line('1.png', 1, '夢子！', '梦子！'), Line('1.png', 2, '夢子？', '由梅子？')]
    >>> name = Name('夢子', [0, 1], before='梦子', known='由梅子')
    >>> undecided_names(lines, [name], {})
    1
    >>> undecided_names(lines, [name], {('1.png', 1): {('夢子', '由梅子'): {}}})
    0
    """
    return sum(needs_confirmation(lines, name, previous) for name in names)


def _glossary_source(line: str) -> Optional[str]:
    """The source of one glossary line, or None for a blank or comment line."""
    line = line.strip()
    if not line or line.startswith(_COMMENTS):
        return None
    if "\t" in line:
        return line.split("\t", 1)[0].strip()
    return line.split("->", 1)[0].strip() if "->" in line else None


def _note(ja: str, companions: Iterable[str]) -> str:
    others = "、".join(other for other in companions if other != ja)
    note = f"人名，和 {others} 是同一个人" if others else "人名"
    return note + ("；仅当指人时使用，普通词及复合词不套用" if len(ja) == 1 else "")


def glossary_with_names(text: str, entries: dict[str, tuple[str, str]], rejected: Iterable[str] = ()) -> str:
    """Refresh generated entries while preserving every handwritten mapping and note.

    Only an exact original with verified provenance is editable by the program.
    Changing even its note makes it manual. Older per-line records are also read.
    """
    body, originals = managed_glossary_view(text)
    raw = body.splitlines()
    left = {ja.casefold(): (ja, zh, note) for ja, (zh, note) in entries.items()}
    excluded = {ja.casefold() for ja in rejected}
    sources = [_glossary_source(line) for line in raw]
    owned = {i for i, source in enumerate(sources) if source and raw[i] in originals}
    manual = {source.casefold() for i, source in enumerate(sources) if source and i not in owned}
    out = []
    managed = set()
    for i, (line, source) in enumerate(zip(raw, sources)):
        key = source.casefold() if source else None
        if i in owned:
            if key in excluded or key in manual:
                continue
            if key in left:
                ja, zh, note = left.pop(key)
                line = f"{ja}->{zh} #{note}"
            managed.add(line)
        out.append(line)
    for key, (ja, zh, note) in left.items():
        if key not in manual and key not in excluded:
            line = f"{ja}->{zh} #{note}"
            out.append(line)
            managed.add(line)
    updated = body if out == raw else "\n".join(out) + "\n" if out else ""
    return with_managed_glossary_records(updated, managed)


def _chapter_entries(lines: list[Line], memory: Memory, choices: dict[str, str],
                     before_translation: bool) -> tuple[dict[str, tuple[str, str]], set[str]]:
    """Single-letter names always need positive evidence, including names typed by hand."""
    candidates = {ja.casefold() for ja in choices}
    single = {ja for ja in choices if len(ja) == 1}
    needed = candidates if before_translation else {ja.casefold() for ja in single}
    found: set[str] = set()
    for line in lines:
        if needed <= found:
            break
        found.update(name_spans(line.source.casefold(), candidates))
    entries = {ja: (zh, _note(ja, memory.companions(ja))) for ja, zh in choices.items()
               if (not before_translation and ja not in single) or ja.casefold() in found}
    return entries, single - entries.keys()


def plan_name_glossary(folder: Path, lines: list[Line], memory: Memory, confirmed: dict[str, str],
                       rejected: Iterable[str], edited_text: Optional[str] = None, *,
                       before_translation: bool = False, source: Optional[GlossarySource] = None) -> Optional[str]:
    """Return the validated final chapter text without writing; None means no change on disk.

    Confirmation passes the user's edited text directly. Translation preparation uses the
    same merge with before_translation=True so absent names are not added to new chapters.
    """
    entries, absent = _chapter_entries(lines, memory, confirmed, before_translation)
    return _merge_chapter_glossary(folder, entries, set(rejected) | memory.rejected | absent, edited_text,
                                   source=source or GlossarySource.read(folder), migrate=not before_translation)


def _merge_chapter_glossary(folder: Path, entries: dict[str, tuple[str, str]], rejected: set[str],
                            edited_text: Optional[str] = None, *, source: GlossarySource, migrate: bool = True) -> Optional[str]:
    path = folder / CHAPTER_GLOSSARY
    old = source.text
    base = old if edited_text is None else edited_text
    if edited_text is not None:
        # When editing both tabs, an explicitly removed line wins over a default tick.
        before = {key.casefold() for line in old.splitlines() if (key := _glossary_source(line))}
        after = {key.casefold() for line in base.splitlines() if (key := _glossary_source(line))}
        deleted = before - after
        entries = {ja: value for ja, value in entries.items() if ja.casefold() not in deleted}
    new = glossary_with_names(base, entries, rejected)
    parse_text_glossary(new, str(path))
    if not migrate and new != old and managed_glossary_view(new) == managed_glossary_view(old):
        return None
    return None if new == old else new


def _decide(memory: Memory, title: str, confirmed: dict[str, str], people: dict[str, int],
            rejected: Iterable[str]) -> None:
    """Enter the user's choices in the memory: each person's names together, words that are not names apart."""
    for ja in rejected:
        memory.reject(ja)
    groups: dict[int, dict[str, str]] = {}
    for ja, zh in confirmed.items():
        groups.setdefault(people[ja], {})[ja] = zh
    for group in groups.values():
        memory.confirm(group, confirmed.keys() - group.keys(), title)


def decided_glossary(folder: Path, title: str, lines: list[Line], confirmed: dict[str, str],
                     people: dict[str, int], rejected: set[str], glossary: Optional[str] = None, *,
                     original_glossary: Optional[GlossarySource] = None) -> str:
    """The chapter glossary confirming these choices would leave, without writing anything.

    A sentence retranslated before the names are saved reads this text.
    """
    memory = load_memory()
    _decide(memory, title, confirmed, people, rejected)
    if original_glossary is not None:
        original_glossary.check(folder)
    source = original_glossary or GlossarySource.read(folder)
    text = plan_name_glossary(folder, lines, memory, confirmed, rejected, glossary, source=source)
    return source.text if text is None else text


def glossary_conflicts(text: str, confirmed: dict[str, str], source: Optional[str] = None) -> list[tuple[str, str, str]]:
    """(name, glossary translation, chosen translation) of each chosen name ``text`` translates another way.

    The program never rewrites a handwritten line, so a model reading ``text``
    keeps translating such a name the old way. With ``source``, only the names
    that sentence names count.

    >>> glossary_conflicts('夢子->梦子\\n学園->学院\\n', {'夢子': '由梅子', '学園': '学院'})
    [('夢子', '梦子', '由梅子')]
    >>> glossary_conflicts('愛->爱\\n', {'愛': '小爱'}, '夢子は恋愛が苦手')
    []
    """
    entries = parse_text_glossary(text, CHAPTER_GLOSSARY)
    chosen = {ja.casefold(): zh for ja, zh in confirmed.items()}
    if source is not None:
        present = name_spans(source.casefold(), chosen.keys() | {e.source.casefold() for e in entries})
        chosen = {key: zh for key, zh in chosen.items() if key in present}
    return [(entry.source, entry.translation, chosen[key]) for entry in entries
            if (key := entry.source.casefold()) in chosen and entry.translation != chosen[key]]


def _store_glossary(folder: Path, text: Optional[str], source: GlossarySource) -> None:
    if text is None:
        return
    write_name_record(folder / CHAPTER_GLOSSARY, text.encode("utf-8"), before_replace=lambda: source.check(folder))


def add_remembered_names(folder: Path) -> int:
    """Before a chapter is translated: put the confirmed names its text contains into its glossary.

    Lines the chapter's glossary already has for a name are kept. Returns the
    number of names the text contains.
    """
    memory = load_memory()
    lines = chapter_lines(folder)
    choices = memory.translations()
    entries, absent = _chapter_entries(lines, memory, choices, True)
    source = GlossarySource.read(folder)
    text = _merge_chapter_glossary(folder, entries, memory.rejected | absent, source=source, migrate=False)
    _store_glossary(folder, text, source)
    return len(entries)


Span = tuple[int, int, str]


def _splice(text: str, spans: list[Span]) -> str:
    """Replace disjoint, ordered spans in the unchanged input exactly once."""
    pieces, last = [], 0
    for start, end, replacement in spans:
        pieces.extend((text[last:start], replacement))
        last = end
    return "".join((*pieces, text[last:]))


def _rich_replacement(rich: str, plain: str, spans: list[Span]) -> Optional[str]:
    """Splice the same ranges in Qt's saved text nodes, leaving style tags intact.

    A name divided across styled spans or HTML whose text disagrees with the
    preview requires manual review. Paragraph breaks may be implicit in HTML.
    """
    if not rich:
        return ""
    body = re.search(r"<body\b[^>]*>", rich, re.I)
    if body is None:
        return None
    nodes = re.split(r"(<[^>]*>)", rich[body.end():])
    offset = used = 0
    for i in range(0, len(nodes), 2):
        text = html.unescape(nodes[i])
        if not text or (text.isspace() and not plain.startswith(text, offset)):
            continue
        while not plain.startswith(text, offset) and offset < len(plain) and plain[offset].isspace():
            offset += 1
        if not plain.startswith(text, offset):
            return None
        end = offset + len(text)
        local = []
        while used < len(spans) and spans[used][0] < end:
            a, b, new = spans[used]
            if a < offset or b > end:
                return None
            local.append((a - offset, b - offset, new))
            used += 1
        if local:
            nodes[i] = html.escape(_splice(text, local), quote=False)
        offset = end
    return rich[:body.end()] + "".join(nodes) if used == len(spans) and not plain[offset:].strip() else None


def rewrite_rich(rich: str, plain: str, new: str) -> Optional[str]:
    """Put a retranslated sentence into a box's saved rich text line by line, keeping its styled runs.

    A box without rich text takes any sentence; one whose lines no longer match
    its runs returns None and is left to the editor.

    >>> rich = '<html><body><p><span style="color:#000">梦子呢？</span></p></body></html>'
    >>> rewrite_rich(rich, '梦子呢？', '由梅子去哪了？')
    '<html><body><p><span style="color:#000">由梅子去哪了？</span></p></body></html>'
    >>> rewrite_rich(rich, '梦子呢？', '由梅子\\n去哪了？') is None
    True
    >>> rewrite_rich('', '梦子呢？', '由梅子\\n去哪了？')
    ''
    """
    if not rich:
        return ""
    old_lines, new_lines = plain.split("\n"), new.split("\n")
    if len(old_lines) != len(new_lines):
        return None
    spans, offset = [], 0
    for old, line in zip(old_lines, new_lines):
        spans.append((offset, offset + len(old), line))
        offset += len(old) + 1
    return _rich_replacement(rich, plain, spans)


@dataclass(frozen=True)
class RenamePreview:
    """One opt-in suggestion for a chapter text box, or an explanation for manual review.

    ``doubt`` says why a suggestion that can be applied waits for a look first.
    """
    page: str
    box: int
    source: str
    before: str
    after: str
    reason: str
    targets: tuple[tuple[str, str], ...]
    rich_before: str = field(repr=False)
    rich_after: str = field(repr=False)
    # Japanese name, original character offset, original spelling. No second copy of the dialogue.
    hits: tuple[tuple[str, int, str], ...] = field(default=(), repr=False)
    doubt: str = ""
    # An unchanged sentence offered for reading or explicit retranslation only.
    reference: bool = False

    @property
    def key(self) -> tuple[str, int]:
        return self.page, self.box

    @property
    def can_apply(self) -> bool:
        return not self.reference and not self.reason

    def proof_for(self, ja: str, lock: Optional[str] = None) -> dict:
        proof = {"snapshot": _box_digest(self.source, self.before, self.rich_before)}
        reason = self.reason if lock is None else lock
        if reason:
            proof["locked"] = reason
        else:
            proof["hits"] = [[offset, old] for owner, offset, old in self.hits if owner == ja]
        return proof


def _positions(text: str, word: str) -> list[tuple[int, int]]:
    """Include overlapping occurrences so ambiguity cannot disappear in str.replace."""
    return [(m.start(), m.start() + len(word)) for m in re.finditer(r"(?=" + re.escape(word) + ")", text)]


def _outside(text: str, part: str, wholes: Iterable[str]) -> list[tuple[int, int]]:
    """Where ``part`` is written in ``text``, leaving out where it is inside one of the longer ``wholes``.

    >>> _outside('美香小姐去接由美香小姐了。', '美香', ['由美香', '小姐']), _outside('久美子さん', '美子', ['久美子'])
    ([(0, 2)], [])
    """
    covered = [span for whole in wholes if part in whole and whole != part for span in _positions(text, whole)]
    return [(a, b) for a, b in _positions(text, part) if not any(c <= a and b <= d for c, d in covered)]


def _box_digest(source: str, translation: str, rich_text: str) -> str:
    return hashlib.sha256(json.dumps([source, translation, rich_text], ensure_ascii=False).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _name_simplifier() -> Optional["OpenCC"]:
    """The optional Chinese converter that gives kanji names their simplified spelling (夢子, 梦子)."""
    try:
        from opencc import OpenCC
        return OpenCC("t2s")
    except (ImportError, OSError):
        return None


def _written_forms(ja: str) -> tuple[str, ...]:
    """How Chinese text writes a Japanese name character for character: as it is, and simplified if that differs.

    >>> _written_forms('夢子'), _written_forms('青木')
    (('夢子', '梦子'), ('青木',))
    """
    converter = _name_simplifier()
    simplified = converter.convert(ja) if converter is not None else ja
    return (ja,) if simplified == ja else (ja, simplified)


def _spelled_out(ja: str, zh: str) -> bool:
    """Whether a translation is a Japanese name written out whole and in order, as it is or simplified.

    >>> [_spelled_out('夢子', zh) for zh in ('梦子', '孩子', '子梦')], _spelled_out('山下', '下山'), _spelled_out('愛', '恋爱')
    ([True, False, False], False, False)
    >>> _spelled_out('鈴蘭', '铃兰'), _spelled_out('青木', '青木'), _spelled_out('みく', '未来')
    (True, True, False)
    """
    return zh in _written_forms(ja)


@lru_cache(maxsize=1)
def _common_words() -> frozenset[str]:
    """The Chinese words of the bundled segmenter's dictionary, empty if it cannot be read."""
    try:
        import pickle
        import spacy_pkuseg
        # The package's own word list, loaded the way the package loads it.
        with open(Path(spacy_pkuseg.__file__).parent / "dicts" / "default.pkl", "rb") as file:
            return frozenset(pickle.load(file).split())
    except (ImportError, OSError, pickle.UnpicklingError, AttributeError) as error:
        LOGGER.warning("Chinese word list unavailable, ordinary words are not told from names: %s", error)
        return frozenset()


def _ordinary_word(text: str, start: int, end: int) -> str:
    """The ordinary Chinese word ``text[start:end]`` may belong to: itself (未来) or a longer one (恋爱); '' if none.

    >>> _ordinary_word('她担心自己的未来。', 6, 8), _ordinary_word('美织，快跑！', 0, 2), _ordinary_word('她不懂恋爱。', 4, 5)
    ('未来', '', '恋爱')
    """
    words = _common_words()
    if end - start > 1 and text[start:end] in words:
        return text[start:end]
    return next((text[left:right] for left in range(max(0, start - 3), start + 1)
                 for right in range(end, min(len(text), end + 3) + 1)
                 if (left, right) != (start, end) and text[left:right] in words), "")


def _ordinary_use(source: str, ja: str) -> bool:
    """Whether ``source`` uses ``ja`` as an ordinary word: a noun not read as a person, with no honorific after it.

    >>> _ordinary_use('自分の未来が心配', '未来'), _ordinary_use('未来さん、これから', '未来')
    (True, False)
    >>> _ordinary_use('夢子は？', '夢子')
    False
    """
    words = name_words(source)
    return any(text == ja and noun and not person and (i + 1 == len(words) or words[i + 1][0] not in HONORIFICS)
               for i, (text, noun, person) in enumerate(words))


def build_preview(lines: list[Line], names: list[Name], confirmed: dict[str, str], *,
                  previous: Optional[dict] = None, include_matches: bool = False) -> list[RenamePreview]:
    """Show exact before/after sentences before any edit; callers opt in by (page, box).

    >>> sample = [Line('1.png', 1, '夢子は？', '梦子呢？')]
    >>> build_preview(sample, [Name('夢子', [0], before='梦子', sure=True)], {'夢子': '梦'})[0].after
    '梦呢？'
    """
    found = {n.ja: n for n in names}
    previous = previous or {}
    by_line: dict[int, dict[str, Name]] = {}
    references: dict[int, list[tuple[str, str]]] = {}
    for ja, new in confirmed.items():
        name = found.get(ja) or typed_name(lines, ja)
        found[ja] = name
        unchanged = name.before == new and name.known in (new, None)
        mixed = unchanged and _mixed_spelling(lines, name, new)
        for i in name.lines:
            if not lines[i].translation.strip():
                continue
            if include_matches:
                references.setdefault(i, []).append((ja, new))
            if not unchanged or mixed and new not in lines[i].translation:
                by_line.setdefault(i, {})[ja] = name
    for i, line in enumerate(lines):
        for ja, zh in previous.get((line.page, line.box), {}):
            if confirmed.get(ja) == zh:
                by_line.setdefault(i, {})[ja] = found[ja]
    preview = []
    for i in sorted(by_line.keys() | references.keys()):
        line = lines[i]
        text = line.translation
        if not text.strip():
            continue
        if i not in by_line:
            preview.append(RenamePreview(line.page, line.box, line.source, text, text, "",
                                         tuple(references[i]), line.rich_text, line.rich_text, reference=True))
            continue
        targets, spans, hits, reason = [], [], [], ""
        ordinary = None
        # Where a spelling read off this chapter's sentences is about to be replaced: the Japanese name.
        guessed: dict[tuple[int, int], str] = {}
        present = [other for other in found.values() if i in other.lines or other.ja in line.source]
        retained = previous.get((line.page, line.box), {})
        for name in by_line[i].values():
            new = confirmed[name.ja]
            saved = retained.get((name.ja, new))
            if saved is not None and saved.get("accepted") is True:
                continue
            already = _positions(text, new)
            # Someone else's longer name keeps all of itself: renaming 美香 leaves the 美香 of 由美香 alone,
            # renaming 美子 the 美子 of 久美子. Where two names cross, nothing tells which one is meant.
            others = [other for other in present
                      if other.ja != name.ja and not (other.person and other.person == name.person)]
            written = name_spans(line.source, [name.ja, *(other.ja for other in others)]).get(name.ja, [])
            if saved is None and name.ja in line.source and not written:
                continue
            spelled = {spelling: other.ja for other in others
                       for spelling in (other.known, other.before, confirmed.get(other.ja)) if spelling}
            taken = [span for spelling in spelled for span in _positions(text, spelling)]
            # The known spelling is evidence even if a different spelling was inferred from
            # other boxes. Find all ranges in the original sentence; never search replacement text.
            olds = {name.before: name.sure} if name.before else {}
            if name.known:
                olds[name.known] = True
            # A remembered spelling can be trusted. One read off this chapter's sentences can belong to
            # someone else in them (玲子 beside 夢子 every time) unless it writes out the name itself.
            guess = name.before if name.before and name.before != name.known and not _spelled_out(
                name.ja, name.before) else ""
            options = []
            if saved is not None and "proof" in saved:
                # A later majority can change the inferred spelling. Reuse only the exact
                # saved offsets for this unchanged box and target, or its original lock.
                proof = saved["proof"]
                if not isinstance(proof, dict) or proof.get("snapshot") != _box_digest(line.source, text, line.rich_text):
                    reason = "原句、格式或复核依据已改变，请在精修中核对"
                elif isinstance(proof.get("locked"), str) and proof["locked"]:
                    reason = proof["locked"]
                else:
                    recorded = proof.get("hits")
                    if (not isinstance(recorded, list) or not recorded or not all(
                        isinstance(hit, list) and len(hit) == 2 and type(hit[0]) is int and hit[0] >= 0
                        and isinstance(hit[1], str) and hit[1] and hit[1] != new and text.startswith(hit[1], hit[0])
                        for hit in recorded)):
                        reason = "上次的替换位置无法验证，请手动核对"
                    else:
                        options = [(a, a + len(old), True) for a, old in recorded]
                olds = {}
            elif saved is not None and len(name.ja) > 1 and _KANJI.fullmatch(name.ja) and name.ja in line.source:
                # A legacy record has no offsets. A literal Japanese name still present in
                # the Chinese is independently locatable. A guess based only on co-occurrence is not.
                spelling = name.ja
                if spelling not in text and (converter := _name_simplifier()) is not None:
                    spelling = converter.convert(spelling)
                locations = _positions(text, spelling) if spelling and len(spelling) == len(name.ja) else []
                # Without an original preview, never infer boundaries from an embedded
                # substring such as 梦子 inside 由梦子. Earlier independent evidence can
                # still identify the whole word; do not overwrite an explicitly uncertain guess.
                if locations and all((a == 0 or not text[a - 1].isalnum()) and
                                     (b == len(text) or not text[b].isalnum()) for a, b in locations):
                    olds.setdefault(spelling, True)
            for old, sure in olds.items():
                if old == new:
                    continue
                for a, b in _outside(text, old, spelled):
                    if any(c <= a and b <= d for c, d in already):
                        continue
                    crossing = next((text[c:d] for c, d in taken if a < d and c < b and not (a <= c and d <= b)), "")
                    if crossing and not reason:
                        reason = f"「{old}」和另一个人的译名「{crossing}」连在一起，请在精修中核对"
                    options.append((a, b, sure))
                    if old == guess:
                        guessed[a, b] = name.ja
            # Even a recorded offset from an older version can have mistaken the
            # given name for the surname. Never reuse it for a literal replacement.
            given = name.given_names.get(i)
            if given and any(given in text[a:b] for a, b, _ in options):
                reason = "旧译名可能是名字的一部分，请核对姓和名"
                options = []
            # Historical and inferred spellings for this SAME person may nest ("梦" / "梦子").
            # Among reliable matches the longer one accounts for both. Other overlaps remain ambiguous.
            options = [(a, b, sure) for a, b, sure in options if not any(
                c <= a and b <= d and (a, b) != (c, d) and certain for c, d, certain in options)]
            matches = [(a, b, new) for a, b, _ in options]
            if not matches and already and saved is None:
                continue
            if already and reason.startswith("旧译名不能可靠定位") and name.before == new:
                reason = f"原译已含「{new}」，上次保留了这句，请核对"
            targets.append((name.ja, new))
            if not reason and not matches:
                # The old spelling is there, but only as part of someone else's (玲子 of レイコ's 玲子小姐).
                inside = next(((old, owner, whole) for old in olds for whole, owner in spelled.items()
                               if old != new and old != whole and old in whole and whole in text), None)
                if inside:
                    reason = "「{}」在{}的译名「{}」里，这句不自动改".format(*inside)
            if not reason and (not matches or any(not sure for _, _, sure in options)):
                reason = "旧译名不能可靠定位，请核对原文"
            if len(matches) > min(len(written), line.source.count(name.ja)):
                reason = "旧译名出现次数超过原文，无法区分人名和其他词"
            if not reason and matches and _ordinary_use(line.source, name.ja):
                # 自分の未来 translated 自己的未来: the old spelling is there, but not as the person.
                reason = f"原文中「{name.ja}」在这里像普通词，不能确定指人，请手动核对"
            possible_nouns = {text[a:b] for a, b, _ in matches if text[a:b] in line.source and text[a:b] not in by_line[i]}
            if possible_nouns:
                if ordinary is None:
                    ordinary = {word for word, noun, person in name_words(line.source) if noun and not person}
                if ordinary & possible_nouns:
                    reason = "原文中也有同形普通名词，不能确定译文里的词指人，请手动核对"
            spans.extend(matches)
            hits.extend((name.ja, a, text[a:b]) for a, b, _ in matches)
        if not targets:
            if i in references:
                preview.append(RenamePreview(line.page, line.box, line.source, text, text, "",
                                             tuple(references[i]), line.rich_text, line.rich_text, reference=True))
            continue
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            reason = "几个替换范围重叠，请逐一核对"
        after_rich = None if reason else _rich_replacement(line.rich_text, text, spans)
        if after_rich is None and not reason:
            reason = "富文本和译文范围不一致，请在精修中修改"
        # 未来 written for 将来, 爱 in 恋爱, or 爱 the verb: the old spelling is there, maybe not as the person.
        doubt = ""
        if not reason:
            for a, b, _ in spans:
                single = b - a == 1
                # A title after a longer spelling shows the person (未来酱); after one character it can be
                # the next word (她爱姐姐).
                word = "" if not single and text.startswith(_TITLES_AFTER_NAME, b) else _ordinary_word(text, a, b)
                if word:
                    doubt = (f"「{word}」也是常用词，这里不一定指人，核对后再勾" if word == text[a:b]
                             else f"「{text[a:b]}」在「{word}」里，这里不一定指人，核对后再勾")
                elif single:
                    doubt = f"「{text[a:b]}」只有一个字，这里不一定指人，核对后再勾"
                elif (a, b) in guessed:
                    doubt = f"「{text[a:b]}」是从这一章的译文猜的，不一定是「{guessed[a, b]}」，核对后再勾"
                if doubt:
                    break
        preview.append(RenamePreview(line.page, line.box, line.source, text, "" if reason else _splice(text, spans),
                                     reason, tuple(targets), line.rich_text, after_rich or "", tuple(hits), doubt))
    return preview


def read_preview_records(folder: Path, pages: dict, *, state: Optional[NameWork] = None) -> dict:
    """Recover legacy per-box evidence from a matching pre-edit snapshot off the UI thread.

    A missing/unusable backup is normal. No legacy record becomes editable solely
    because of its existence. Current and backup source, translation and style must
    match exactly before any suggestion from the older chapter is considered.

    >>> read_preview_records(Path('没有记录的章节'), {})
    {}
    """
    from name_recovery import deferred_name_records

    records = deferred_name_records(folder, pages, state=state)
    targets: dict[str, set[str]] = {}
    for entries in records.values():
        for (ja, zh), entry in entries.items():
            if "proof" not in entry:
                targets.setdefault(ja, set()).add(zh)
    if not targets:
        return records
    backup = folder / f"imgtrans_{folder.name}.json.改名前"
    try:
        older = read(backup)["pages"]
        before = chapter_lines(folder, older)
        inferred = find_names(before, Memory())
        proposals = build_preview(before, inferred, {ja: next(iter(values)) for ja, values in targets.items()
                                                     if len(values) == 1})
    except FileNotFoundError:
        return records
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        LOGGER.warning("无法从旧工程备份核对改名建议：%s", error)
        return records
    for row in proposals:
        entries = records.get(row.key)
        if not entries:
            continue
        old = older[row.page][row.box - 1]
        current = pages[row.page][row.box - 1]
        if any(old.get(k) != current.get(k) for k in ("text", "translation", "rich_text")):
            continue
        for pair in row.targets:
            if pair in entries and "proof" not in entries[pair]:
                entries[pair]["proof"] = row.proof_for(pair[0])
    return records


@dataclass
class Outcome:
    """What confirming the names table changed in a chapter.

    ``unreplaced`` lists (page, box, Japanese name, new translation) of the
    sentences a changed name could not be replaced in.
    """
    pages: list[str] = field(default_factory=list)
    sentences: int = 0
    unreplaced: list[tuple[str, int, str, str]] = field(default_factory=list)
    remembered: int = 0
    unfinished: int = 0
    retained: int = 0


@contextmanager
def _backup_for_commit(project: Path) -> Iterator[None]:
    """Keep a writable pre-edit copy only if this project commit succeeds.

    Earlier versions copied the read-only attribute onto the backup. Rename
    the old backup aside intact; a failed commit restores its bytes and mode.
    The project itself is never made writable by this operation.
    """
    backup = project.with_name(project.name + ".改名前")
    staged = previous = None
    moved = installed = False
    try:
        with project.open("rb") as source, tempfile.NamedTemporaryFile(
            dir=project.parent, prefix=backup.name + ".", suffix=".tmp", delete=False
        ) as dest:
            staged = Path(dest.name)
            shutil.copyfileobj(source, dest)
        if backup.exists():
            if not backup.is_file():
                raise OSError(f"工程备份路径不是文件：{backup}")
            previous = staged.with_suffix(".previous")
            # The previous file may itself be read-only. Windows permits renaming it.
            backup.rename(previous)
            moved = True
        os.replace(staged, backup)
        installed = True
        yield
    except Exception as error:
        try:
            if moved:
                os.replace(previous, backup)
                moved = False
            elif installed:
                backup.unlink()
        except OSError as failure:
            LOGGER.exception("未能还原改名前的备份 %s", backup)
            location = f"；原备份保存在 {previous}" if moved else ""
            error.add_note(f"请检查工程备份 {backup}：{failure}{location}")
        raise
    else:
        if moved:
            try:
                try:
                    previous.unlink()
                except PermissionError:
                    # Only our displaced, obsolete copy can lose this old attribute.
                    # A hard/symbolic link could share it with a file outside the chapter.
                    old = previous.lstat()
                    if (not getattr(old, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY
                            or not stat.S_ISREG(old.st_mode) or old.st_nlink != 1):
                        raise
                    previous.chmod(old.st_mode | stat.S_IWRITE)
                    previous.unlink()
            except OSError:
                LOGGER.warning("改名已保存，上一代备份仍保留在 %s", previous, exc_info=True)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def confirm_names(folder: Path, title: str, lines: list[Line], names: list[Name], confirmed: dict[str, str],
                  people: dict[str, int], rejected: set[str], glossary: Optional[str] = None, *,
                  original_glossary: Optional[GlossarySource] = None,
                  approved: frozenset[tuple[str, int]] = frozenset(),
                  shown: Optional[list[RenamePreview]] = None,
                  rewritten: Optional[dict[tuple[str, int], str]] = None,
                  accepted: frozenset[tuple[str, int]] = frozenset(),
                  reviewed: frozenset[str] = frozenset()) -> Outcome:
    """Save glossary choices; apply only the exact sentences the user selected.

    ``confirmed`` maps each name the user confirmed to its translation and
    ``people`` each of them to its person number. ``reviewed`` acknowledges
    unchecked names for this chapter only, without choosing a spelling. ``glossary``
    is the chapter's glossary as the user rewrote it, None when left alone.
    ``rewritten`` holds sentences the user had translated again, by (page, box);
    an approved one replaces its box's whole translation instead of the names in it.
    """
    from name_recovery import FILE as RECOVERY_FILE, record_name_work

    project = folder / f"imgtrans_{folder.name}.json"
    data = read(project) if (confirmed or rejected or reviewed) and (lines or project.exists()) else {}
    pages = data.get("pages", {})
    state = read_name_work(folder)
    prior = read_preview_records(folder, pages, state=state) if pages and state.data["notes"] else {}
    previews = build_preview(lines, names, confirmed, previous=prior, include_matches=bool(rewritten))
    displayed = {row.key: row for row in shown} if shown is not None else None
    memory = load_memory()
    previous_memory = memory.to_json()
    _decide(memory, title, confirmed, people, rejected)
    source = original_glossary or GlossarySource.read(folder)
    if confirmed or rejected or glossary is not None:
        glossary = plan_name_glossary(folder, lines, memory, confirmed, rejected, glossary, source=source)
    outcome = Outcome()
    changed = {}
    edits = {}
    evidence = {}
    # Reverting a target to the existing spelling produces no proposal at all.
    # Retire only that name's old note, not the other reminders in this box.
    resolved = [(page, box, ja) for (page, box), entries in prior.items() for ja, zh in entries
                if ja in rejected or (ja in confirmed and confirmed[ja] != zh
                                      and confirmed[ja] in (pages[page][box - 1].get("translation") or ""))]
    retained = []
    for row in previews:
        blocks = pages.get(row.page, [])
        block = blocks[row.box - 1] if 0 < row.box <= len(blocks) else None
        current = (isinstance(block, dict) and _block_text(block).replace("\n", "") == row.source
                   and str(block.get("translation") or "") == row.before
                   and str(block.get("rich_text") or "") == row.rich_before)
        same_proposal = displayed is None or displayed.get(row.key) == row
        # An approved retranslation replaces the whole box; the name spans no longer matter.
        new = (rewritten or {}).get(row.key) if row.key in approved else None
        if row.reference and new is None:
            continue
        # Only an explicit decision about the exact row on screen retires a warning.
        # A concurrent edit, a different proposal or a failed retranslation stays reviewable.
        if (row.key in accepted and row.key not in approved and displayed is not None
                and current and same_proposal):
            for ja, zh in row.targets:
                retained.append((row.page, row.box, ja, zh))
                evidence[row.page, row.box, ja, zh] = row.proof_for(ja)
            outcome.retained += 1
            continue
        rich = rewrite_rich(row.rich_before, row.before, new) if new is not None and current else None
        if new is not None and rich is not None:
            after = new, rich
        elif new is None and row.key in approved and row.can_apply and current and same_proposal:
            after = row.after, row.rich_after
        else:
            for ja, zh in row.targets:
                key = (row.page, row.box, ja, zh)
                outcome.unreplaced.append(key)
                # Do not promote a plan that went stale between preview and confirmation.
                lock = row.reason if current else "复核期间本句已被编辑，请手动核对"
                if new is not None and current:
                    lock = "重翻的译文和这个框的格式对不上，请在精修中修改"
                elif new is None and row.key in approved and not same_proposal:
                    lock = "复核依据已变化，本次未替换，请手动核对"
                evidence[key] = row.proof_for(ja, lock)
            continue
        block["translation"], block["rich_text"] = after
        edits[row.key] = block["translation"]
        changed[row.page] = None
        resolved.extend((row.page, row.box, ja) for ja, _ in row.targets if row.key in prior)
        outcome.sentences += 1
    # Do not create a delivery for an unfinished page that never had a result.
    # A hand-finished page may have a saved result without a pipeline finish flag.
    if changed:
        if getattr(project.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY:
            raise PermissionError(f"工程文件为只读，未保存改名。请取消该文件的只读属性后重试：{project}")
        eligible = name_render_candidates(folder, changed, data.get("image_info", {}))
        outcome.pages = [p for p in changed if p in eligible]
        outcome.unfinished = len(changed) - len(outcome.pages)
    # A newly saved full name can take occurrences away from a shorter one, even on
    # “仅保存人名”. Recompute membership using the updated memory and the text the user saw.
    targets = {n.ja: n.known for n in names if (n.reviewed or n.ja in reviewed)
               and n.ja not in confirmed and n.ja not in rejected}
    reviewed_names = {}
    if targets:
        previous_stamps = state.data.get("reviewed_names", {})
        for name in find_names(lines, memory):
            if name.ja not in targets or name.known != targets[name.ja]:
                continue
            stamp = _review_stamp(lines, name, edits)
            if stamp != previous_stamps.get(name.ja):
                reviewed_names[name.ja] = stamp
    outcome.remembered = len(confirmed)
    # Project edits are last. If any settings write fails, a retry still sees the
    # original dialogue. Restore already committed settings too (including hand edits).
    restore: dict[Path, Optional[bytes]] = {}
    temporary: Optional[Path] = None

    def original(path: Path) -> Optional[bytes]:
        return path.read_bytes() if path.exists() else None

    try:
        if original_glossary is not None and glossary is None:
            original_glossary.check(folder)
        if glossary is not None:
            path = folder / CHAPTER_GLOSSARY
            _store_glossary(folder, glossary, source)
            restore[path] = source.raw
        if previous_memory != memory.to_json():
            before = original(NAMES_FILE)
            save_memory(memory)
            restore[NAMES_FILE] = before
        if changed:
            with tempfile.NamedTemporaryFile(dir=folder, prefix=project.name + ".", suffix=".tmp",
                                             mode="w", encoding="utf-8", delete=False) as staging:
                temporary = Path(staging.name)
                json.dump(data, staging, ensure_ascii=False)
        if outcome.pages or outcome.unreplaced or resolved or retained or reviewed_names:
            path = folder / RECOVERY_FILE
            before = original(path)
            record_name_work(folder, outcome.pages, outcome.unreplaced, pages, evidence=evidence,
                             resolved=resolved, accepted=retained, reviewed_names=reviewed_names)
            restore[path] = before
        if temporary is not None:
            with _backup_for_commit(project):
                os.replace(temporary, project)
    except Exception as error:
        for path, previous in reversed(restore.items()):
            try:
                if path == folder / CHAPTER_GLOSSARY:
                    saved = GlossarySource(glossary.encode('utf-8'))
                    write_name_record(path, previous, before_replace=lambda: saved.check(folder))
                elif previous is None:
                    path.unlink(missing_ok=True)
                else:
                    write_name_record(path, previous)
            except OSError as failure:
                LOGGER.exception("未能恢复 %s", path)
                error.add_note(f"还需要手动检查 {path}：{failure}")
        raise
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                LOGGER.warning("临时工程文件没能清除：%s", temporary)
    return outcome
