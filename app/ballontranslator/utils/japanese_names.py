"""Japanese name evidence shared by chapter analysis and portable glossary prompts."""
from functools import lru_cache
import re
from typing import Iterable, NamedTuple


HONORIFICS = ("ちゃん", "さん", "くん", "君", "様", "さま", "先輩", "先生", "殿", "氏", "たん", "ちん", "っち", "嬢")
# Words an honorific follows that address a role, not a person: お客さん, お姉ちゃん, 神様.
ROLES = frozenset((
    "客", "皆", "みな", "みんな", "兄", "姉", "父", "母", "奥", "旦那", "嬢", "前", "あなた", "おじ", "おば", "じい", "ばあ",
    "にい", "ねえ", "にー", "ねー", "巡り", "医者", "疲れ", "苦労", "世話", "かげ", "互い", "馳走", "主人", "子", "赤", "坊", "僕",
    "俺", "私", "誰", "何", "神", "王", "殿", "仏", "社長", "店長", "部長", "課長", "係長", "会長", "先生", "先輩", "後輩", "看護",
    "刑事", "運転", "駅員", "店員", "隣", "相手", "犯人", "被害", "彼氏", "彼女", "息子", "娘", "孫", "妹", "弟", "嫁", "婿", "姫", "王子",
))


_KANA = re.compile(r"[ぁ-ゖゝゞァ-ヺーヽヾ]+")


@lru_cache(maxsize=1)
def _tagger():
    from fugashi import Tagger
    return Tagger()


def name_words(source: str) -> list[tuple[str, bool, str]]:
    """Return (surface, is noun, personal name type) in reading order."""
    return [(word.text, word.noun, word.person) for word in placed_words(source)]


def is_kana(text: str) -> bool:
    """Whether ``text`` is written in kana only.

    >>> is_kana('あい'), is_kana('ミオリ'), is_kana('夢子'), is_kana('')
    (True, True, False, False)
    """
    return _KANA.fullmatch(text) is not None


class PlacedWord(NamedTuple):
    """One token and any evidence for a name at this exact position."""
    start: int
    end: int
    text: str
    noun: bool
    person: str
    title: str
    prefix: bool

    @property
    def name(self) -> str:
        # みっくん is a pet name including the honorific.
        if self.title and self.text.endswith("っ"):
            return self.text + self.title
        return self.text if self.person or self.title else ""


@lru_cache(maxsize=4096)
def placed_words(source: str) -> tuple[PlacedWord, ...]:
    """Locate the dictionary tokens once for both discovery and matching.

    >>> [(w.start, w.name) for w in placed_words("愛ちゃん") if w.name]
    [(0, '愛')]
    """
    words, at = [], 0
    tokens = _tagger()(source)
    for i, token in enumerate(tokens):
        text, feature = token.surface, token.feature
        noun = feature.pos1 == "名詞" and feature.pos2 != "数詞"
        person = feature.pos4 if noun and feature.pos2 == "固有名詞" and feature.pos3 == "人名" else ""
        found = source.find(text, at)
        if found < 0:
            return ()
        at = found + len(text)
        follower = tokens[i + 1].surface if i + 1 < len(tokens) else ""
        title = follower if noun and follower in HONORIFICS and text not in ROLES else ""
        words.append(PlacedWord(found, at, text, noun, person, title, feature.pos1 == "接頭辞"))
    return tuple(words)


def name_spans(source: str, candidates: Iterable[str]) -> dict[str, list[tuple[int, int]]]:
    """Find independent occurrences, checking boundaries before comparing lengths.

    Single characters need evidence at the same position. A longer name can
    cover a shorter one only where it is itself valid. In あいから, the か
    belongs to から, so あいか cannot hide あい.

    >>> name_spans('あいから手紙が来た。', ['あい', 'あいか'])
    {'あい': [(0, 2)]}
    >>> name_spans('ユミカさんとミカさん', ['ミカ', 'ユミカ'])
    {'ミカ': [(6, 8)], 'ユミカ': [(0, 3)]}
    """
    present = [name for name in candidates if name and name in source]
    if not present:
        return {}
    words = placed_words(source)
    starts = {w.start: w.end for w in words}
    ends = set(starts.values())
    evidence = {(w.start, w.end) for w in words if w.person or w.title}
    prefixes = {(w.start, w.end) for w in words if w.prefix}
    matches = []
    for name in present:
        kana = is_kana(name)
        start = source.find(name)
        while start >= 0:
            end = start + len(name)
            if len(name) == 1:
                valid = (start, end) in evidence
            elif kana and words:
                valid = (start, end) not in prefixes and start in starts and (end in ends or any(
                    source.startswith(title, end) and starts[start] < end + len(title) for title in HONORIFICS))
            elif name.isascii() and name.isalnum():
                # ALICEさん is Alice, MALICE is not.
                valid = not any(c.isascii() and c.isalnum() for c in (source[max(0, start - 1):start], source[end:end + 1]))
            else:
                valid = True
            if valid:
                matches.append((start, end, name))
            start = source.find(name, start + 1)

    # A dictionary name can protect its text even if it is absent from the glossary.
    covers = evidence | {(a, b) for a, b, _ in matches}
    result: dict[str, list[tuple[int, int]]] = {}
    for start, end, name in matches:
        if not any(a <= start and end <= b and b - a > len(name) for a, b in covers):
            result.setdefault(name, []).append((start, end))
    return result


def written_as_word(source: str, word: str, others: Iterable[str] = ()) -> bool:
    """Whether ``word`` is in ``source`` as a name of its own: not inside a longer name, nor kana inside another word.

    A longer name is one of ``others``, the other names known, or a word the
    dictionary reads as a person's name: 美子 is not in 久美子さん. Words in
    other script count wherever else they are written. A kana word that starts
    a word and has an honorific right after it counts too: the dictionary can
    join the honorific to the end of a name it does not know. Not when it reads
    the two as one word of its own (たくさん, かんたん).

    >>> [written_as_word(text, 'あい') for text in ('あいちゃん、おはよう', 'まあいいわ', 'あいさつして', '私はあいです')]
    [True, False, False, True]
    >>> [written_as_word(text, name) for text, name in (('そうたくん、おはよう', 'そうた'), ('りおさん', 'りお'))]
    [True, True]
    >>> [written_as_word(text, name) for text, name in (('たくさんの人が来た。', 'たく'), ('かんたんだよ。', 'かん'))]
    [False, False]
    >>> [written_as_word(text, '美子') for text in ('久美子さんが来た', '久美子と美子', '美子さん')], written_as_word('青木さん', '青木')
    ([False, True, True], True)
    >>> written_as_word('ユミカの家', 'ミカ', ['ユミカ'])
    False
    """
    return word in source and word in name_spans(source, {word, *others})
