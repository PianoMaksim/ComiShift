"""Keep manual acknowledgements tied to the dialogue that was reviewed."""
import hashlib
import json
from typing import Optional


PAGE_MARKS = '人工标记'


def dialogue_stamp(source: str | list[str] | None, translation: Optional[str]) -> str:
    """A content identifier for one box, without duplicating its editable dialogue."""
    from .textblock import source_text
    data = json.dumps([source_text(source or []).strip(), (translation or '').strip()],
                      ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def still_acknowledged(place: dict, current: Optional[str]) -> bool:
    """Older chapters have no content stamp and keep their acknowledgement until resolution."""
    return '内容校验' not in place or place['内容校验'] == current


def update_reviewed_places(mark: object, current: dict[int, tuple[str, set[str]]]) -> None:
    """Retire resolved or changed box warnings when a page is checked again.

    Whole-page reminders are owned by chapter stage checks. Unknown entries
    survive a layout save unchanged, including fields from a newer editor.
    """
    if not isinstance(mark, dict) or mark.get('状态') != '已完成':
        return
    places = mark.get('当时的提示')
    if not isinstance(places, list):
        return
    kept = []
    for place in places:
        box = place.get('文字框') if isinstance(place, dict) else None
        if (type(box) is not int or box <= 0 or not isinstance(place.get('请检查'), str)
                or ('内容校验' in place and not isinstance(place['内容校验'], str))):
            kept.append(place)
        elif box in current:
            stamp, reasons = current[box]
            if place['请检查'] in reasons and still_acknowledged(place, stamp):
                kept.append(dict(place, 内容校验=stamp))
    mark['当时的提示'] = kept
