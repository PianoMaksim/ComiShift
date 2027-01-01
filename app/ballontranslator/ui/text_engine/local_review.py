"""Report review locations without duplicating the project's editable dialogue."""
import json
from pathlib import Path
import re
from typing import Dict, List, Sequence, TYPE_CHECKING
from qtpy.QtCore import QRectF
from ballontranslator.modules.translators.base import misaligned_translations, text_weight
from ballontranslator.utils.textblock import dialogue_groups
from ballontranslator.utils.review_marks import PAGE_MARKS, dialogue_stamp, update_reviewed_places
from .bubble_layout import _ink_fits

if TYPE_CHECKING:
    from .item import TextBlkItem


def _misaligned_items(items: Sequence['TextBlkItem']) -> Dict[int, str]:
    """Reasons keyed by item id for translations that look moved between boxes.

    Joined bubbles are measured together, as translation sends them together; a
    box left with only punctuation lost its words to another.
    """
    pairs = [(item, item.blk.get_text().strip(), item.toPlainText().strip()) for item in items]
    pairs = [pair for pair in pairs if pair[1] and pair[2]]
    units: Dict[int, list] = {}
    for position, group in enumerate(dialogue_groups([item.blk for item, _, _ in pairs])):
        units.setdefault(group, []).append(pairs[position])
    units = list(units.values())
    flags = misaligned_translations(
        [''.join(source for _, source, _ in unit) for unit in units],
        [''.join(translation for _, _, translation in unit) for unit in units],
        [f'第 {unit[0][0].idx + 1} 框' for unit in units],
    )
    reasons = {id(item): reason for index, reason in flags.items() for item, _, _ in units[index]}
    for item, source, translation in pairs:
        if text_weight(source) >= 1 and not text_weight(translation):
            reasons[id(item)] = '译文只有标点'
    return reasons


def record_layout_review(project, items: Sequence['TextBlkItem'], *,
                         other_reasons: Sequence[tuple[int, str]] = ()) -> List[dict]:
    """Write the current page's layout notes to the chapter's report and return them."""
    path = Path(project.directory) / "排版复核.json"
    checks = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
    if not isinstance(checks, dict):
        raise ValueError(f'{path.name} 的格式无法识别，已保留原文件。')
    notes = []
    misaligned = _misaligned_items(items)
    stored = checks.get(PAGE_MARKS)
    mark = stored.get(project.current_img) if isinstance(stored, dict) else None
    reviewed = {}
    for item in items:
        block = item.blk
        translated = item.toPlainText().strip()
        kept = getattr(block, 'keep_original', False) and not translated and block.get_text().strip()
        if isinstance(mark, dict) and mark.get('状态') == '已完成':
            reasons_now = set()
            if not kept and (not translated or not block.get_text().strip()):
                reasons_now.add('缺原文或译文')
            reviewed[item.idx + 1] = (dialogue_stamp(block.text, item.toPlainText()), reasons_now)
        if kept:
            reason = f'已保留原图，识别为「{kept}」'
            notes.append({"文字框": item.idx + 1, "请检查": [reason]})
            if item.idx + 1 in reviewed:
                reviewed[item.idx + 1][1].add(reason)
        if not translated:
            continue
        reasons = []
        if block.needs_source_repair:
            reasons.append("请核对成图中的原字和译文。若仍有原字，请选中此框单独修补。已擦净可忽略。")
        rect = QRectF(*block.bubble_shape.frame) if block.bubble_layout else item.absBoundingRect(qrect=True)
        if not _ink_fits(item, rect):
            reasons.append("文字可能超出排版区域")
        size = item.layout.max_font_size(to_px=True)
        if size < 8.9:
            reasons.append(f"字号低于 9 像素（{size:.1f}）")
        if re.search(r"[ぁ-ゖァ-ヺ]", translated):
            reasons.append("本框中文译文含假名，请确认是否有意保留")
        if id(item) in misaligned:
            reasons.append(f"译文与原文可能对不上：{misaligned[id(item)]}")
        if reasons:
            notes.append({"文字框": item.idx + 1, "请检查": reasons})
            if item.idx + 1 in reviewed:
                reviewed[item.idx + 1][1].add('；'.join(reasons))
    for box, reason in other_reasons:
        if box in reviewed:
            reviewed[box][1].add(reason)
    update_reviewed_places(mark, reviewed)
    checks[project.current_img] = notes
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return notes
