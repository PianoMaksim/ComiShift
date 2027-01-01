"""Final text-document formatting at page and project boundaries."""

import threading
from math import ceil
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from qtpy import QT6
from qtpy.QtCore import QThread, Signal
from qtpy.QtGui import (
    QColor,
    QFont,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)

from ballontranslator.utils.config import AutoTateChuYokoConfig, pcfg
from ballontranslator.utils.fontformat import FontFormat, VerticalAlignment, font_weight_to_qt
from ballontranslator.utils.text_effects import (
    SolidPaint,
    TextEffectStack,
    effect_paint_fallback_color,
    primary_stroke,
    with_non_stroke_effects,
    with_primary_stroke,
)
from ballontranslator.utils.message import create_error_dialog
from ballontranslator.utils.textblock import TextAlignment, TextBlock
from ..misc import set_html_family
from .font_family import qfont_with_family
from .annotations import (
    apply_auto_text_combine_upright,
    apply_letter_spacing,
    apply_line_spacing,
    load_rich_text_html,
    to_rich_text_html,
)


def _load_text_block_document(block: TextBlock) -> QTextDocument:
    """Build a formatting document without constructing a scene item."""
    document = QTextDocument()
    font_format = block.fontformat
    font = qfont_with_family(
        document.defaultFont(),
        font_format.font_family,
    )
    font.setPointSizeF(font_format.size_pt)
    font.setWeight(QFont.Weight(font_weight_to_qt(
        font_format.font_weight,
        qt6=QT6,
    )))
    font.setItalic(font_format.italic)
    font.setUnderline(font_format.underline)
    document.setDefaultFont(font)

    if block.rich_text:
        load_rich_text_html(
            document,
            block.rich_text,
            letter_spacing_fallback=font_format.letter_spacing,
            vertical=font_format.vertical,
        )
        return document

    document.setPlainText(block.translation)
    cursor = QTextCursor(document)
    cursor.select(QTextCursor.SelectionType.Document)
    char_format = QTextCharFormat()
    char_format.setFont(font)
    char_format.setForeground(QColor(*font_format.foreground_color()))
    cursor.mergeCharFormat(char_format)
    cursor.mergeBlockCharFormat(char_format)
    apply_letter_spacing(
        cursor,
        font_format.letter_spacing,
        vertical=font_format.vertical,
    )
    apply_line_spacing(
        cursor,
        font_format.line_spacing,
        font_format.line_spacing_type,
    )
    return document


def apply_pipeline_font_size(block: TextBlock) -> None:
    """Apply an explicit pipeline size to saved ranges as well as block defaults."""
    if not block.rich_text:
        return
    document = _load_text_block_document(block)
    cursor = QTextCursor(document)
    cursor.select(QTextCursor.SelectionType.Document)
    char_format = QTextCharFormat()
    char_format.setFontPointSize(block.fontformat.size_pt)
    cursor.mergeCharFormat(char_format)
    cursor.mergeBlockCharFormat(char_format)
    block.rich_text = to_rich_text_html(
        document,
        line_spacing_fallback=block.fontformat.line_spacing,
        line_spacing_type_fallback=block.fontformat.line_spacing_type,
    )


def light_ink_effects(
    block: TextBlock,
    image: np.ndarray,
    source_box: Sequence[int],
    source_rim: Sequence[int],
) -> Optional[TextEffectStack]:
    """Keep automatic light lettering legible against the original artwork.

    The source box and rim precede global formatting and layout. Only change
    the primary stroke, so page items and detached selections can use their
    respective effect owners.
    """
    if (pcfg.let_fntcolor_flag == 1 or block.keep_original
            or not (pcfg.let_fntstroke_flag == 1 or pcfg.let_fnt_scolor_flag == 1)
            or block.label != 'text' or block.uses_stroke_mask
            or block.stroke_width <= 0 or min(block.fg_colors) < 205 or min(block.bg_colors) < 205
            or image is None):
        return None
    # Sample at most 128 x 128 pixels, never the repaired image.
    x, y, u, v = [round(k) for k in source_box]
    patch = image[max(0, y):max(0, v):max(1, ceil((v - y) / 128)),
                  max(0, x):max(0, u):max(1, ceil((u - x) / 128)), :3]
    if not patch.size:
        return None
    luma = np.array([.299, .587, .114])
    ink = block.fg_colors @ luma
    if ink - np.median(patch @ luma) < 80:
        return None
    stack = block.fontformat.text_effects
    if ink - source_rim @ luma >= 80:
        return with_primary_stroke(stack, paint=SolidPaint(tuple(source_rim)))
    # With no measured outline the detector records the ink colour twice.
    return with_primary_stroke(stack, width=0.)


def apply_pipeline_format(
    blk: TextBlock,
    gf: FontFormat,
    *,
    enable_detect: bool,
    enable_ocr: bool,
    is_kept: Optional[Callable[[TextBlock], bool]] = None,
) -> None:
    """Resolve measured lettering and global overrides before fitting a translation.

    Both full pages and freshly matched selections use the same rules. A retained
    line may lack a new measurement even on a page with detection enabled.

    >>> block = TextBlock()
    >>> apply_pipeline_format(block, FontFormat(), enable_detect=True, enable_ocr=False)
    >>> block.line_spacing == FontFormat().line_spacing
    True
    """
    # override font format if necessary
    override_fnt_size = pcfg.let_fntsize_flag == 1
    override_fnt_stroke = pcfg.let_fntstroke_flag == 1
    override_fnt_color = pcfg.let_fntcolor_flag == 1
    override_fnt_scolor = pcfg.let_fnt_scolor_flag == 1
    override_alignment = pcfg.let_alignment_flag == 1
    override_effect = pcfg.let_fnteffect_flag == 1
    override_writing_mode = pcfg.let_writing_mode_flag == 1
    override_font_family = pcfg.let_family_flag == 1
    if override_fnt_size or \
        blk.font_size < 0:  # fall back to global font size if font size is not valid, it will be set to -1 for detected blocks
        blk.font_size = gf.font_size
        apply_pipeline_font_size(blk)
    elif blk._detected_font_size > 0 and not enable_detect:
        blk.font_size = blk._detected_font_size
    # Read from the detected colours before the global ones replace them.
    source_stroke = blk.source_stroke_width() if enable_ocr else 0.0
    if blk.uses_panel_layout and (enable_detect or enable_ocr or override_fnt_stroke):
        # The portable pipeline separately runs detection, OCR and
        # translation with a global white stroke on every pass.
        blk.fontformat.text_effects = with_primary_stroke(
            blk.fontformat.text_effects, width=0.,
        )
    elif blk.uses_overlay_layout:
        # The detector measured the ink diameter and rim separately.
        # Retain the source paints across staged OCR and translation.
        source_stroke = 0.
    elif override_fnt_stroke:
        global_stroke = primary_stroke(gf.text_effects)
        width = (
            global_stroke.width
            if global_stroke is not None
            else 0.0
        )
        blk.fontformat.text_effects = with_primary_stroke(
            blk.fontformat.text_effects,
            width=width,
        )
    elif enable_ocr:
        blk.recalulate_stroke_width()
    if override_fnt_color and not blk.uses_overlay_layout:
        blk.set_font_colors(fg_colors=gf.frgb)
    if override_fnt_scolor and not blk.uses_overlay_layout:
        global_stroke = primary_stroke(gf.text_effects)
        paint = (
            SolidPaint(effect_paint_fallback_color(
                global_stroke.paint
            ))
            if global_stroke is not None
            else SolidPaint()
        )
        # Keep a measured dark rim when automatic light ink
        # would disappear into the global white stroke.
        if override_fnt_color or min(paint.color) < 205 or not blk.has_light_scene_text:
            blk.fontformat.text_effects = with_primary_stroke(
                blk.fontformat.text_effects,
                paint=paint,
            )
    if override_writing_mode:
        blk.vertical = gf.vertical
    if override_alignment:
        blk.alignment = gf.alignment
        blk.fontformat.vertical_alignment = gf.vertical_alignment
    elif enable_detect and blk.uses_stroke_mask and blk.vertical:
        blk.alignment = TextAlignment.Right
        blk.fontformat.vertical_alignment = VerticalAlignment.Top
    elif enable_detect:
        if blk.vertical:
            blk.alignment = TextAlignment.Center
            # Columns start at one level; short text sits in the
            # middle of its bubble or source region.
            blk.fontformat.vertical_alignment = VerticalAlignment.LevelTops
        elif not blk.src_is_vertical:
            blk.recalulate_alignment()
    if override_effect:
        blk.fontformat.text_effects = with_non_stroke_effects(
            blk.fontformat.text_effects,
            gf.text_effects,
        )
    if override_font_family or blk.font_family is None:
        blk.font_family = gf.font_family
        if blk.rich_text:
            blk.rich_text = set_html_family(blk.rich_text, gf.font_family)

    blk.line_spacing = gf.line_spacing
    blk.letter_spacing = gf.letter_spacing
    blk.italic = gf.italic
    blk.font_weight = gf.font_weight
    blk.underline = gf.underline
    blk.fontformat.standard_vertical_roman_alignment = (
        gf.standard_vertical_roman_alignment
    )
    # A detected size includes the outline the source lettering had;
    # shrink for that outline only. A Stroke the global format adds
    # for lettering must not change the size the text gets, and a
    # line kept from before this run has no size measured now.
    if (
        source_stroke > 0
        and enable_detect
        and not override_fnt_size
        and (is_kept is None or not is_kept(blk))
    ):
        blk.font_size = blk.font_size / (1 + source_stroke)

    # Apply the complete global text-transform stack.
    blk.fontformat.text_transform = gf.text_transform


def apply_auto_tate_chu_yoko(
    blocks: Sequence[TextBlock],
    settings: AutoTateChuYokoConfig,
) -> int:
    """Replace automatic Tate-chu-yoko on finalized text blocks.

    Horizontal blocks have existing Tate-chu-yoko removed but receive no new
    runs. Return the number of blocks whose persisted rich text changed.

    >>> settings = AutoTateChuYokoConfig(enabled=True, max_length=2)
    >>> block = TextBlock(translation='12')
    >>> block.vertical = True
    >>> apply_auto_tate_chu_yoko([block], settings)
    1
    """
    if not settings.enabled:
        return 0
    allowed_characters = settings.allowed_characters()
    no_characters: frozenset[str] = frozenset()
    changed = 0
    for block in blocks:
        if not block.rich_text and not block.translation:
            continue
        if (
            not block.rich_text
            and (
                not block.vertical
                or not allowed_characters
                or not any(
                    character in allowed_characters
                    for character in block.translation
                )
            )
        ):
            continue
        document = _load_text_block_document(block)
        block_allowed_characters = (
            allowed_characters if block.vertical else no_characters
        )
        if not apply_auto_text_combine_upright(
            document,
            block_allowed_characters,
            settings.max_length,
        ):
            continue
        block.rich_text = to_rich_text_html(
            document,
            line_spacing_fallback=block.fontformat.line_spacing,
            line_spacing_type_fallback=block.fontformat.line_spacing_type,
        )
        changed += 1
    return changed


class AutoTateChuYokoThread(QThread):
    """Apply automatic Tate-chu-yoko to project documents off the UI thread.

    >>> issubclass(AutoTateChuYokoThread, QThread)
    True
    """

    progress_changed = Signal(int, str)
    processing_finished = Signal(int, object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pages: List[Tuple[str, List[TextBlock]]] = []
        self._settings = AutoTateChuYokoConfig()
        self._stop_event = threading.Event()

    def start_processing(
        self,
        pages: Dict[str, List[TextBlock]],
        settings: AutoTateChuYokoConfig,
    ) -> bool:
        if self.isRunning():
            return False
        self._pages = list(pages.items())
        self._settings = settings.copy()
        self._stop_event.clear()
        self.start()
        return True

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        changed_blocks: List[TextBlock] = []
        error: Optional[Exception] = None
        try:
            total_pages = len(self._pages)
            for page_index, (page_name, blocks) in enumerate(
                self._pages,
                start=1,
            ):
                for block in blocks:
                    if self._stop_event.is_set():
                        break
                    if apply_auto_tate_chu_yoko(
                        (block,),
                        self._settings,
                    ):
                        changed_blocks.append(block)
                if self._stop_event.is_set():
                    break
                self.progress_changed.emit(
                    round(page_index / total_pages * 100),
                    page_name,
                )
        except Exception as exception:
            error = exception

        self.processing_finished.emit(
            len(changed_blocks),
            tuple(changed_blocks),
        )
        if error is not None:
            create_error_dialog(
                error,
                self.tr('Failed to apply automatic Tate-chu-yoko.'),
                'AutoTateChuYokoApplyFailed',
            )
