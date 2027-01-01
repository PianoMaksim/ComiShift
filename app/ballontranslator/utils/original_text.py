"""Keep whole non-Japanese OCR blocks as artwork in Japanese-to-Chinese runs."""
from collections.abc import Sequence
import re

import numpy as np

from .erase_mask import page_masks, unpack_mask
from .textblock import TextBlock


# Kana, including half-width and small kana, iteration and length marks, and
# Han including compatibility and extension planes. The middle dot is punctuation.
_JAPANESE = re.compile(
    r'[々〆〇〻ぁ-ゖゝ-ゟァ-ヺー-ヿㇰ-ㇿｦ-ﾟ㐀-䶿一-鿿豈-﫿'
    r'\U0001b000-\U0001b16f\U00020000-\U0002fa1f\U00030000-\U0003347f]'
)


def non_japanese(text: str) -> bool:
    """Never classify individual lines or an OCR failure as artwork.

    >>> [non_japanese(t) for t in ('！！', '♪', '80%', '', '第2話', 'っ', 'ー')]
    [True, True, True, False, False, False, False]
    """
    return bool(text.strip()) and _JAPANESE.search(text) is None


def mark_originals(blocks: Sequence[TextBlock]) -> None:
    """Decide at OCR time only. Loading or retranslating old pages is passive."""
    for block in blocks:
        if block.keep_original is False or block.translation or block.rich_text:
            continue
        block.keep_original = True if non_japanese(block.get_text()) else None


def withhold_ink(blocks: Sequence[TextBlock], mask: np.ndarray, protected: np.ndarray) -> None:
    """Keep an OCR-only copy so a later translation can release the original ink."""
    kept = [b for b in blocks if b.keep_original]
    if any(b.kept_mask is None for b in kept):
        for block, record in zip(kept, page_masks((mask != 0) & protected, kept)):
            if block.kept_mask is None:
                block.kept_mask = record


def original_area(blocks: Sequence[TextBlock], shape: tuple[int, int]) -> np.ndarray | None:
    """Exclude the detector's expanded ink without cutting into adjacent text.

    The outer margin protects detached edges. Only the actual source box and
    emphasis marks take priority where two detector rectangles overlap.
    """
    kept = [b for b in blocks if b.keep_original]
    if not kept:
        return None
    h, w = shape
    region = np.zeros(shape, bool)

    def cover(block: TextBlock, value: bool, pad: int = 0) -> None:
        if block.keep_original and block.kept_mask:
            if not pad:
                _, x, y, width, height, _ = block.kept_mask
                if x + width <= w and y + height <= h:
                    region[y:y+height, x:x+width] |= unpack_mask(block.kept_mask) != 0
            return
        for box in (block.xyxy, *block.overlay_marks):
            x, y, u, v = map(int, box)
            region[max(0, y - pad):min(h, max(0, v + pad)),
                   max(0, x - pad):min(w, max(0, u + pad))] = value

    if len(kept) == len(blocks):
        region[:] = True
        return region
    from ..modules.textdetector.detector_koharu import KoharuDetector
    margin = 2 * KoharuDetector._mask_radius(region) + 2
    for block in kept:
        cover(block, True, margin)
    for block in blocks:
        if not block.keep_original:
            cover(block, False, margin)
    for block in kept:
        cover(block, True)
    return region
