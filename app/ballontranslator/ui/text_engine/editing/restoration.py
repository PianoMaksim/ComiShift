"""Prepare the complete restoration before deleting any scene item."""
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from ...pixel_history import PageEdit
from ballontranslator.utils.erase_mask import unpack_mask
from ballontranslator.utils.imgproc_utils import get_block_mask

if TYPE_CHECKING:
    from ..item import TextBlkItem
    from ballontranslator.utils.proj_imgtrans import ProjImgTrans


def _crop(record: list, shape: tuple[int, int]):
    ink = unpack_mask(record).astype(bool)
    _, x, y, w, h, _ = record
    if x + w > shape[1] or y + h > shape[0]:
        raise ValueError('erase mask extends beyond the page')
    return np.s_[y:y+h, x:x+w], ink


def restoration(project: 'ProjImgTrans', selected: Sequence['TextBlkItem'],
                items: Sequence['TextBlkItem'], *, drawing_history: bool,
                ) -> tuple[list[PageEdit], list[int], list[int]]:
    """Return disjoint edits and the surviving frame numbers to mention.

    An empty record is an explicit non-owner (e.g. a pasted copy). Missing
    records keep the legacy selection geometry, including rotated empty frames.
    """
    original, background, mask = project.img_array, project.inpainted_array, project.mask_array
    if (original is None or background is None or mask is None or
            original.shape != background.shape or original.shape[:2] != mask.shape):
        raise ValueError('original, background and mask must cover the same page')

    pending = np.zeros(mask.shape, np.uint8)
    guard = None
    crops = []
    for item in selected:
        if item.blk.keep_original:
            continue
        record = item.blk.erase_mask
        if record is None:
            local, rect = get_block_mask(item.absBoundingRect(), mask, item.rotation())
            if local is None:
                continue
            x, y, r, b = rect
            roi, ink = np.s_[y:b, x:r], local != 0
        elif record:
            roi, ink = _crop(record, mask.shape)
            # A brush elsewhere can make the placeholder nonempty without
            # recovering any part of the original lettering's mask.
            if project.recorded_mask_missing or (not mask[roi].any() and not mask.any()):
                missing = ink & (mask[roi] == 0)
                if np.any(original[roi][missing] != background[roi][missing]):
                    raise ValueError('incomplete mask with unrestored pixels')
            if drawing_history:
                # Undoing an earlier local paste must not erase the same
                # lettering after this frame has been deleted. Hold only
                # already-original pixels, never change an unmasked edit.
                cleared = ink & (mask[roi] == 0)
                if cleared.any():
                    cleared &= np.all(original[roi] == background[roi], axis=-1)
                    if cleared.any():
                        if guard is None:
                            guard = np.zeros_like(pending)
                        guard[roi] |= cleared
                        if not (ink & (mask[roi] != 0)).any():
                            crops.append(roi)
            ink &= mask[roi] != 0
        else:
            continue
        if ink.any():
            pending[roi] |= ink
            crops.append(roi)
    if not crops:
        return [], [], []

    selected_ids = {id(item) for item in selected}
    remaining = [item for item in items if id(item) not in selected_ids]
    shared, covering = [], []
    # Test every survivor against the full selection, even if three or more
    # frames share the exact same letters. Frame numbers refer to the new list.
    protected = None
    for number, item in enumerate(remaining, 1):
        record = item.blk.erase_mask
        if not record:
            continue
        roi, ink = _crop(record, mask.shape)
        if guard is not None:
            guard[roi][ink] = 0
        if (pending[roi] & ink).any():
            shared.append(number)
            if protected is None:
                protected = np.zeros(mask.shape, bool)
            protected[roi] |= ink
    if protected is not None:
        pending[protected] = 0
    for number, item in enumerate(remaining, 1):
        if not item.toPlainText().strip():
            continue
        overlap, _ = get_block_mask(item.absBoundingRect(), pending, item.rotation())
        if overlap is not None and overlap.any():
            covering.append(number)

    if guard is not None:
        pending |= guard
    edits = []
    for roi in crops:
        local = pending[roi]
        x, y, w, h = cv2.boundingRect(local)
        if w:
            area = local[y:y+h, x:x+w]
            x += roi[1].start
            y += roi[0].start
            edits.append(PageEdit((x, y, x+w, y+h), original[y:y+h, x:x+w],
                                  np.zeros((h, w), mask.dtype), area.astype(bool)))
            area[:] = 0
    return edits, shared, covering
