"""Local image and mask changes shared by the two independent canvas histories."""
from itertools import count
from typing import Iterator, Optional, Sequence

import numpy as np


_order = count(1)


def _edits(stack, *, active_only=True) -> Iterator['PageEdit']:
    if stack is not None:
        for i in range(stack.index() if active_only else stack.count()):
            yield from getattr(stack.command(i), 'page_edits', ())


class PageEdit:
    """An undoable patch, in original page coordinates.

    At each affected pixel keep the *other* state. While applied, that is the
    value just below this edit. While undone it is the value to reapply.
    A text restoration and a brush edit may be undone in either order.

    >>> patch = PageEdit((2, 4, 4, 5), np.zeros((1, 2, 3), np.uint8),
    ...                  np.zeros((1, 2), np.uint8))
    >>> patch.box
    (2, 4, 4, 5)
    """

    def __init__(self, box: Sequence[int], image: np.ndarray, mask: np.ndarray,
                 affected: Optional[np.ndarray] = None) -> None:
        self.box = tuple(map(int, box))
        self.image = image.copy()
        self.mask = mask.copy()
        self.affected = affected
        self.order = 0

    def overlap(self, other: 'PageEdit'):
        x, y, r, b = self.box
        l, t, u, v = other.box
        x1, y1, x2, y2 = max(x, l), max(y, t), min(r, u), min(b, v)
        if x2 <= x1 or y2 <= y1:
            return None
        return (np.s_[y1-y:y2-y, x1-x:x2-x], np.s_[y1-t:y2-t, x1-l:x2-l])

    def _swap(self, local, image: np.ndarray, mask: np.ndarray, where: np.ndarray) -> None:
        if not where.any():
            return
        saved, saved_mask = self.image[local], self.mask[local]
        saved[where], image[where] = image[where], saved[where]
        saved_mask[where], mask[where] = mask[where], saved_mask[where]

    def toggle(self, project, opposite_stack) -> None:
        """Replay only pixels belonging to this edit, beneath later active edits."""
        x, y, r, b = self.box
        image = project.inpainted_array[y:b, x:r]
        mask = project.mask_array[y:b, x:r]
        if not self.order:
            self.order = next(_order)
            # Rectangular previews often contain unchanged pixels from another
            # tool. Do not give this edit permanent ownership of those islands.
            if self.affected is None:
                self.affected = (self.mask != mask) | np.any(self.image != image, axis=2)
            self._swap(np.s_[:, :], image, mask, self.affected)
            return

        remaining = self.affected.copy()
        # The first newer edit holds the old value that would become visible
        # if it were undone. Update it instead of painting through the edit.
        for later in _edits(opposite_stack):
            if later.order <= self.order:
                continue
            overlap = self.overlap(later)
            if overlap is None:
                continue
            here, there = overlap
            hidden = remaining[here] & later.affected[there]
            self._swap(here, later.image[there], later.mask[there], hidden)
            remaining[here][hidden] = False
        self._swap(np.s_[:, :], image, mask, remaining)


def commit_edits(cleared, retained) -> None:
    """When only one history is cleared its visible edits become permanent."""
    if not cleared.index() or not retained.count():
        return
    fixed = tuple(_edits(cleared))
    if not fixed:
        return
    for edit in _edits(retained, active_only=False):
        for later in fixed:
            if edit.order < later.order:
                overlap = edit.overlap(later)
                if overlap is not None:
                    here, there = overlap
                    edit.affected[here] &= ~later.affected[there]
