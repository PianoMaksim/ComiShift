"""Compact page-coordinate ownership of erased text, independent of the editable frame."""
import base64
import binascii
from typing import TYPE_CHECKING, Iterable, Optional, Sequence
import zlib

import cv2
import numpy as np

if TYPE_CHECKING:
    from .textblock import TextBlock


# None is a legacy or as-yet unrecorded box. [] explicitly owns no pixels.
# A non-empty record is [version, left, top, width, height, compressed row bits].
EraseMask = Optional[list]
_MAX_PIXELS = 128 * 1024 * 1024
_MAX_SIDE = 1 << 20


def _check_bounds(x: int, y: int, width: int, height: int) -> None:
    if (min(x, y) < 0 or min(width, height) < 1 or width * height > _MAX_PIXELS
            or max(x + width, y + height) > _MAX_SIDE):
        raise ValueError('invalid erase mask bounds')


def _rows(record: list) -> np.ndarray:
    if (not isinstance(record, list) or len(record) != 6 or record[0] != 1
            or any(type(v) is not int for v in record[:5]) or not isinstance(record[5], str)):
        raise ValueError('invalid erase mask format')
    _, x, y, w, h, payload = record
    _check_bounds(x, y, w, h)
    stride = (w + 7) // 8
    size = stride * h
    if len(payload) > 2 * size + 128:
        raise ValueError('oversize erase mask')
    try:
        decoder = zlib.decompressobj()
        bits = decoder.decompress(base64.b64decode(payload, validate=True), size + 1)
    except (binascii.Error, zlib.error, ValueError) as error:
        raise ValueError('invalid erase mask data') from error
    if len(bits) != size or not decoder.eof or decoder.unused_data:
        raise ValueError('invalid erase mask length')
    rows = np.frombuffer(bits, np.uint8).reshape(h, stride)
    if w % 8 and (rows[:, -1] & ((1 << (8 - w % 8)) - 1)).any():
        raise ValueError('invalid erase mask padding')
    if not rows.any():
        raise ValueError('empty erase mask payload')
    return rows


def validate_erase_mask(record: EraseMask) -> None:
    if record is not None and not (isinstance(record, list) and not record):
        _rows(record)


def pack_mask(mask: np.ndarray, x: int = 0, y: int = 0) -> list:
    """Crop to ink before encoding, retaining absolute page coordinates.

    >>> pack_mask(np.array([[0, 255, 0]], np.uint8), 10, 20)[:5]
    [1, 11, 20, 1, 1]
    """
    ink = np.asarray(mask) > 0
    left, top, w, h = cv2.boundingRect(ink.view(np.uint8))
    if not w:
        return []
    x, y = int(x) + left, int(y) + top
    _check_bounds(x, y, w, h)
    bits = np.packbits(ink[top:top + h, left:left + w], axis=1)
    return [1, x, y, w, h, base64.b64encode(zlib.compress(bits)).decode('ascii')]


def unpack_mask(record: list) -> np.ndarray:
    """Decode only the local binary crop, without allocating a page."""
    return np.unpackbits(_rows(record), axis=1, count=record[3])


def union_masks(records: Iterable[EraseMask]) -> EraseMask:
    """Retain earlier strokes when boxes merge or the same box is repaired again."""
    values = [r for r in records if r is not None]
    parts = [r for r in values if r]
    if not parts:
        return [] if values else None
    if len(parts) == 1:
        return list(parts[0])
    x, y = min(r[1] for r in parts), min(r[2] for r in parts)
    w = max(r[1] + r[3] for r in parts) - x
    h = max(r[2] + r[4] for r in parts) - y
    _check_bounds(x, y, w, h)
    union = np.zeros((h, w), np.uint8)
    for record in parts:
        _, left, top, width, height, _ = record
        i, j = left - x, top - y
        union[j:j + height, i:i + width] |= unpack_mask(record)
    return pack_mask(union, x, y)


def _exclude_owned(free: np.ndarray, x: int, y: int, blocks: Iterable['TextBlock']) -> None:
    """Subtract existing erasures and held lettering from a local candidate mask."""
    h, w = free.shape
    for block in blocks:
        owner = block.erase_mask or block.kept_mask
        if not owner:
            continue
        _, a, b, width, height, _ = owner
        l, t, r, d = max(a, x), max(b, y), min(a + width, x + w), min(b + height, y + h)
        if l < r and t < d:
            free[t-y:d-y, l-x:r-x] &= unpack_mask(owner)[t-b:d-b, l-a:r-a] == 0


def has_unclaimed_ink(block: 'TextBlock', mask: np.ndarray, blocks: Iterable['TextBlock'],
                      protected: Optional[np.ndarray]) -> bool:
    """An empty frame becomes eligible only over unowned, still-masked ink."""
    x, y, r, d = map(int, block.xyxy)
    x, y = max(x, 0), max(y, 0)
    if r <= x or d <= y:
        return False
    free = mask[y:d, x:r] != 0
    if protected is not None:
        free[protected[y:d, x:r]] = False
    if not free.any():
        return False
    _exclude_owned(free, x, y, blocks)
    return bool(free.any())


def unclaimed_ink(record: list, mask: np.ndarray, blocks: Iterable['TextBlock'], *, held: bool) -> list:
    """Transfer orphan ink only. Held lettering has not been erased yet."""
    _, x, y, w, h, _ = record
    if mask is None or x + w > mask.shape[1] or y + h > mask.shape[0]:
        return []
    free = unpack_mask(record) != 0
    if not held:
        free &= mask[y:y+h, x:x+w] != 0
    _exclude_owned(free, x, y, blocks)
    return pack_mask(free, x, y)


def _source_rect(block: 'TextBlock', fallback: np.ndarray, w: int, h: int) -> np.ndarray:
    """The original text usually sits well inside its enlarged balloon rectangle."""
    lines = getattr(block, 'lines', None)
    if lines is not None:
        try:
            points = np.asarray(lines, dtype=float).reshape(-1, 2)
        except (TypeError, ValueError):
            return fallback
        if not points.size:
            return fallback
        bounds = np.r_[points.min(axis=0), points.max(axis=0)]
        if np.isfinite(bounds).all():
            rect = np.clip(bounds, 0, [w, h, w, h]).astype(int)
            if (rect[2:] > rect[:2]).all():
                return rect
    return fallback


def _split_joined(labels, stats, owners, cores, rects):
    """Split only dense masks spanning separate bodies of text, never a grazing stroke."""
    shared = {}
    for label, candidates in cores.items():
        if len(candidates) < 2:
            continue
        boxes = np.array([rects[i] for i in candidates])
        if (boxes[:, :2].max(axis=0) < boxes[:, 2:].min(axis=0)).all():
            continue  # The body of the original text itself overlaps.
        x, y, width, height = stats[label, :4]
        ys, xs = np.nonzero(labels[y:y + height, x:x + width] == label)
        xs += x
        ys += y
        best = np.full(xs.shape, np.inf)
        chosen = np.full(xs.shape, owners[label], dtype=np.int32)
        for i in candidates:
            l, t, r, b = rects[i]
            dx = np.maximum(0, np.maximum(l - xs, xs - (r - 1)))
            dy = np.maximum(0, np.maximum(t - ys, ys - (b - 1)))
            d = dx * dx + dy * dy
            closer = (d < best) | ((d == best) & (owners[label] == i))
            best[closer] = d[closer]
            chosen[closer] = i
        # Replace only the joined component with its local pieces. Background
        # label 0 is never owned. Other components keep their original rank.
        owners[label] = -1
        for i in candidates:
            keep = chosen == i
            if keep.any():
                local = np.zeros((height, width), np.uint8)
                local[ys[keep] - y, xs[keep] - x] = 1
                shared.setdefault(i, []).append(pack_mask(local, x, y))
    return shared


def page_masks(written: np.ndarray, blocks: Sequence['TextBlock']) -> list[list]:
    """Assign each connected stroke once. Expanded model windows are not owners.

    Rank by covered pixels, then distance to the box and finally its centre.
    Keep single strokes and detached marks intact. Two dense text bodies may
    touch after detector dilation, even when the original lettering is separate.
    """
    if not blocks:
        return []
    if len(blocks) == 1:
        return [pack_mask(written)]
    h, w = written.shape
    n, labels, stats, centers = cv2.connectedComponentsWithStats(
        (written > 0).view(np.uint8), connectivity=8)
    if n < 2:
        return [[] for _ in blocks]
    cx, cy = centers[1:].T
    best = np.full(n - 1, -1, np.int64)
    distance = np.full(n - 1, np.inf)
    middle = np.full(n - 1, np.inf)
    owners = np.full(n, -1, np.int32)
    cores, rects = {}, []
    for i, block in enumerate(blocks):
        rect = np.clip(block.xyxy, 0, [w, h, w, h]).astype(int)
        source = _source_rect(block, rect, w, h)
        rects.append(source)
        l, t, r, b = source
        dx, dy = (r - l) // 4, (b - t) // 4
        core = labels[t + dy:b - dy, l + dx:r - dx]
        # A thin stroke merely touching the next balloon is not a second body.
        occupancy = np.bincount(core.ravel(), minlength=n)
        for label in np.flatnonzero(occupancy >= max(4, core.size / 8)):
            if label:
                cores.setdefault(label, []).append(i)
        x, y, r, b = rect
        hits = np.bincount(labels[y:b, x:r].ravel(), minlength=n)[1:]
        dx = np.maximum(0, np.maximum(x - cx, cx - (r - 1)))
        dy = np.maximum(0, np.maximum(y - cy, cy - (b - 1)))
        d = dx * dx + dy * dy
        mid = (cx - (x + r - 1) / 2) ** 2 + (cy - (y + b - 1) / 2) ** 2
        better = (hits > best) | ((hits == best) & ((d < distance) | ((d == distance) & (mid < middle))))
        owners[1:][better] = i
        best[better], distance[better], middle[better] = hits[better], d[better], mid[better]

    shared = _split_joined(labels, stats, owners, cores, rects)
    result = []
    for i in range(len(blocks)):
        records = shared.get(i, [])
        parts = stats[owners == i, :4]
        if len(parts):
            x, y = parts[:, :2].min(axis=0)
            r, b = (parts[:, :2] + parts[:, 2:]).max(axis=0)
            records.append(pack_mask(owners[labels[y:b, x:r]] == i, x, y))
        result.append(union_masks(records) or [])
    return result
