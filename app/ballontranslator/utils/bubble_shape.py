"""Compact, editable closed cubic paths for detected text flow areas."""

from dataclasses import dataclass, replace
import math
from numbers import Real
from typing import Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, LinearRing, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union
from qtpy.QtCore import QPointF, QRectF
from qtpy.QtGui import QPainterPath, QPainterPathStroker, QPolygonF, QTransform

from .logger import logger as LOGGER


def bubble_path(nodes: Sequence[Sequence[float]], rect: Optional[QRectF] = None) -> QPainterPath:
    """Build the shared cubic path for tracing, wrapping and anchor editing."""
    path = QPainterPath()
    path.moveTo(*nodes[0][:2])
    for previous, node in zip(nodes, (*nodes[1:], nodes[0])):
        path.cubicTo(*previous[4:], *node[2:4], *node[:2])
    path.closeSubpath()
    if rect is not None:
        transform = QTransform()
        transform.translate(rect.left(), rect.top())
        transform.scale(rect.width(), rect.height())
        path = transform.map(path)
    return path


def _sample_bubble_nodes(nodes: np.ndarray) -> np.ndarray:
    """Sample each cubic at 32 intervals for coverage and curve validity checks."""
    t = np.linspace(0, 1, 33)[:, None]
    basis = np.concatenate(((1 - t) ** 3, 3 * (1 - t) ** 2 * t,
                            3 * (1 - t) * t * t, t ** 3), axis=1)
    controls = np.stack((nodes[:, :2], nodes[:, 4:],
                         np.roll(nodes[:, 2:4], -1, axis=0),
                         np.roll(nodes[:, :2], -1, axis=0)), axis=1)
    return basis @ controls


def _split_bubble_nodes(nodes: np.ndarray, index: int, t: float) -> np.ndarray:
    """Split a cubic in a writable node array, preserving its exact geometry."""
    following = (index + 1) % len(nodes)
    a, b = nodes[index], nodes[following]
    points = np.array((a[:2], a[4:], b[2:4], b[:2]))
    first = points[:-1] * (1 - t) + points[1:] * t
    second = first[:-1] * (1 - t) + first[1:] * t
    anchor = second[0] * (1 - t) + second[1] * t
    a[4:], b[2:4] = first[0], first[2]
    return np.insert(nodes, index + 1, np.r_[anchor, second[0], second[1]], axis=0)


@dataclass(frozen=True)
class BubbleShape:
    """Normalized anchors with independent incoming/outgoing Bezier handles.

    Each node is (x, y, in_x, in_y, out_x, out_y); the last joins the first.
    Collapsed handles represent corners. ``frame`` is an unrotated page xywh;
    TextBlock.angle supplies rotation about its center. Layout scales nodes to
    the current logical rectangle, so moving/resizing never retraces the mask.

    >>> shape = BubbleShape((0, 0, 100, 80), ((0, 0, 0, 0, 0, 0),
    ...     (1, 0, 1, 0, 1, 0), (1, 1, 1, 1, 1, 1), (0, 1, 0, 1, 0, 1)))
    >>> shape.translated(10, 20).frame
    (10.0, 20.0, 100.0, 80.0)
    """

    frame: Tuple[float, float, float, float]
    nodes: Tuple[Tuple[float, ...], ...]

    def __post_init__(self) -> None:
        def numbers(values: object, length: int) -> tuple:
            if not isinstance(values, (list, tuple)) or len(values) != length:
                raise ValueError('invalid bubble path coordinates')
            if any(isinstance(v, bool) or not isinstance(v, Real)
                   or not math.isfinite(v) for v in values):
                raise ValueError('bubble path coordinates must be finite numbers')
            return tuple(float(v) for v in values)

        frame = numbers(self.frame, 4)
        if min(frame[2:]) <= 0 or max(abs(v) for v in frame) > 1e7:
            raise ValueError('invalid bubble frame')
        if not isinstance(self.nodes, (list, tuple)) or not 3 <= len(self.nodes) <= 64:
            raise ValueError('a bubble path needs 3 to 64 nodes')
        nodes = tuple(numbers(node, 6) for node in self.nodes)
        if any(abs(v) > 4 for node in nodes for v in node):
            raise ValueError('bubble handles exceed the normalized frame')
        object.__setattr__(self, 'frame', frame)
        object.__setattr__(self, 'nodes', nodes)

    def translated(self, dx: float, dy: float) -> 'BubbleShape':
        x, y, w, h = self.frame
        return replace(self, frame=(x + dx, y + dy, w, h))

    @classmethod
    def rectangle(cls, frame: Tuple[float, float, float, float]) -> 'BubbleShape':
        return cls(frame, tuple((x, y) * 3 for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))))

    def split_segment(self, index: int, t: float) -> 'BubbleShape':
        """Insert an anchor without changing the curve, including its closing segment.

        >>> shape = BubbleShape((0, 0, 10, 10),
        ...     ((0, 0, 0, 0, 0, 0), (1, 0, 1, 0, 1, 0), (0, 1, 0, 1, 0, 1)))
        >>> shape.split_segment(0, .5).nodes[1][:2]
        (0.5, 0.0)
        """
        if len(self.nodes) == 64 or not 0 <= index < len(self.nodes) or not 0 < t < 1:
            raise ValueError('invalid bubble segment split')
        nodes = _split_bubble_nodes(np.array(self.nodes), index, t)
        return replace(self, nodes=tuple(tuple(node) for node in nodes))

    def to_serializable_dict(self) -> dict:
        return {'frame': self.frame, 'nodes': self.nodes}


def load_bubble_shape(value: object) -> Optional[BubbleShape]:
    if value is None or isinstance(value, BubbleShape):
        return value
    try:
        if not isinstance(value, Mapping):
            raise ValueError('expected a bubble path object')
        unknown = set(value) - {'frame', 'nodes'}
        if unknown:
            LOGGER.warning('Ignoring unknown bubble shape fields: %s', sorted(unknown))
        return BubbleShape(value['frame'], value['nodes'])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        LOGGER.warning('Ignoring invalid bubble shape: %s', error)
        return None


def joined_bubble_groups(shapes: Sequence[BubbleShape]) -> list[int]:
    """Label each bubble with the first index of its joined group.

    Bubbles join when one was split between blocks or two meet at a neck: their
    page outlines come within a tenth of the smaller bubble's narrower side, and
    at least three pixels. Rotation is ignored, as dialogue bubbles are near upright.

    >>> shapes = [BubbleShape.rectangle((x, 0, 40, 40)) for x in (0, 42, 200)]
    >>> joined_bubble_groups(shapes)
    [0, 0, 2]
    """
    outlines = [bubble_path(shape.nodes, QRectF(*shape.frame)) for shape in shapes]
    groups = list(range(len(shapes)))

    def root(index: int) -> int:
        while groups[index] != index:
            groups[index] = groups[groups[index]]
            index = groups[index]
        return index

    for first in range(len(shapes)):
        for second in range(first + 1, len(shapes)):
            bounds = outlines[first].boundingRect(), outlines[second].boundingRect()
            gap = max(3., .1 * min(min(rect.width(), rect.height()) for rect in bounds))
            if not bounds[0].adjusted(-gap, -gap, gap, gap).intersects(bounds[1]):
                continue
            stroker = QPainterPathStroker()
            stroker.setWidth(gap * 2)
            if stroker.createStroke(outlines[first]).united(outlines[first]).intersects(outlines[second]):
                low, high = sorted((root(first), root(second)))
                groups[high] = low
    return [root(index) for index in range(len(shapes))]


def _recessed_corners(polygon: np.ndarray, tolerance: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recessed corners: indices, turn sharpness, depth inside the hull; and the outgoing edges."""
    orientation = np.sign(cv2.contourArea(polygon, oriented=True))
    hull = cv2.convexHull(polygon)
    incoming = polygon - np.roll(polygon, 1, axis=0)
    outgoing = np.roll(polygon, -1, axis=0) - polygon
    turns = (incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]) * orientation
    reflex = np.flatnonzero(turns < -tolerance * tolerance * .05)
    lengths = np.linalg.norm(incoming[reflex], axis=1) * np.linalg.norm(outgoing[reflex], axis=1)
    sharpness = -turns[reflex] / np.maximum(lengths, 1e-6)
    depth = np.array([max(0., cv2.pointPolygonTest(hull, tuple(map(float, polygon[i])), True)) for i in reflex])
    return reflex, sharpness, depth, outgoing


def _clean_cut(polygon: np.ndarray, outgoing: np.ndarray, first: int, second: int) -> bool:
    """Whether the chord between two vertices runs inside the polygon, touching only its endpoints."""
    start, end = polygon[first], polygon[second]
    direction = end - start
    edge_indices = np.arange(len(polygon))
    next_indices = (edge_indices + 1) % len(polygon)
    keep = ((edge_indices != first) & (edge_indices != second)
            & (next_indices != first) & (next_indices != second))
    edge_start = polygon[keep]
    edge = outgoing[keep]
    delta = edge_start - start
    denominator = direction[0] * edge[:, 1] - direction[1] * edge[:, 0]
    nonparallel = np.abs(denominator) > 1e-6
    along_cut = (delta[:, 0] * edge[:, 1] - delta[:, 1] * edge[:, 0])[nonparallel] / denominator[nonparallel]
    along_edge = (delta[:, 0] * direction[1] - delta[:, 1] * direction[0])[nonparallel] / denominator[nonparallel]
    if np.any((along_cut >= 0) & (along_cut <= 1) & (along_edge >= 0) & (along_edge <= 1)):
        return False
    return all(cv2.pointPolygonTest(polygon, tuple(map(float, start + direction * t)), False) > 0
               for t in (.2, .5, .8))


_INK_OUTLIER_SHARE = .03  # Native mask noise tolerated across a candidate divider.


def _lettering_cut(polygon: np.ndarray, indices: list[int], points: list[np.ndarray],
                   borders: list[np.ndarray], tolerance: float
                   ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], list[int]]]:
    """Best interior chord separating the source masks, with room for their lettering.

    Sort ink directions once per notch. Counting angles in a half-turn tests all
    candidate lines without rendering a polygon per line. Only the selected
    chord is used to assign paper cells. All geometry is in page pixels.
    """
    if not 4 <= len(polygon) <= 128:
        return None
    reflex, sharpness, depth, outgoing = _recessed_corners(polygon, tolerance)
    if not len(reflex):
        return None
    support = np.zeros(len(polygon))
    support[reflex] = sharpness * depth
    # Include every vertex as well as points on long edges.
    lengths = np.linalg.norm(outgoing, axis=1)
    steps = np.maximum(1, (lengths / max(3., 2 * tolerance)).astype(int))
    edges = np.repeat(np.arange(len(polygon)), steps)
    part = (np.arange(len(edges)) - np.repeat(np.cumsum(steps) - steps, steps)) / steps[edges]
    targets = (polygon[edges] + outgoing[edges] * part[:, None]).astype(np.float32)
    ink_border = np.concatenate([borders[index] for index in indices])
    candidates = []
    for vertex in reflex:
        start = polygon[vertex]
        delta = targets - start
        length = np.linalg.norm(delta, axis=1)
        eligible = ((length > tolerance) & (edges != vertex) & ((edges + 1) % len(polygon) != vertex))
        # The preceding edge's start is adjacent, and the outgoing edge of the
        # next vertex may start at that adjacent vertex.
        eligible &= ~((edges == (vertex + 1) % len(polygon)) & (part == 0))
        angle = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2 * np.pi).astype(float)
        groups = []
        straddled = np.zeros(len(targets), bool)
        for index in indices:
            offset = points[index] - start
            angles = np.sort(np.mod(np.arctan2(offset[:, 1], offset[:, 0]), 2 * np.pi).astype(float))
            doubled = np.r_[angles, angles + 2 * np.pi]
            counts = np.searchsorted(doubled, angle + np.pi) - np.searchsorted(doubled, angle)
            # Up to 3% stray native segmentation cells may sit on the other side.
            eligible &= np.minimum(counts, len(angles) - counts) <= _INK_OUTLIER_SHARE * len(angles)
            groups.append(2 * counts >= len(angles))
            straddled |= (counts > 0) & (counts < len(angles))
        groups = np.array(groups)
        viable = np.flatnonzero(eligible & groups.any(axis=0) & ~groups.all(axis=0))
        if not len(viable):
            continue
        # For a one-sided mask, a closest cell centre must lie on its boundary.
        # Bound the temporary arrays even for very large, irregular text masks.
        dx, dy = (ink_border - start).T
        chunk = max(1, 65536 // len(ink_border))
        for block in range(0, len(viable), chunk):
            ids = viable[block:block + chunk]
            ux, uy = (delta[ids] / length[ids, None]).T[:, :, None]
            along = ux * dx + uy * dy
            normal = ux * dy - uy * dx
            beyond = np.maximum(np.maximum(-along, along - length[ids, None]), 0)
            clearance = np.sqrt(np.min(beyond ** 2 + normal ** 2, axis=1))
            clearance[straddled[ids]] = 0
            for pos, room in zip(ids.tolist(), clearance.tolist()):
                edge = edges[pos]
                neck = min(support[vertex], support[edge]) / length[pos] if part[pos] == 0 else 0.
                candidates.append((room, neck, length[pos], vertex, pos, groups[:, pos]))

    # Validate in preference order, so detailed polygon checks are normally
    # needed only for the roomiest line and for one competing two-notch neck.
    def geometry(candidate: tuple) -> Optional[tuple]:
        _, _, _, vertex, pos, on_left = candidate
        edge, end = edges[pos], targets[pos]
        if part[pos] == 0:
            poly, start_i, end_i = polygon, vertex, edge
        else:
            poly = np.insert(polygon, edge + 1, end, axis=0)
            start_i, end_i = vertex + int(vertex > edge), edge + 1
        if not _clean_cut(poly, np.roll(poly, -1, axis=0) - poly, start_i, end_i):
            return None
        if start_i > end_i:
            first = np.concatenate((poly[start_i:], poly[:end_i + 1]))
            second = poly[end_i:start_i + 1]
        else:
            first = poly[start_i:end_i + 1]
            second = np.concatenate((poly[end_i:], poly[:start_i + 1]))
        # A chord in a concave polygon can hit the outline again beyond an end.
        # Such a chord does not define two global half-planes for later clipping.
        left, right = (first, second) if cv2.contourArea(poly, oriented=True) < 0 else (second, first)
        start = polygon[vertex]
        dx, dy = end - start
        for poly_part, sign in ((left, 1), (right, -1)):
            x, y = (poly_part - start).T
            if np.min(sign * (dx * y - dy * x)) < -1e-4 * candidate[2]:
                return None
        # Resolve samples exactly on the line with the same convention as the
        # native ownership raster. atan2 alone cannot settle these ties.
        for index, side in zip(indices, on_left):
            x, y = (points[index] - start).T
            if np.count_nonzero((dx * y - dy * x >= 0) != side) > _INK_OUTLIER_SHARE * len(x):
                return None
        group = np.array(indices)
        return start, end, left, right, group[on_left].tolist(), group[~on_left].tolist()

    for candidate in sorted(candidates, key=lambda cut: -cut[0]):
        best = geometry(candidate)
        if best is not None:
            break
    else:
        return None
    # Keep the physical neck when it gives the text at least half the best clearance.
    necks = [cut for cut in candidates if cut[1] > 0 and cut[0] >= .5 * candidate[0]]
    for neck in sorted(necks, key=lambda cut: (-cut[1], cut[2])):
        if neck is candidate:
            return best
        shaped = geometry(neck)
        if shaped is not None:
            return shaped
    return best


def bubble_polygon(mask: np.ndarray, page_size: Tuple[int, int]) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """The largest outline of a detector-grid mask in page coordinates.

    Returns the simplified polygon, the full contour and the simplification
    tolerance, or None for an empty mask.

    >>> mask = np.zeros((20, 40), np.uint8)
    >>> mask[5:15, 10:30] = 1
    >>> polygon, _, _ = bubble_polygon(mask, (80, 40))
    >>> len(polygon)
    4
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    scale = np.array(page_size) / np.array(mask.shape[::-1])
    contour = ((max(contours, key=cv2.contourArea).reshape(-1, 2) + .5) * scale).astype(np.float32)
    tolerance = max(1., float(np.ptp(contour, axis=0).min())) * .0075
    return cv2.approxPolyDP(contour, tolerance, True).reshape(-1, 2), contour, tolerance


# A join between bubbles: corners this deep inside the hull (share of the
# bubble's smaller extent), a cut at most this long against either lobe's width
# along it, and at least this share of the area on each side.
NECK_DEPTH, NECK_RATIO, LOBE_AREA = .06, .7, .2


def _split_lobes(polygon: np.ndarray, tolerance: float, size: float) -> list[np.ndarray]:
    if not 4 <= len(polygon) <= 128:
        return [polygon]
    reflex, _, depth, outgoing = _recessed_corners(polygon, tolerance)
    deep = reflex[depth >= NECK_DEPTH * size].tolist()
    area = cv2.contourArea(polygon)
    best = None
    for offset, first in enumerate(deep):
        for second in deep[offset + 1:]:
            cut = (polygon[second] - polygon[first]).astype(np.float64)
            length = float(np.linalg.norm(cut))
            if length <= tolerance or not _clean_cut(polygon, outgoing, first, second):
                continue
            left = polygon[first:second + 1].copy()
            right = np.concatenate((polygon[second:], polygon[:first + 1]))
            if min(cv2.contourArea(left), cv2.contourArea(right)) < LOBE_AREA * area:
                continue
            direction = cut / length
            ratio = length / min(np.ptp(left @ direction), np.ptp(right @ direction))
            if ratio <= NECK_RATIO and (best is None or ratio < best[0]):
                best = ratio, left, right
    if best is None:
        return [polygon]
    return _split_lobes(best[1], tolerance, size) + _split_lobes(best[2], tolerance, size)


def bubble_lobes(mask: np.ndarray, page_size: Tuple[int, int]) -> list[np.ndarray]:
    """Outlines (page coordinates) of the bubbles joined in one detected bubble mask.

    Bubbles drawn into each other are often detected as one, with no line
    between their paper; the outline narrows where they join. A bubble without
    such a neck, tails and the scallops of thought bubbles included, stays one
    outline. Returns an empty list for an empty mask.

    >>> mask = np.zeros((40, 80), np.uint8)
    >>> _ = cv2.ellipse(mask, (20, 20), (20, 18), 0, 0, 360, 1, -1)
    >>> len(bubble_lobes(mask, (80, 40)))
    1
    >>> _ = cv2.ellipse(mask, (58, 20), (20, 18), 0, 0, 360, 1, -1)
    >>> [cv2.pointPolygonTest(lobe, (20., 20.), False) > 0 for lobe in bubble_lobes(mask, (80, 40))]
    [False, True]
    """
    outline = bubble_polygon(mask, page_size)
    if outline is None:
        return []
    polygon, contour, tolerance = outline
    return _split_lobes(polygon, tolerance, float(np.ptp(contour, axis=0).min()))


def partition_bubble(mask: np.ndarray, page_size: Tuple[int, int], anchors: np.ndarray,
                     text_masks: Optional[Sequence[np.ndarray]] = None, *,
                     cuts: Optional[list[list[tuple[np.ndarray, np.ndarray]]]] = None) -> list[np.ndarray]:
    """Divide native bubble paper among intact lettering masks in the page metric.

    Prefer well-separated physical necks, then cuts from one notch, and assign
    indivisible parts by distance to the nearest ink. Without a mask the source
    anchor stands in for that text. Optional cuts are page-space lines pointing
    along each block's boundaries with the kept half-plane on their left.

    >>> mask = np.ones((20, 40), np.uint8)
    >>> cells = partition_bubble(mask, (40, 20), np.array([[10, 10], [30, 10]]))
    >>> bool(np.any(cells[0] & cells[1]))
    False
    """
    if cuts is not None:
        cuts[:] = [[] for _ in anchors]
    if len(anchors) <= 1:
        return [mask.astype(bool)] if len(anchors) else []
    outline = bubble_polygon(mask, page_size)
    if outline is None:
        return [np.zeros_like(mask, dtype=bool) for _ in anchors]
    polygon, contour, tolerance = outline
    scale = np.array(page_size) / np.array(mask.shape[::-1])
    y, x = np.nonzero(mask)
    paper = ((np.column_stack((x, y)) + .5) * scale).astype(np.float32)
    points, borders = [], []
    for index, anchor in enumerate(anchors):
        if text_masks is not None:
            ink = np.uint8(np.logical_and(mask, text_masks[index]))
            if ink.any():
                yy, xx = np.nonzero(ink)
                points.append(((np.column_stack((xx, yy)) + .5) * scale).astype(np.float32))
                edge = ink - cv2.erode(ink, None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                yy, xx = np.nonzero(edge)
                borders.append(((np.column_stack((xx, yy)) + .5) * scale).astype(np.float32))
                continue
        point = np.asarray(anchor, np.float32).reshape(1, 2)
        points.append(point)
        borders.append(point)
    owners = np.empty(len(paper), np.int32)

    def nearest(indices: list[int], area: np.ndarray) -> None:
        # Exact nearest-neighbour search on cell centres. Using the page
        # coordinates directly avoids distorting distances on non-square grids.
        if not len(area):
            return
        groups: list[list[int]] = []
        threshold = max(1., float(np.ptp(contour, axis=0).min())) * .0025
        for i in indices:
            for group in groups:
                a, b = points[i], points[group[0]]
                if np.array_equal(a, b) or (len(a) == len(b) == 1 and np.linalg.norm(a - b) <= threshold):
                    group.append(i)
                    break
            else:
                groups.append([i])
        query = paper[area]
        distance = np.full(len(query), np.inf, np.float32)
        which = np.zeros(len(query), np.int32)
        for number, group in enumerate(groups):
            sites = points[group[0]]
            if len(sites) == 1:
                diff = query - np.mean([points[i][0] for i in group], axis=0)
                d = np.einsum('ij,ij->i', diff, diff)
            else:
                tree = cv2.flann_Index(sites, dict(algorithm=1, trees=1))
                _, d = tree.knnSearch(query, 1, params=dict(checks=-1))
                d = d[:, 0]
            closer = d < distance
            which[closer], distance[closer] = number, d[closer]
        for number, group in enumerate(groups):
            selected = area[which == number]
            if len(group) == 1 or not len(selected):
                owners[selected] = group[0]
                continue
            # Identical sites carry no spatial evidence. Give them separate
            # strips as for coincident box centres in older callers.
            span = paper[selected]
            axis = int(np.argmax(np.ptp(span, axis=0)))
            values = span[:, axis]
            strips = np.minimum(((values - values.min()) / max(np.ptp(values), 1.) * len(group)).astype(int),
                                len(group) - 1)
            owners[selected] = np.asarray(group)[strips]

    def divide(poly: np.ndarray, indices: list[int], area: np.ndarray) -> None:
        if len(indices) == 1:
            owners[area] = indices[0]
            return
        choice = _lettering_cut(poly, indices, points, borders, tolerance)
        if choice is None:
            nearest(indices, area)
            return
        start, end, left, right, first, second = choice
        dx, dy = end - start
        px, py = (paper[area] - start).T
        keep = dx * py - dy * px >= 0
        if cuts is not None:
            for i in first:
                cuts[i].append((start, end))
            for i in second:
                cuts[i].append((end, start))
        divide(left, first, area[keep])
        divide(right, second, area[~keep])

    divide(polygon, list(range(len(anchors))), np.arange(len(paper)))
    cells = []
    for index in range(len(anchors)):
        cell = np.zeros(mask.shape, bool)
        cell[y, x] = owners == index
        cells.append(cell)
    return cells


def _fit_bubble_curve(contour: np.ndarray, tolerance: float) -> Optional[np.ndarray]:
    """Fit and merge cubic arcs within a native-mask error budget.

    >>> contour = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], np.float32)
    >>> 3 <= len(_fit_bubble_curve(contour, 1.)) <= 12
    True
    """
    points = contour.reshape(-1, 2).astype(float)
    low, high = points.min(axis=0), points.max(axis=0)
    points = np.concatenate((points, points[:1]))
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    # Equal arc-length samples avoid weighting pixel staircases more heavily.
    distance = np.linspace(0, lengths[-1], min(256, max(24, len(points))), endpoint=False)
    points = np.column_stack([np.interp(distance, lengths, points[:, axis]) for axis in (0, 1)])
    points = np.concatenate((points, points[:1]))

    def fit(span: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
        t = np.linspace(0, 1, len(span))[:, None]
        start, end = span[0], span[-1]
        first, second = 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2
        residual = span - (1 - t) ** 3 * start - t ** 3 * end
        handles = np.linalg.lstsq(np.column_stack((first, second)), residual, rcond=None)[0]
        # Keep handles inside the body bounds, including clipped page edges.
        handles = np.clip(handles, low, high)
        curve = (1 - t) ** 3 * start + first * handles[0] + second * handles[1] + t ** 3 * end
        errors = np.linalg.norm(curve - span, axis=1)
        split = int(errors.argmax())
        return span, np.array([start, *handles, end]), float(errors[split]), split

    cuts = np.linspace(0, len(points) - 1, 5).astype(int)
    segments = [fit(points[start:end + 1]) for start, end in zip(cuts, cuts[1:])]
    # Leave room to split around the four initial boundaries before merging them.
    while len(segments) < 16:
        worst = max(range(len(segments)), key=lambda index: segments[index][2])
        span, _, error, split = segments[worst]
        if error <= tolerance:
            break
        split = min(max(split, 2), len(span) - 3)
        if split <= 0 or split >= len(span) - 1:
            break
        segments[worst:worst + 1] = [fit(span[:split + 1]), fit(span[split:])]
    if any(segment[2] > tolerance for segment in segments):
        return None
    # Initial quadrant boundaries are arbitrary; merge across the closing join too.
    while len(segments) > 3:
        for index, segment in enumerate(segments):
            following = (index + 1) % len(segments)
            merged = fit(np.concatenate((segment[0], segments[following][0][1:])))
            if merged[2] <= tolerance:
                if following == 0:
                    segments[0] = merged
                    segments.pop()
                else:
                    segments[index:following + 1] = [merged]
                break
        else:
            break
    if len(segments) > 12:
        return None
    nodes = np.array([np.r_[segment[1][0], segments[index - 1][1][2], segment[1][1]]
                      for index, segment in enumerate(segments)])
    outline = _sample_bubble_nodes(nodes)[:, :-1].reshape(-1, 2)
    return nodes if LinearRing(outline).is_simple else None


def _text_mask_path(mask: np.ndarray) -> QPainterPath:
    """Outline full native pixel cells, including thin strokes and isolated pixels.

    >>> path = _text_mask_path(np.array([[1, 0], [0, 1]], np.uint8))
    >>> path.contains(QPointF(.4, .4)), path.contains(QPointF(1., 0.))
    (True, False)
    """
    path = QPainterPath()
    x, y, width, height = cv2.boundingRect(mask)
    if not width or not height:
        return path
    # Contouring pixel centers would lose half a pixel and erase one-pixel strokes.
    cells = np.zeros((height * 2 + 1, width * 2 + 1), np.uint8)
    cells[1::2, 1::2] = mask[y:y + height, x:x + width]
    cells = cv2.dilate(cells, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(cells, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        points = contour.reshape(-1, 2) / 2 + [x - .5, y - .5]
        path.addPolygon(QPolygonF([QPointF(*point) for point in points]))
        path.closeSubpath()
    return path


def _expand_curve_sides(nodes: np.ndarray, source: QPainterPath, samples: np.ndarray) -> np.ndarray:
    """Move existing arcs outside the text contour, adding at most four supports.

    >>> nodes = np.tile([[0., 0.], [10., 0.], [10., 10.], [0., 10.]], (1, 3))
    >>> samples = np.stack([np.linspace(a[:2], b[:2], 33)
    ...     for a, b in zip(nodes, np.roll(nodes, -1, axis=0))])
    >>> source = QPainterPath(); source.addRect(QRectF(-2, 2, 14, 6))
    >>> len(_expand_curve_sides(nodes, source, samples))
    4
    """
    curve = samples[:, :-1].reshape(-1, 2)
    area = np.sum(curve[:, 0] * np.roll(curve[:, 1], -1)
                  - curve[:, 1] * np.roll(curve[:, 0], -1))
    orientation = 1 if area >= 0 else -1
    # Dense polygon fallbacks already have enough anchors; respect the saved limit.
    steps = 32 if len(nodes) <= 60 else 1
    points = curve if steps == 32 else nodes[:, :2]
    extent = np.maximum(np.ptp(points, axis=0), 1e-9)
    scores = (points / extent) @ np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]).T
    first = int(scores[:, 0].argmax())
    order = (first + orientation * np.arange(len(points))) % len(points)
    supports, cursor = [first], 1
    # Ordered supports also handle a sharp vertex shared by two corner directions.
    for corner in range(1, 4):
        stop = len(points) - (3 - corner)
        cursor += int(scores[order[cursor:stop], corner].argmax())
        supports.append(int(order[cursor]))
        cursor += 1
    parameters = np.array(supports) / steps
    nodes = nodes.copy()
    landmarks, ends = {}, {}
    for corner in np.argsort(parameters)[::-1]:
        index = int(parameters[corner])
        fraction = parameters[corner] - index
        if fraction:
            nodes = _split_bubble_nodes(nodes, index, fraction / ends.get(index, 1.))
            ends[index] = fraction
            landmarks = {key: value + int(value > index) for key, value in landmarks.items()}
            landmarks[int(corner)] = index + 1
        else:
            landmarks[int(corner)] = index

    normals = np.empty((len(nodes), 2))
    for side in range(4):
        start, end = landmarks[side], landmarks[(side + 1) % 4]
        if orientation < 0:
            start, end = end, start
        indices = np.arange(start, end + (len(nodes) if end < start else 0)) % len(nodes)
        fraction = (np.arange(len(indices)) + .5) / len(indices)
        if orientation < 0:
            fraction = 1 - fraction
        angle = (side - 1.5 + fraction) * math.pi / 2
        normals[indices] = np.column_stack((np.cos(angle), np.sin(angle)))
    # Supporting lines follow the mask contour, not the empty corners of its box.
    foreground = np.array([(point.x(), point.y()) for point in source.toFillPolygon()])
    limits = (foreground @ normals.T).max(axis=0) + .15
    # Independent projections can reverse nearby supports at a narrow notch.
    # Radial placement keeps the existing anchors in order around the text.
    center = foreground.mean(axis=0)
    for index in range(len(nodes)):
        # Ordered normals are nonparallel; avoid LAPACK's worker-stack overflow.
        (a, b), (c, d) = normals[[index - 1, index]]
        u, v = limits[[index - 1, index]]
        corner = np.array([u * d - b * v, a * v - u * c]) / (a * d - b * c)
        ray = corner - center
        distance = max(1., np.dot(nodes[index, :2] - center, ray) / np.dot(ray, ray))
        anchor = center + distance * ray
        nodes[index] += np.tile(anchor - nodes[index, :2], 3)
    # Reorient smooth handles after moving a support, avoiding hooked shoulders.
    anchors = nodes[:, :2]
    incoming = anchors - np.roll(anchors, 1, axis=0)
    outgoing = np.roll(anchors, -1, axis=0) - anchors
    tangent = (incoming / np.maximum(np.linalg.norm(incoming, axis=1)[:, None], 1e-12)
               + outgoing / np.maximum(np.linalg.norm(outgoing, axis=1)[:, None], 1e-12))
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    lengths = np.linalg.norm(nodes[:, 2:].reshape(-1, 2, 2) - anchors[:, None], axis=2)
    smooth = np.all(lengths > 1e-7, axis=1)
    nodes[smooth, 2:4] = anchors[smooth] - tangent[smooth] * lengths[smooth, :1]
    nodes[smooth, 4:] = anchors[smooth] + tangent[smooth] * lengths[smooth, 1:]
    # Keep arcs in separate angular sectors, advancing along their chords.
    # Their controls also stay outside the supporting lines to enclose the text.
    for index, normal in enumerate(normals):
        following = (index + 1) % len(nodes)
        first, last = nodes[[index, following], :2] - center
        sector = orientation * np.array([[-first[1], first[0]], [last[1], -last[0]]])
        for current, handle, other in ((index, slice(4, 6), following),
                                       (following, slice(2, 4), index)):
            anchor = nodes[current, :2]
            vector = nodes[current, handle] - anchor
            chord = nodes[other, :2] - anchor
            advance = np.dot(chord, vector)
            cap = min(1., max(0., advance / max(np.dot(vector, vector), 1e-12)))
            if advance > 0:
                cap = min(cap, .5 * np.dot(chord, chord) / advance)
            for inward in sector:
                direction = np.dot(vector, inward)
                if direction < 0:
                    cap = min(cap, np.dot(anchor - center, inward) / -direction)
            direction = np.dot(vector, normal)
            if direction < 0:
                cap = min(cap, (np.dot(anchor, normal) - limits[index]) / -direction)
            nodes[current, handle] = anchor + vector * max(0., cap)
    return nodes


def _cover_text_region(nodes: np.ndarray, required: QPainterPath) -> np.ndarray:
    """Expand one fitted path without refitting or changing its winding order.

    Adjust handle lengths along their tangents before moving neighboring anchors.
    Difficult concavities use the same arcs with at most four additional anchors.

    >>> nodes = np.tile([[0., 0.], [10., 0.], [10., 10.], [0., 10.]], (1, 3))
    >>> required = QPainterPath(); required.addRect(QRectF(2, 2, 10, 6))
    >>> len(_cover_text_region(nodes, required))
    4
    """
    nodes = np.asarray(nodes, dtype=float)
    path = bubble_path(nodes)
    if required.subtracted(path).isEmpty():
        return nodes
    stroker = QPainterPathStroker()
    stroker.setWidth(.1)
    padded = required.united(stroker.createStroke(required))

    def convexity(curve: np.ndarray) -> float:
        points = curve[:, :-1].reshape(-1, 2)
        if not LinearRing(points).is_simple:
            return -math.inf
        points = points.astype(np.float32)
        return cv2.contourArea(points) / max(cv2.contourArea(cv2.convexHull(points)), 1e-12)

    original = nodes
    original_samples = _sample_bubble_nodes(original)
    minimum_convexity = max(0., convexity(original_samples) - .01)
    bounds = path.boundingRect()
    low = np.array([bounds.left(), bounds.top()])
    high = np.array([bounds.right(), bounds.bottom()])
    rect = required.boundingRect()
    target_low = np.minimum(low, [rect.left() - .15, rect.top() - .15])
    target_high = np.maximum(high, [rect.right() + .15, rect.bottom() + .15])
    # First extend missing extents without folding a short arc across distant text.
    nodes = ((nodes.reshape(-1, 2) - low) * (target_high - target_low)
             / (high - low) + target_low).reshape(-1, 6)
    for _ in range(8):
        path = bubble_path(nodes)
        missing = padded.subtracted(path)
        if missing.isEmpty():
            break
        # Keep components separate: fill-polygon bridges run through empty space.
        polygons = [np.array([(point.x(), point.y()) for point in polygon])
                    for polygon in missing.toSubpathPolygons()]
        targets = np.concatenate([np.concatenate((p, (p + np.roll(p, 1, axis=0)) / 2))
                                  for p in polygons])
        targets = np.array([point for point in targets if not path.contains(QPointF(*point))])
        if not len(targets):
            break
        curve = _sample_bubble_nodes(nodes)
        starts = curve[:, :-1].reshape(-1, 2)
        edges = (curve[:, 1:] - curve[:, :-1]).reshape(-1, 2)
        projection = np.clip(np.sum((targets[:, None] - starts) * edges, axis=-1)
                             / np.maximum(np.sum(edges * edges, axis=-1), 1e-12), 0, 1)
        nearest = starts + projection[:, :, None] * edges
        distances = np.sum((targets[:, None] - nearest) ** 2, axis=-1)
        segments = distances.argmin(axis=1)
        worst = int(np.argmax(distances[np.arange(len(targets)), segments]))
        index = int(segments[worst])
        segment, fraction = divmod(index, 32)
        u = (fraction + projection[worst, index]) / 32
        delta = targets[worst] - nearest[worst, index]
        distance = np.linalg.norm(delta)
        if distance < 1e-7:
            break
        # The small native-pixel margin survives saved-frame and handle rounding.
        delta *= 1 + .1 / distance
        following = (segment + 1) % len(nodes)
        handles = np.array([nodes[segment, 4:] - nodes[segment, :2],
                            nodes[following, 2:4] - nodes[following, :2]])
        lengths = np.linalg.norm(handles, axis=1)
        directions = handles / np.maximum(lengths[:, None], 1e-12)
        coefficients = np.array([3 * (1 - u) ** 2 * u, 3 * (1 - u) * u * u])
        matrix = (directions * coefficients[:, None]).T
        extension = np.linalg.lstsq(matrix, delta, rcond=None)[0]
        chord = nodes[following, :2] - nodes[segment, :2]
        maximum = np.array([np.dot(chord, directions[0]), np.dot(-chord, directions[1])])
        extension = np.clip(extension, 0, np.maximum(0, maximum - lengths))
        nodes[segment, 4:] += directions[0] * extension[0]
        nodes[following, 2:4] += directions[1] * extension[1]
        delta -= matrix @ extension
        # Translate an anchor and both handles together to keep smooth joins smooth.
        weights = np.array([(1 - u) ** 2 * (1 + 2 * u), u * u * (3 - 2 * u)])
        offsets = weights[:, None] * delta / np.sum(weights * weights)
        nodes[segment] += np.tile(offsets[0], 3)
        nodes[following] += np.tile(offsets[1], 3)
    # Moving an angular fit's handles too far can create new inward dents.
    if (required.subtracted(bubble_path(nodes)).isEmpty()
            and convexity(_sample_bubble_nodes(nodes)) >= minimum_convexity):
        return nodes
    return _expand_curve_sides(original, required, original_samples)


def _cubic_section(control: np.ndarray, start: float, end: float) -> np.ndarray:
    """The four controls of a cubic over a parameter interval, without flattening it."""
    a, b, c, d = control

    def point(t: float) -> np.ndarray:
        s = 1 - t
        return s**3 * a + 3*s*s*t * b + 3*s*t*t * c + t**3 * d

    def tangent(t: float) -> np.ndarray:
        return (1-t)**2 * (b-a) + 2*t*(1-t) * (c-b) + t*t * (d-c)

    p, q = point(start), point(end)
    return np.array([p, p + (end-start)*tangent(start), q - (end-start)*tangent(end), q])


def _nodes_from_arcs(arcs: list[np.ndarray]) -> np.ndarray:
    return np.array([np.r_[arc[0], arcs[i-1][2], arc[1]] for i, arc in enumerate(arcs)])


def _clip_cut(nodes: np.ndarray, origin: np.ndarray, normal: np.ndarray,
              source: Optional[np.ndarray], offset: np.ndarray) -> np.ndarray:
    """Keep the cubic intervals on the given side, joining gaps along the straight cut."""
    side = ((nodes.reshape(-1, 2) - origin) @ normal).reshape(-1, 3)
    if side.min() >= -1e-9:
        return nodes
    arcs = []
    for i, node in enumerate(nodes):
        j = (i + 1) % len(nodes)
        a, b, c, d = side[i, 0], side[i, 2], side[j, 1], side[j, 0]
        control = np.array([node[:2], node[4:], nodes[j, 2:4], nodes[j, :2]])
        if min(a, b, c, d) >= -1e-9:
            arcs.append(control)
        elif max(a, b, c, d) > 0:
            coeff = [d-3*c+3*b-a, 3*(c-2*b+a), 3*(b-a), a]
            ts = [0., *sorted(r.real for r in np.roots(coeff) if abs(r.imag) < 1e-9 and 0 < r.real < 1), 1.]
            for p, q in zip(ts, ts[1:]):
                if q-p > 1e-9 and np.polyval(coeff, (p+q)/2) > 0:
                    arcs.append(_cubic_section(control, p, q))
    joined = []
    gaps = 0
    for i, arc in enumerate(arcs):
        p, q = arcs[i-1][-1], arc[0]
        if np.linalg.norm(q-p) > 1e-7:
            joined.append(np.array([p, p, q, q]))
            gaps += 1
        joined.append(arc)
    # A small curved cap plus its chord is a valid area but has only two
    # anchors. Subdividing an arc meets the storage minimum without changing it.
    if len(joined) == 2:
        i = int(np.argmax([np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in joined]))
        arc = joined[i]
        joined[i:i+1] = [_cubic_section(arc, 0., .5), _cubic_section(arc, .5, 1.)]
    result = _nodes_from_arcs(joined)
    if len(result) < 3 or (gaps <= 1 and len(result) <= 64):
        return result
    poly = Polygon(_sample_bubble_nodes(result)[:, :-1].reshape(-1, 2))
    if poly.is_valid and len(result) <= 64:
        return result
    # A straight cut through a concavity can leave two disconnected pieces.
    # A single editable contour must not bridge them along the divider.
    part = _flow_component(poly.buffer(0), source, offset)
    if part is None:
        return np.empty((0, 6))
    tolerance = .12
    vertices = np.array(part.exterior.coords)[:-1]
    while len(vertices) > 64:
        vertices = np.asarray(part.simplify(tolerance).exterior.coords)[:-1]
        tolerance *= 2
    return np.tile(vertices, (1, 3))


def _flow_component(geometry, source: Optional[np.ndarray], offset: np.ndarray) -> Optional[Polygon]:
    """A saved path has one exterior. If clipping splits it, keep the part holding the text."""
    if geometry.is_empty:
        return None
    if geometry.geom_type == 'Polygon':
        return geometry
    pieces = [g for g in getattr(geometry, 'geoms', ()) if g.geom_type == 'Polygon']
    if not pieces:
        return None

    def rank(poly: Polygon) -> tuple[int, float]:
        if source is None:
            return 0, poly.area
        points = np.asarray(poly.exterior.coords) + offset
        drawn = np.zeros_like(source, dtype=np.uint8)
        cv2.fillPoly(drawn, [np.rint(points * 16).astype(np.int32)], 1, shift=4)
        return np.count_nonzero(drawn & source), poly.area

    return max(pieces, key=rank)


def _clip_neighbor(nodes: np.ndarray, cell: np.ndarray, neighbors: np.ndarray, offset: np.ndarray,
                   source: Optional[np.ndarray]) -> np.ndarray:
    """Subtract occupied native cells, keeping untouched curves and a short editable boundary."""
    sampled = _sample_bubble_nodes(nodes)[:, :-1].reshape(-1, 2)
    # Construct square cells only near this fit. A run of consecutive foreground
    # pixels in a scanline is a rectangle with half-pixel edges in contour space.
    h, w = neighbors.shape
    lo = np.maximum(0, np.floor(nodes.reshape(-1, 2).min(axis=0) + offset - .5).astype(int))
    hi = np.minimum((w, h), np.ceil(nodes.reshape(-1, 2).max(axis=0) + offset + .5).astype(int) + 1)
    if np.any(hi <= lo):
        return nodes
    crop = neighbors[lo[1]:hi[1], lo[0]:hi[0]]
    if not crop.size or not crop.any():
        return nodes
    y, x = np.nonzero(np.diff(np.pad(crop, ((0, 0), (1, 1))), axis=1))
    x = x + lo[0] - offset[0] - .5
    y = y + lo[1] - offset[1] - .5
    obstacle = unary_union([box(l, t, r, t+1) for l, r, t in zip(x[::2], x[1::2], y[::2])])
    raw = Polygon(sampled)
    body = raw if raw.is_valid else raw.buffer(0)
    if body.intersection(obstacle).area < 1e-9:
        return nodes

    # Paper/lobe masks often meet along a straight edge quantized into pixel
    # steps. Use a single supporting line only if it excludes every neighbor
    # square and retains the owner's centers to within one grid cell.
    touching = neighbors & (cv2.dilate(cell.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0)
    border = np.column_stack(np.nonzero(touching)[::-1]).astype(np.float32)
    if len(border) >= 3:
        dx, dy, _, _ = cv2.fitLine(border, cv2.DIST_L2, 0, .01, .01).ravel()
        normal = np.array([-dy, dx], dtype=float)
        mine = np.column_stack(np.nonzero(cell)[::-1]) @ normal
        other = np.column_stack(np.nonzero(neighbors)[::-1]) @ normal
        if mine.mean() < other.mean():
            normal, mine, other = -normal, -mine, -other
        edge = other.max() + .5 * np.abs(normal).sum()
        if np.ptp(border @ normal) <= 1.5 and mine.min() >= edge - 1.5:
            return _clip_cut(nodes, (edge + .002) * normal - offset, normal, source, offset)

    # Compact zigzags of a raster diagonal without cutting across an occupied
    # cell. The guard also covers the small difference between a cubic and its
    # sampled chords, and serialization rounding.
    index = {tuple(p): i for i, p in enumerate(sampled)}
    for tol in (.12, .8, 1.6, 3.2, 6.4):
        fence = obstacle.simplify(tol).buffer(tol + .015, join_style=2)
        if not fence.covers(obstacle):
            fence = fence.union(obstacle)
        part = _flow_component(body.difference(fence), source, offset)
        if part is None:
            break
        # A neighboring island cannot be encoded as a hole in BubbleShape.
        # Open a narrow slit to its nearest exterior instead of filling it back in.
        for hole in list(part.interiors):
            a, b = nearest_points(hole, part.exterior)
            part = _flow_component(part.difference(LineString([a, b]).buffer(.025)), source, offset)
            if part is None:
                break
        if part is None or part.interiors:
            continue
        coords = np.array(orient(part, sign=1 if raw.exterior.is_ccw else -1).exterior.coords)[:-1]
        # Start where a sampled cubic starts or where the clipping boundary
        # starts. Recover contiguous pieces of the original cubics exactly.
        ids = [index.get(tuple(p), -1) for p in coords]
        start = next((i for i, v in enumerate(ids) if v < 0 or v % 32 == 0), 0)
        coords = np.roll(coords, -start, axis=0)
        ids = ids[start:] + ids[:start]
        arcs = []
        i = 0
        while i < len(ids):
            j, first = i, ids[i]
            if first >= 0:
                while j < len(ids) and (first % 32) + j-i < 32 and ids[(j+1) % len(ids)] == (first+j-i+1) % len(sampled):
                    j += 1
            if j == i:
                p, q = coords[i], coords[(i+1) % len(ids)]
                arcs.append(np.array([p, p, q, q]))
                j += 1
            else:
                a, b = nodes[first//32], nodes[(first//32+1) % len(nodes)]
                arcs.append(_cubic_section(np.array([a[:2], a[4:], b[2:4], b[:2]]),
                                           first % 32 / 32, (first % 32 + j-i) / 32))
            i = j
        if 3 <= len(arcs) <= 64:
            result = _nodes_from_arcs(arcs)
            poly = Polygon(_sample_bubble_nodes(result)[:, :-1].reshape(-1, 2))
            if poly.is_valid and poly.intersection(obstacle).area < 1e-9:
                return result
        # At the node limit an inscribed polygon can be stored more compactly.
        simple = part.simplify(tol)
        vertices = np.array(simple.exterior.coords)[:-1]
        if 3 <= len(vertices) <= 64 and simple.intersection(obstacle).area < 1e-9:
            return np.tile(vertices, (1, 3))
    return np.empty((0, 6))


def trace_bubble(mask: np.ndarray, page_size: Tuple[int, int], angle: float = 0,
                 text_mask: Optional[np.ndarray] = None, *, neighbor_mask: Optional[np.ndarray] = None,
                 cuts: Sequence[Tuple[np.ndarray, np.ndarray]] = ()) -> Optional[BubbleShape]:
    """Approximate the usable bubble body with a few editable cubic segments.

    Narrow tails/spikes do not guide typesetting. Prefer rectangles/ellipses,
    then fit short cubic chains for clipped, joined or otherwise irregular bodies.
    Then adjust that fit to cover the optional text mask on the same native grid.
    A shared region keeps the left side of each directed cut in page coordinates
    and excludes neighbor cells on the native grid before applying the block angle.

    >>> mask = np.zeros((40, 60), np.uint8)
    >>> mask[5:35, 10:50] = 1
    >>> len(trace_bubble(mask, (600, 400)).nodes)
    4
    """
    scale = np.array(page_size) / np.array(mask.shape[::-1])
    source = None
    if text_mask is not None:
        source = np.asarray(text_mask, dtype=np.uint8)
        if source.shape != mask.shape:
            raise ValueError('text mask must match the bubble mask grid')
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    moments = cv2.moments(source, binaryImage=True) if source is not None and len(contours) > 1 else None
    if moments is None or not moments['m00']:
        contour = max(contours, key=cv2.contourArea)
    else:
        # Segmentation can have disconnected lobes; keep the one owning this text.
        point = (moments['m10'] / moments['m00'], moments['m01'] / moments['m00'])
        contour = max(contours, key=lambda candidate: cv2.pointPolygonTest(candidate, point, True))
    contour_area = cv2.contourArea(contour)
    if contour_area < 4:
        return None

    x, y, width, height = cv2.boundingRect(contour)
    contour = contour - np.array([x, y])
    original = np.zeros((height, width), np.uint8)
    cv2.fillPoly(original, [contour], 1)
    radius = max(1, round(min(width, height) * .06))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    body = cv2.morphologyEx(original, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_REPLICATE)
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # Opening must not discard useful lobes connected by a thin neck.
    if len(contours) == 1:
        opened = contours[0]
        opened_area = cv2.contourArea(opened)
        if opened_area >= contour_area * .8:
            contour = opened
            contour_area = opened_area

    original_area = np.count_nonzero(original)
    candidate = np.zeros_like(original)

    def usable_primitive() -> bool:
        overlap = np.count_nonzero(candidate & original)
        # Small boundary errors are harmless inside the layout's ink-band inset.
        return (overlap >= np.count_nonzero(candidate) * .96
                and overlap >= original_area * .84)

    rectangle = cv2.minAreaRect(contour)
    corners = cv2.boxPoints(rectangle)
    limit = np.array([width, height]) - .5
    cv2.fillPoly(candidate, [np.rint(corners).astype(np.int32)], 1)
    if (contour_area / max(np.prod(rectangle[1]), 1) >= .9
            and np.all(corners >= -.5) and np.all(corners <= limit) and usable_primitive()):
        nodes = np.tile(corners, (1, 3))
    else:
        nodes = None
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            center, axes, rotation = ellipse
            rad = math.radians(rotation)
            for shrink in (1., .97, .94):
                fitted_axes = tuple(np.array(axes) * shrink)
                a, b = np.array(fitted_axes) / 2
                extent = np.array([math.hypot(a * math.cos(rad), b * math.sin(rad)),
                                   math.hypot(a * math.sin(rad), b * math.cos(rad))])
                # A clipped ellipse must stay clipped rather than grow off the page.
                if np.any(np.array(center) - extent < -.5) or np.any(np.array(center) + extent > limit):
                    continue
                candidate.fill(0)
                cv2.ellipse(candidate, (center, fitted_axes, rotation), 1, -1)
                if not usable_primitive():
                    continue
                k = .5522847498307936
                nodes = np.array([[1, 0, 1, -k, 1, k], [0, 1, k, 1, -k, 1],
                                  [-1, 0, -1, k, -1, -k], [0, -1, -k, -1, k, -1]], float)
                points = nodes.reshape(-1, 2) * (np.array(fitted_axes) / 2)
                points = points @ np.array([[math.cos(rad), math.sin(rad)], [-math.sin(rad), math.cos(rad)]])
                nodes = (points + center).reshape(-1, 6)
                break
        if nodes is None:
            tolerance = max(.8, min(width, height) * .035)
            nodes = _fit_bubble_curve(contour, tolerance)
            if nodes is None:
                # Intricate concavities still need corners when bounded cubics cannot fit.
                epsilon = tolerance
                anchors = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
                while len(anchors) > 64:
                    epsilon *= 1.5
                    anchors = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
                if len(anchors) < 3:
                    return None
                nodes = np.tile(anchors, (1, 3))

    if source is not None:
        required = _text_mask_path(source)
        required.translate(-x, -y)
        nodes = _cover_text_region(nodes, required)
    offset = np.array([x, y])
    for start, end in cuts:
        start, end = np.asarray(start)/scale - offset - .5, np.asarray(end)/scale - offset - .5
        dx, dy = end-start
        normal = np.array([-dy, dx]) / max(math.hypot(dx, dy), 1e-12)
        nodes = _clip_cut(nodes, start, normal, source, offset)
        if len(nodes) < 3:
            return None
    if neighbor_mask is not None:
        if neighbor_mask.shape != mask.shape:
            raise ValueError('neighbor mask must match the bubble mask grid')
        nodes = _clip_neighbor(nodes, mask, neighbor_mask.astype(bool, copy=False), offset, source)
    if not 3 <= len(nodes) <= 64:
        return None
    points = nodes.reshape(-1, 2).astype(float)
    points = (points + [x + .5, y + .5]) * scale
    rad = math.radians(angle)
    rotation = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    points = points @ rotation  # deskew before choosing the text frame
    low, high = points.min(axis=0), points.max(axis=0)
    extent = high - low
    if min(extent) <= 0:
        return None
    center = ((low + high) / 2) @ rotation.T
    frame = tuple(np.round(np.r_[center - extent / 2, extent], 3))
    nodes = np.round(((points - low) / extent).reshape(-1, 6), 5)
    return BubbleShape(frame, tuple(tuple(node) for node in nodes))
