"""Resolve hand selections on the source image, never on the painted canvas."""
from copy import copy, deepcopy
from dataclasses import dataclass
from weakref import ref

import numpy as np

from ballontranslator.modules.ocr import vertical_text
from ballontranslator.modules.textdetector.hand_drawn import (
    covered_blocks, has_multiple, is_blank, match_block, measure_block,
)
from ballontranslator.utils.config import pcfg


def _regions(image, blocks):
    # A single passage can consist of several detector fragments. Use exactly
    # the page OCR's reading order before matching a drawn rectangle.
    reflow = not pcfg.module.keep_exist_textlines
    return [vertical_text.output_block(image, group, layout, reflow) if layout else group[0]
            for group, layout in vertical_text.regions(image, blocks, reflow)]


@dataclass
class DetectionPage:
    """One page of pristine CPU results. A reload invalidates even the same filename."""

    identity: object
    key: str
    image: ref
    settings: tuple
    blocks: list
    mask: np.ndarray

    @classmethod
    def detect(cls, project, detector, settings):
        image = project.img_array
        mask, blocks = detector.detect(image, project)
        return cls(project.load_identity, project.current_img, ref(image), settings,
                   _regions(image, blocks), mask)

    def needs_detector(self, run):
        # A cached page can still have a miss. If the model was unloaded
        # meanwhile, use normal cancellable preparation for the ROI retry.
        if not self.current(run.project, run.detect_settings):
            return True
        others = _others(run)
        for i, rect in run.detection_regions.items():
            if i in run.blank:
                continue
            found, multiple = _match(rect, self.blocks, others, run.covered_originals.get(i),
                                     redraw=run.mode == 2 and i in run.hand_regions)
            if found is None and not multiple:
                return True
        return False

    def current(self, project, settings):
        return (self.identity is project.load_identity and self.key == project.current_img
                and self.image() is project.img_array and self.settings == settings)


def _share_source_size(block, page, existing):
    """Apply the detector's dialogue median before grouping rendered sizes.

    The local detector only saw a crop. Its own median can differ by just a
    fraction of a pixel, enough to put this block in a separate sizing group.
    Never copy edited display sizes, or rescale a caption with measured strokes.
    """
    if block.label != 'text' or block.uses_stroke_mask:
        return
    size = block._detected_font_size
    # Older pages may only have the saved measurements. Do not double-count
    # a region represented by both the current detection and the saved page.
    for peers in (page, existing):
        eligible = [b for b in peers if b.label == 'text' and b._detected_font_size > 0
                    and abs(b.angle) <= 8 and not b.uses_stroke_mask]
        same = [b for b in eligible if bool(b.bubble_layout) == bool(block.bubble_layout)]
        if same or eligible:
            median = float(np.median([b._detected_font_size for b in same or eligible]))
            if size <= 0 or abs(block.angle) > 8 or .8 * median <= size <= 1.25 * median:
                block.font_size = block._detected_font_size = median
            return


def _coincides(a, b):
    """High overlap in *both* directions distinguishes a redraw from a neighbour."""
    x, y, u, v = a
    l, t, r, d = b
    overlap = max(0, min(u, r) - max(x, l)) * max(0, min(v, d) - max(y, t))
    return overlap > 0 and overlap >= .70 * max((u - x) * (v - y), (r - l) * (d - t))


def _redrawn(rect, target, other):
    # An existing item may cover the full bubble, while the user drew only
    # over the original lettering. Still require agreement with that target.
    return (_coincides(rect, other.xyxy) or _coincides(target.xyxy, other.xyxy)
            or (_coincides(rect, target.xyxy) and match_block(other.xyxy, [target]) is target))


def redrawn_originals(run):
    """Only a successful new selection can take ownership of one kept region."""
    if run.mode != 2 or not run.hand_regions:
        return {}
    kept = {i: b for i, b in enumerate(run.page)
            if b.keep_original and i not in run.indices and i not in run.skipped}
    result = {}
    for i in run.indices:
        rect = run.hand_regions.get(i)
        if rect is None:
            continue
        if i in run.covered_originals:
            # A hand rectangle can include both dialogue and preserved artwork.
            # Only the source actually chosen for OCR can be replaced.
            sources = run.covered_originals[i]
            matches = [j for j, other in kept.items()
                       if any(other is source for source in sources) and _coincides(run.page[i].xyxy, other.xyxy)]
        else:
            matches = [j for j, other in kept.items() if _redrawn(rect, run.page[i], other)]
        if not matches:
            continue
        j = matches[0]
        # Never discard an edited translation or silently merge multiple drawings.
        if len(matches) != 1 or j in result.values() or kept[j].translation or kept[j].rich_text:
            raise ValueError('重画范围内有多个文字框或已有译文，请直接选中要翻译的原框。')
        result[i] = j
    return result


def _match(rect, candidates, others, originals, *, redraw: bool = False):
    """Resolve one source for the cache, page detector and local retry alike."""
    if originals:
        # The saved source, unlike a new hand frame, has detector geometry.
        # A wide margin on a thin title is harmless. Prefer independent dialogue
        # if it was also drawn over, and never guess between several sources.
        inside = list(covered_blocks(rect, candidates))
        body = [b for b in inside if not any(_coincides(b.xyxy, old.xyxy) for old in originals)]
        choices = body or inside
        if len(choices) != 1 or (not body and len(originals) != 1):
            return None, bool(choices)
        if body and any(next(covered_blocks(old.xyxy, body), None) is not None
                        or next(covered_blocks(body[0].xyxy, [old]), None) is not None for old in originals):
            # A fragment of the saved source or a merged detection is not
            # independent dialogue. A broad crop would put text over text.
            return None, True
        return choices[0], False

    # Ordinary manual selections retain the detector's size and neighbour checks.
    inside = list(covered_blocks(rect, candidates))
    if redraw and len(inside) == 1:
        # A single enclosed line can already be tagged by a partial OCR or
        # translation. Padding the new drawing must not hide that only target.
        x, y, u, v = rect
        l, t, r, b = inside[0].xyxy
        if x <= l and y <= t and u >= r and v >= b and match_block(rect, inside) is not None:
            return inside[0], False

    result = []
    for candidate in inside:
        if any((str(b.translation or '').strip() or b.get_text().strip())
               and match_block(b.xyxy, [candidate]) is candidate
               and not (_coincides(rect, candidate.xyxy) or _coincides(rect, b.xyxy))
               for b in others):
            continue
        result.append(candidate)
    found = match_block(rect, result)
    return found, found is None and has_multiple(rect, result)


def _others(run):
    # All decisions in a multi-selection use the original, unmodified scene.
    return [b for i, b in enumerate(run.page) if i not in run.drawn]


def _local(image: np.ndarray, rect, detector, others, originals, *, nearby=None, redraw: bool = False):
    """One relaxed ROI pass using the loaded weights and private thresholds."""
    x, y, u, v = rect
    pad = max(16, round(max(u - x, v - y) * .35))
    left, top = max(0, x - pad), max(0, y - pad)
    crop = image[top:v + pad, left:u + pad]
    if not crop.size:
        return None, None
    local = copy(detector)
    local.params = deepcopy(detector.params)
    local.updateParam('text threshold', min(.12, local.get_param_value('text threshold')))
    mask, candidates = local.detect(crop.copy())
    regions = _regions(crop, candidates)
    for block in regions:
        block.adjust_pos(left, top)
        if len(block.lines):
            block.lines = (np.asarray(block.lines) + [left, top]).tolist()
    match, _ = _match(rect, regions, others, originals, redraw=redraw)
    if match is None:
        return None, None
    full = np.zeros(image.shape[:2], np.uint8)
    full[top:top + len(crop), left:left + crop.shape[1]] = mask
    if nearby is not None:
        nearby.extend(regions)
    return match, full


def prepare(run, candidates, mask, detector=None, *, grouped=False):
    """Keep one editable item per selection. Never modify cached geometry."""
    image = run.project.img_array
    page = candidates if grouped else _regions(image, candidates)
    others = _others(run)
    for i, rect in run.detection_regions.items():
        if run.stop_event is not None and run.stop_event.is_set():
            return
        block = run.page[i]
        if i in run.blank or (run.mode != -1 and is_blank(image, rect)):
            block.text = []
            run.blank.add(i)
            continue
        originals = run.covered_originals.get(i)
        if originals and any(old is selected for old in originals for selected in run.blocks):
            raise ValueError('原保留框和重画框已同时选中，请只选一个。')
        redraw = run.mode == 2 and i in run.hand_regions
        found, multiple = _match(rect, page, others, originals, redraw=redraw)
        matched = found is not None
        source_mask = mask
        regions = page
        if not matched and detector is not None and not multiple:
            regions = list(page)
            found, source_mask = _local(image, rect, detector, others, originals,
                                        nearby=regions, redraw=redraw)
        if originals and (found is None or source_mask is None):
            raise ValueError(f'第 {i + 1} 框无法确定要处理的原字，请缩小范围或直接选中原保留框。')
        if (redraw and
                (not originals or not any(_coincides(found.xyxy, old.xyxy) for old in originals))):
            run.redraw_sources[i] = (found, regions, source_mask)
            if i in run.check_ink:
                # The user chose the formatting. Do not change OCR, direction
                # or fitting just because repair needs evidence for a conflict.
                continue
        if found is None:
            # Do not snap a multi-bubble selection to just one speaker.
            found = measure_block(image, rect, allow_bubble=not multiple)
            source_mask = None
            if found is not None:
                found = _regions(image, [found])[0]
        if found is not None:
            result = deepcopy(found)
            # Before the global writing-mode policy is applied, an empty
            # editor's default direction must not replace the source.
            if result.src_is_vertical is not None:
                result.vertical = bool(result.src_is_vertical)
            if not matched and not multiple:
                _share_source_size(result, page, others)
            result.text, result.translation = block.text, block.translation
            result.region_inpaint_dict = None
            run.page[i] = result
            if i in run.drawn:
                run.layout_sources[i] = result
        run.drawn_masks[id(run.page[i])] = (rect, source_mask)
    run.blocks = [run.page[i] for i in run.indices]


def protected_neighbours(block, rect, page):
    """A deliberate redraw can repair the same ink, never an adjacent item."""
    return [other for other in page if other is not block and not _redrawn(rect, block, other)]


def protect_overhanging_ink(mask, source, protected):
    """Keep a neighbour's stroke together if its edge crosses the box boundary."""
    import cv2

    if not np.any(protected & (source > 0)):
        return
    # Count before clipping to the redraw. In a merged detection do not give
    # an entire line to a neighbour that overlaps just a few pixels.
    count, labels = cv2.connectedComponents((source > 0).astype(np.uint8))
    inside = np.bincount(labels[protected], minlength=count)
    belongs = 2 * inside > np.bincount(labels.ravel(), minlength=count)
    belongs[0] = False
    mask[belongs[labels]] = 0


def restrict_mask(mask, left, top, block, rect, page):
    """Allow only the target's pixels. Never write into another editable area."""
    def area(bounds):
        x, y, u, v = (int(k) for k in bounds)
        return np.s_[max(0, y - top):max(0, v - top), max(0, x - left):max(0, u - left)]

    out = np.zeros_like(mask)
    region = area(block.xyxy if block.bubble_layout else rect)
    out[region] = mask[region]
    for other in protected_neighbours(block, rect, page):
        out[area(other.xyxy)] = 0
        for mark in other.overlay_columns + other.overlay_marks:
            out[area(mark)] = 0
    return out
