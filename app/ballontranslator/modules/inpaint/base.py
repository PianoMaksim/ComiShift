import sys
import numpy as np
import cv2
from typing import Callable, List, Optional

from ballontranslator.utils.erase_mask import unpack_mask
from ballontranslator.utils.registry import Registry
from ballontranslator.utils.textblock import OVERLAY_MASK_PADDING, panel_mask_padding
from ballontranslator.utils.textblock_mask import balloon_fill_mask, extract_ballon_mask
from ballontranslator.utils.imgproc_utils import enlarge_window, rotate_polygons, xywh2xyxypoly
from ballontranslator.utils.config import pcfg

from ..base import BaseModule, soft_empty_cache
from ..textdetector import TextBlock

INPAINTERS = Registry('inpainters')
register_inpainter = INPAINTERS.register_module

# Keep this file limited to shared base logic; concrete inpainters live elsewhere.


def repair_window(block: TextBlock, box: list[int], im_w: int, im_h: int, ratio: float) -> list[int]:
    """Give a thin caption enough context on both sides to continue the background.

    The source mask and the final write region stay unchanged.

    >>> blk = TextBlock(label='text', src_is_vertical=True, _detected_font_size=20.,
    ...                 overlay_columns=[[100, 10, 122, 300]])
    >>> repair_window(blk, [100, 10, 122, 300], 300, 340, 1.7)[::2]
    [60, 162]
    """
    crop = enlarge_window(box, im_w, im_h, ratio=ratio)
    if getattr(block, 'uses_overlay_layout', False) and block._detected_font_size > 0:
        pad = round(2 * min(block._detected_font_size, box[2] - box[0]))
        crop[0] = min(crop[0], max(0, box[0] - pad))
        crop[2] = max(crop[2], min(im_w, box[2] + pad))
    return crop


def repair_block(block: TextBlock, image: np.ndarray, mask: np.ndarray, inpainter: object,
                 paint: Callable[..., np.ndarray], **kwargs: object) -> np.ndarray:
    """Blend overlapping LaMa crops so a tall caption keeps full vertical detail.

    Every crop sees the original image, including at the seams. Callers still
    write back only the source strokes. Other engines keep their single call.

    >>> repair_block(block, image, mask, model, model.inpaint)  # doctest: +SKIP
    """
    h, w = mask.shape
    if not getattr(block, 'uses_overlay_layout', False) or getattr(inpainter, 'name', '') != 'lama_large_512px':
        return paint(image, mask, **kwargs)
    size = getattr(inpainter, 'inpaint_size', 0)
    if not isinstance(size, int) or size <= 0 or h <= max(w, size):
        return paint(image, mask, **kwargs)

    steps = int(np.ceil((h - size) / (size * .7)))
    ramp = np.arange(1, size + 1, dtype=np.float32)
    weight = np.minimum(ramp, ramp[::-1])[:, None, None]
    pixels = np.zeros_like(image, dtype=np.float32)
    total = np.zeros((h, 1, 1), dtype=np.float32)
    for top in np.rint(np.linspace(0, h - size, steps + 1)).astype(int):
        rows = slice(top, top + size)
        if not mask[rows].any():
            continue
        pixels[rows] += paint(image[rows].copy(), mask[rows].copy(), **kwargs) * weight
        total[rows] += weight
    result = image.copy()
    ink = mask > 0
    np.divide(pixels, total, out=pixels, where=total > 0)
    result[ink] = np.rint(pixels[ink]).astype(image.dtype)
    return result


def repair_recorded_strokes(
    block: TextBlock, image: np.ndarray, mask: np.ndarray, roi: tuple[slice, slice],
    missing: np.ndarray, engine: 'InpainterBase',
) -> None:
    """Complete a page repair at its source, independently of the live text frame.

    Preserve the context and tiled overlay rendering of a normal page repair.
    The supplied strokes already passed all page-mask and protection checks.
    """
    h, w = mask.shape
    y, x = roi[0].start, roi[1].start
    box = [x, y, roi[1].stop, roi[0].stop]
    l, t, r, b = repair_window(block, box, w, h, ratio=1.7)
    local = np.zeros((b - t, r - l), mask.dtype)
    # Include the full recorded glyph as model context. The caller restores
    # manually pasted pixels after all crops have been processed.
    strokes = (unpack_mask(block.erase_mask) != 0) & (mask[roi] != 0)
    local[y - t:box[3] - t, x - l:box[2] - l][strokes] = mask[roi][strokes]
    crop = image[t:b, l:r]
    ink = np.zeros_like(local, bool)
    ink[y - t:box[3] - t, x - l:box[2] - l] = missing
    if pcfg.module.check_need_inpaint and not block.uses_overlay_layout:
        fill = _uniform_balloon_fill(crop[:, :, :3], local)
        if fill is not None and (fill[0][ink] > 0).all():
            crop[:, :, :3][ink] = fill[1]
            if crop.shape[2] == 4:
                crop[:, :, 3:4] = inpaint_handle_alpha_channel(crop[:, :, 3:4], ink.astype(np.uint8) * 255)
            return

    def paint(rgb: np.ndarray, strokes: np.ndarray) -> np.ndarray:
        # No textblock list: the recorded crop is already in source
        # coordinates and must not be filtered by the translated frame.
        return engine.inpaint(rgb, strokes, None)

    result = repair_block(block, crop[:, :, :3].copy(), local, engine, paint)
    crop[:, :, :3][ink] = result[ink]
    if crop.shape[2] == 4:
        crop[:, :, 3:4] = inpaint_handle_alpha_channel(crop[:, :, 3:4], ink.astype(np.uint8) * 255)


def stroke_mask_region(
    mask: np.ndarray, block: TextBlock, neighbours: List[TextBlock],
    *, recovered_marks: Optional[list[list[int]]] = None,
) -> tuple[list[int], np.ndarray]:
    """Keep saved panel or overlay strokes without nearby mask islands.

    Inspect the widest possible fringe because OCR may have merged or resized
    the original boxes. Never infer additional strokes from the page here.

    >>> panel = TextBlock(xyxy=[3, 3, 9, 9])
    >>> mask = np.zeros((12, 12), np.uint8)
    >>> mask[1:6, 5] = 255
    >>> stroke_mask_region(mask, panel, [panel])[0]
    [3, 1, 9, 9]
    """
    h, w = mask.shape
    x1, y1, x2, y2 = np.clip(block.xyxy, 0, [w, h, w, h]).tolist()
    overlay = block.uses_overlay_layout
    pad = OVERLAY_MASK_PADDING if overlay else panel_mask_padding()
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    local = mask[top:y2 + pad, left:x2 + pad].copy()

    def crop(rect: list[int]) -> tuple[slice, slice]:
        a, b, c, d = rect
        return np.s_[max(0, b - top):max(0, d - top), max(0, a - left):max(0, c - left)]

    if overlay:
        # A whole final glyph may lie beyond the detector box, separated
        # by normal character spacing. Marks have their own small rectangles
        # so they don't move the column or admit the whole gutter.
        marks = block.overlay_marks if recovered_marks is None else recovered_marks
        strokes = np.zeros_like(local)
        for rect in block.overlay_columns + marks:
            region = crop(rect)
            strokes[region] = local[region]
        local = strokes
    for other in neighbours:
        if other is block:
            continue
        local[crop(other.xyxy)] = 0
        if getattr(other, 'uses_overlay_layout', False):
            for rect in other.overlay_columns + other.overlay_marks:
                local[crop(rect)] = 0

    x, y, u, v = x1 - left, y1 - top, x2 - left, y2 - top
    if u <= x or v <= y or not (local if overlay else local[y:v, x:u]).any():
        return [x1, y1, x2, y2], local[y:v, x:u]
    if not overlay:
        # A line merely grazing the border need not be part of the lettering.
        count, labels = cv2.connectedComponents(local)
        keep = np.zeros(count, bool)
        keep[labels[y + 1:v - 1, x + 1:u - 1]] = True
        keep[0] = False
        drop = ~keep[labels]
        drop[y:v, x:u] = False
        local[drop] = 0
    a, b, width, height = cv2.boundingRect(local)
    a, b, c, d = min(x, a), min(y, b), max(u, a + width), max(v, b + height)
    return [left + a, top + b, left + c, top + d], local[b:d, a:c]


def filter_mask_by_bboxes(mask: np.ndarray, textblock_list: List[TextBlock] = None) -> np.ndarray:
    """Keep mask pixels inside detected text block rects, with a small margin.

    Example:
        >>> mask = np.full((4, 5), 255, dtype=np.uint8)
        >>> blk = TextBlock(xyxy=[1, 1, 3, 2], lines=[[[1, 1], [3, 1], [3, 2], [1, 2]]])
        >>> filtered = filter_mask_by_bboxes(mask, [blk])
        >>> filtered.tolist()
        [[255, 255, 255, 255, 255], [255, 255, 255, 255, 255], [255, 255, 255, 255, 255], [255, 255, 255, 255, 255]]
    """
    if mask is None or not textblock_list:
        return mask

    rect_mask = np.zeros_like(mask)
    precise = []
    for blk in textblock_list:
        if getattr(blk, 'uses_stroke_mask', False):
            precise.append(blk)
            continue
        x1, y1, bbox_w, bbox_h = np.array(blk.bounding_rect()).astype(np.int64)
        y2, x2 = y1 + bbox_h, x1 + bbox_w
        if bbox_w <= 0 or bbox_h <= 0:
            continue
        rect = xywh2xyxypoly(np.array([[x1, y1, bbox_w, bbox_h]]))
        if blk.angle != 0:
            rect = rotate_polygons([x1 + bbox_w / 2, y1 + bbox_h / 2], rect, -blk.angle)
        rect = rect.reshape(-1, 4, 2).astype(np.int32)
        cv2.fillPoly(rect_mask, [rect], 255)
        cv2.polylines(rect_mask, [rect], True, 255, 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    rect_mask = cv2.dilate(rect_mask, kernel)
    for blk in precise:
        (x1, y1, x2, y2), strokes = stroke_mask_region(mask, blk, [])
        rect_mask[y1:y2, x1:x2] |= strokes
    return cv2.bitwise_and(mask, rect_mask)


def _uniform_balloon_fill(img: np.ndarray, mask: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Find a uniform background color and the part of the mask it can fill."""
    balloon, background = extract_ballon_mask(img, mask)
    if balloon is None:
        return None
    pixels = img[background > 0]
    if not pixels.size:
        return None
    color = np.median(pixels, axis=0)
    std_rgb = np.std(pixels - color, axis=0)
    threshold = 7 if np.std(std_rgb) > 1 else 10
    if np.max(std_rgb) < threshold:
        return balloon_fill_mask(mask, balloon), color
    return None


def inpaint_handle_alpha_channel(original_alpha, mask):
    '''
    perhaps a better idea is to feed the alpha into inpainting model, but it'll double the cost  
    for now it just return the original alpha
    '''

    result_alpha = original_alpha.copy()

    # Analyze the alpha values around the original mask to determine appropriate transparency
    mask_dilated = cv2.dilate((mask > 127).astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1)
    surrounding_mask = mask_dilated - (mask > 127).astype(np.uint8)

    if np.any(surrounding_mask > 0):
        surrounding_alpha = original_alpha[surrounding_mask > 0]
        if len(surrounding_alpha) > 0:
            median_surrounding_alpha = np.median(surrounding_alpha)
            # If surrounding area is mostly transparent (median alpha < 128),
            # make inpainted areas transparent too
            if median_surrounding_alpha < 128:
                inpainted_mask = (mask > 127)
                result_alpha[inpainted_mask] = median_surrounding_alpha

    return result_alpha

def _is_cuda_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is torch running out of GPU memory.

    Only a loaded torch raises that error, so torch is not loaded to rule it
    out: that takes seconds, after a stopped request or a missing sign-in too.

    >>> _is_cuda_oom(RuntimeError('request stopped'))
    False
    """
    torch = sys.modules.get('torch')
    return torch is not None and hasattr(torch, 'cuda') and isinstance(exc, torch.cuda.OutOfMemoryError)


class InpainterBase(BaseModule):

    inpaint_by_block = True

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.name = ''
        for key in INPAINTERS.module_dict:
            if INPAINTERS.module_dict[key] == self.__class__:
                self.name = key
                break
    
    def memory_safe_inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None, **kwargs: object) -> np.ndarray:
        '''Inpaint; out of GPU memory, empty the cache and try again, then once more on the CPU.

        Any other error is raised as it is, from the first attempt or a retry.
        The model goes back to its device even when the CPU attempt fails.
        '''
        if not self.all_model_loaded():
            # Unloaded when an earlier box of this page could not go back from the CPU.
            self.load_model()
        for attempt in range(2):
            try:
                return self._inpaint(img, mask, textblock_list, **kwargs)
            except Exception as error:
                if not _is_cuda_oom(error):
                    raise
            if attempt == 0:
                soft_empty_cache()
        self.logger.warning(f'CUDA out of memory while calling {self.name}, fall back to cpu...\n\
                            if running into it frequently, consider lowering the inpaint_size')
        original_device = None
        if self.params is not None and 'device' in self.params:
            original_device = self.get_param_value('device')
        precision = getattr(self, 'precision', None)
        self.moveToDevice('cpu')
        try:
            return self._inpaint(img, mask, textblock_list, **kwargs)
        finally:
            # Neither the CPU's result nor its error is lost if the way back fails.
            self._back_to_device(original_device, precision)

    def _back_to_device(self, device: Optional[str], precision: Optional[str]) -> None:
        '''Move the model back to ``device`` after inpainting on the CPU; failing that, unload it.

        The next request then loads it afresh on ``device``, instead of going
        on with the copy left on the CPU or half moved.
        '''
        if device is None:
            return
        try:
            self.moveToDevice(device, precision)
        except Exception as error:
            self.logger.warning(f'{self.name} could not go back to {device} after inpainting on the cpu '
                                f'({type(error).__name__}: {error}); it is loaded again for the next request.')
            if hasattr(self, 'device'):
                self.device = device
            self.unload_model(empty_cache=True)

    def inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None,
                check_need_inpaint: bool = False, *, written_mask: Optional[np.ndarray] = None,
                **kwargs: object) -> np.ndarray:
        """Preserve crop and alpha handling for request-specific module options.

        >>> result = inpainter.inpaint(image, mask, profile=profile)  # doctest: +SKIP
        """
        
        if not self.all_model_loaded():
            self.load_model()
        
        # Handle RGBA images by preserving alpha channel
        original_alpha = None
        if len(img.shape) == 3 and img.shape[2] == 4:
            original_alpha = img[:, :, 3:4]  # Keep alpha channel
            img_rgb = img[:, :, :3]  # Use only RGB for inpainting
        else:
            img_rgb = img

        # Keep precise ink out of enlarged bubble crops, whichever block runs
        # first. Each stroke is consumed once, even if two panels overlap.
        regions = {}
        ordinary = textblock_list
        if self.inpaint_by_block and textblock_list:
            ordinary = [b for b in textblock_list if not getattr(b, 'uses_stroke_mask', False)]
            if len(ordinary) != len(textblock_list):
                mask = mask.copy()
                for blk in textblock_list:
                    if not blk.uses_stroke_mask:
                        continue
                    box, strokes = stroke_mask_region(mask, blk, ordinary)
                    regions[id(blk)] = (box, strokes)
                    x1, y1, x2, y2 = box
                    mask[y1:y2, x1:x2][strokes > 0] = 0
        if pcfg.module.filter_mask_by_bboxes:
            mask = filter_mask_by_bboxes(mask, ordinary)
        
        if not self.inpaint_by_block or textblock_list is None:
            if check_need_inpaint and not any(getattr(b, 'uses_overlay_layout', False)
                                              for b in textblock_list or []):
                fill = _uniform_balloon_fill(img_rgb, mask)
                if fill is not None:
                    fill_mask, color = fill
                    result_rgb = img_rgb.copy()
                    result_rgb[fill_mask > 0] = color
                    if written_mask is not None:
                        written_mask[:] = fill_mask
                    if original_alpha is not None:
                        return np.concatenate([result_rgb, original_alpha], axis=2)
                    return result_rgb
            result_rgb = self.memory_safe_inpaint(img_rgb, mask, textblock_list, **kwargs)
            result_rgb = np.where(mask[:, :, None] > 0, result_rgb, img_rgb)
            if written_mask is not None:
                written_mask[:] = mask
            # Recombine with alpha if original was RGBA
            if original_alpha is not None:
                result_alpha = inpaint_handle_alpha_channel(original_alpha, mask)
                return np.concatenate([result_rgb, result_alpha], axis=2)
            return result_rgb
        else:
            im_h, im_w = img_rgb.shape[:2]
            inpainted = np.copy(img_rgb)
            
            # Alpha follows only pixels processed by one of the blocks.
            alpha_mask = np.zeros_like(mask) if original_alpha is not None else None
            if not regions:
                mask = mask.copy()

            for blk in textblock_list:
                xyxy, strokes = regions.get(id(blk), (blk.xyxy, None))
                if strokes is not None and not strokes.any():
                    continue
                xyxy_e = repair_window(blk, xyxy, im_w, im_h, ratio=1.7)
                im = inpainted[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]]
                msk = mask[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]]
                if strokes is not None:
                    msk = np.zeros_like(msk)
                    x, y = xyxy[0] - xyxy_e[0], xyxy[1] - xyxy_e[1]
                    msk[y:y + strokes.shape[0], x:x + strokes.shape[1]] = strokes
                fill = None
                if ((pcfg.module.check_need_inpaint or check_need_inpaint)
                        and not getattr(blk, 'uses_overlay_layout', False)):
                    fill = _uniform_balloon_fill(im, msk)
                if fill is not None:
                    applied_mask, color = fill
                    im[applied_mask > 0] = color
                else:
                    applied_mask = msk
                    repaired = repair_block(blk, im, msk, self, self.memory_safe_inpaint, **kwargs)
                    im[msk > 0] = repaired[msk > 0]
                if written_mask is not None:
                    x1, y1, x2, y2 = xyxy_e
                    written_mask[y1:y2, x1:x2] |= applied_mask
                if alpha_mask is not None:
                    alpha_region = alpha_mask[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]]
                    np.bitwise_or(alpha_region, applied_mask, out=alpha_region)

                if strokes is None:
                    mask[xyxy[1]:xyxy[3], xyxy[0]:xyxy[2]] = 0
            
            # Recombine with alpha if original was RGBA
            if original_alpha is not None:
                result_alpha = inpaint_handle_alpha_channel(original_alpha, alpha_mask)
                return np.concatenate([inpainted, result_alpha], axis=2)
            return inpainted

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None, **kwargs: object) -> np.ndarray:
        raise NotImplementedError
    
    def moveToDevice(self, device: str, precision: str = None):
        raise not NotImplementedError
