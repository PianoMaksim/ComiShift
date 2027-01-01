from typing import List, Optional, Tuple

import cv2
import numpy as np

from ballontranslator.utils.imgproc_utils import resize_keepasp

from ..base import DEVICE_SELECTOR, TORCH_DTYPE_MAP
from ..textdetector import TextBlock
from .base import InpainterBase, register_inpainter

TORCH_DEPENDENCIES = ['torch']

try:
    # The OpenCV inpainter can be imported without torch installed.
    import torch
except ModuleNotFoundError:
    torch = None


def torch_no_grad(func):
    if torch is None:
        return func
    return torch.no_grad()(func)


@register_inpainter('opencv-tela')
class OpenCVInpainter(InpainterBase):

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.inpaint_method = lambda img, mask, *args, **kwargs: cv2.inpaint(img, mask, 3, cv2.INPAINT_NS)
        
    
    def _inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None) -> np.ndarray:
        return self.inpaint_method(img, mask)

    def is_computational_intensive(self) -> bool:
        return True
    
    def is_cpu_intensive(self) -> bool:
        return True


@register_inpainter('lama_large_512px')
class LamaLarge(InpainterBase):

    dependencies = TORCH_DEPENDENCIES

    params = {
        'inpaint_size': {
            'type': 'selector',
            'options': [
                512,
                768,
                1024,
                1536,
                2048
            ], 
            'value': 1536,
            'display_name': 'Inpaint Size'
        },
        'device': DEVICE_SELECTOR(not_supported=['privateuseone']),
        'precision': {
            'type': 'selector',
            'options': [
                'fp32',
                'bf16'
            ], 
            'value': 'fp32'
        },
    }

    download_file_list = [{
            'url': 'https://huggingface.co/dreMaz/AnimeMangaInpainting/resolve/main/lama_large_512px.ckpt',
            'sha256_pre_calculated': '11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935',
            'files': 'data/models/lama_large_512px.ckpt',
    }]

    _load_model_keys = {'model'}

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.device = self.params['device']['value']
        self.inpaint_size = int(self.params['inpaint_size']['value'])
        self.model = None
        self.precision = self.params['precision']['value']

    def _load_model(self) -> None:
        from .lama import load_lama_mpe
        device = self.params['device']['value']
        precision = self.params['precision']['value']

        # The loader moves the weights before returning, so a failed transfer leaves this model unloaded.
        self.model = load_lama_mpe('data/models/lama_large_512px.ckpt', device=device, use_mpe=False, large_arch=True)
        self.device = device
        self.precision = precision

    def inpaint_preprocess(
        self, img: np.ndarray, mask: np.ndarray,
    ) -> Tuple[
        'torch.Tensor', 'torch.Tensor', Optional['torch.Tensor'], Optional['torch.Tensor'],
        np.ndarray, np.ndarray, int, int,
    ]:
        """Pad to a 64-aligned square after applying the configured size limit.

        >>> (max(786, 172) + 63) // 64 * 64
        832
        """

        img_original = np.copy(img)
        mask_original = np.copy(mask)
        mask_original[mask_original < 127] = 0
        mask_original[mask_original >= 127] = 1
        mask_original = mask_original[:, :, None]

        new_shape = self.inpaint_size if max(img.shape[0: 2]) > self.inpaint_size else None
        # high resolution input could produce cloudy artifacts
        img = resize_keepasp(img, new_shape, stride=None)
        mask = resize_keepasp(mask, new_shape, stride=None)

        im_h, im_w = img.shape[:2]
        # Align by padding, not resampling, to preserve screentones and mask edges.
        longer = (max(im_h, im_w) + 63) // 64 * 64
        pad_bottom = longer - im_h
        pad_right = longer - im_w
        mask = cv2.copyMakeBorder(mask, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)
        img = cv2.copyMakeBorder(img, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)

        img_torch = torch.from_numpy(img).permute(2, 0, 1).unsqueeze_(0).float() / 255.0
        mask_torch = torch.from_numpy(mask).unsqueeze_(0).unsqueeze_(0).float() / 255.0
        mask_torch[mask_torch < 0.5] = 0
        mask_torch[mask_torch >= 0.5] = 1
        rel_pos = direct = None
        if self.device != 'cpu':
            img_torch = img_torch.to(self.device)
            mask_torch = mask_torch.to(self.device)
        img_torch *= (1 - mask_torch)
        return img_torch, mask_torch, rel_pos, direct, img_original, mask_original, pad_bottom, pad_right

    @torch_no_grad
    def _inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None) -> np.ndarray:

        im_h, im_w = img.shape[:2]
        img_torch, mask_torch, rel_pos, direct, img_original, mask_original, pad_bottom, pad_right = self.inpaint_preprocess(img, mask)
        
        img_inpainted_torch = None
        if self.device == 'cuda' and self.precision != 'fp32':
            try:
                with torch.autocast(device_type='cuda', dtype=TORCH_DTYPE_MAP[self.precision]):
                    img_inpainted_torch = self.model(img_torch, mask_torch, rel_pos, direct)
            except torch.cuda.OutOfMemoryError:
                raise  # memory_safe_inpaint owns cache clearing, retry and CPU fallback.
            except RuntimeError as error:
                self.logger.warning(f'LaMa {self.precision} inference failed ({error}); retrying in fp32.')
        if img_inpainted_torch is None:
            img_inpainted_torch = self.model(img_torch, mask_torch, rel_pos, direct)

        img_inpainted = (img_inpainted_torch.to(device='cpu', dtype=torch.float32).squeeze_(0).permute(1, 2, 0).numpy() * 255)
        img_inpainted = (np.clip(np.round(img_inpainted), 0, 255)).astype(np.uint8)
        if pad_bottom > 0:
            img_inpainted = img_inpainted[:-pad_bottom]
        if pad_right > 0:
            img_inpainted = img_inpainted[:, :-pad_right]
        new_shape = img_inpainted.shape[:2]
        if new_shape[0] != im_h or new_shape[1] != im_w :
            img_inpainted = cv2.resize(img_inpainted, (im_w, im_h), interpolation = cv2.INTER_LINEAR)
        img_inpainted = img_inpainted * mask_original + img_original * (1 - mask_original)
        
        return img_inpainted

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)

        if param_key == 'device':
            param_device = self.params['device']['value']
            if self.model is not None:
                self.model.to(param_device)
            self.device = param_device

        elif param_key == 'inpaint_size':
            self.inpaint_size = int(self.params['inpaint_size']['value'])

        elif param_key == 'precision':
            precision = self.params['precision']['value']
            self.precision = precision

    def moveToDevice(self, device: str, precision: str = None):
        self.model.to(device)
        self.device = device
        if precision is not None:
            self.precision = precision
