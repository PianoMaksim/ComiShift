# manga-ocr by Maciej Budyś (kha-white) and contributors.
# Apache-2.0. Adapted for BallonsTranslator and Crimson Comics. See THIRD_PARTY.md.
# modified from https://github.com/kha-white/manga-ocr/blob/master/manga_ocr/ocr.py
import os.path as osp
import re
from threading import Event

import jaconv
from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel
import numpy as np
import torch

from ballontranslator.utils.portable_models import is_portable
from ballontranslator.modules.exceptions import LLMRequestStopped
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.textblock import TextBlock
from . import vertical_text
from .base import OCRBase, register_OCR, DEVICE_SELECTOR

MANGA_OCR_PATH = r'data/models/manga-ocr-base'
class MangaOcr:
    def __init__(self, pretrained_model_name_or_path: str = MANGA_OCR_PATH, device: str = 'cpu') -> None:
        # Transformers 5 reserves AutoFeatureExtractor for non-image inputs.
        local_only = is_portable()
        if local_only and not osp.isdir(pretrained_model_name_or_path):
            raise FileNotFoundError(f'请恢复 Manga OCR 的本地模型目录 {pretrained_model_name_or_path}')
        self.image_processor = AutoImageProcessor.from_pretrained(
            pretrained_model_name_or_path, use_fast=False, local_files_only=local_only,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, local_files_only=local_only)
        self.model = VisionEncoderDecoderModel.from_pretrained(pretrained_model_name_or_path, local_files_only=local_only)
        self.to(device)
        
    def to(self, device: str) -> None:
        self.model.to(device)

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> str:
        x = self.image_processor(img, return_tensors="pt").pixel_values.squeeze()
        x = self.model.generate(x[None].to(self.model.device))[0].cpu()
        x = self.tokenizer.decode(x, skip_special_tokens=True)
        x = post_process(x)
        return x


def post_process(text):
    text = ''.join(text.split())
    text = text.replace('…', '...')
    text = re.sub('[・.]{2,}', lambda x: (x.end() - x.start()) * '.', text)
    text = jaconv.h2z(text, ascii=True, digit=True)

    return text


@register_OCR('manga_ocr')
class MangaOCR(OCRBase):
    dependencies = ['torch', 'transformers>=4.57.6,<6', 'jaconv', 'fugashi', 'unidic-lite']

    params = {
        'device': DEVICE_SELECTOR()
    }

    download_file_list = [{
        'url': 'https://huggingface.co/kha-white/manga-ocr-base/resolve/main/',
        'files': ['pytorch_model.bin', 'config.json', 'preprocessor_config.json', 'README.md', 'special_tokens_map.json', 'tokenizer_config.json', 'vocab.txt'],
        'sha256_pre_calculated': ['c63e0bb5b3ff798c5991de18a8e0956c7ee6d1563aca6729029815eda6f5c2eb', None, None, None, None, None, None],
        'save_dir': 'data/models/manga-ocr-base',
        'concatenate_url_filename': 1,
    }]
    _load_model_keys = {'model'}

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.device = self.params['device']['value']
        self.model: MangaOcr | None = None
        self._stop_event: Event | None = None

    def set_stop_event(self, event: Event | None) -> None:
        self._stop_event = event

    def _load_model(self) -> None:
        if self.model is None:
            self.model = MangaOcr(device=self.device)

    def ocr_img(self, img: np.ndarray, **kwargs) -> str:
        if self._stop_event is not None and self._stop_event.is_set():
            raise LLMRequestStopped()
        result = self.model(img)
        if self._stop_event is not None and self._stop_event.is_set():
            raise LLMRequestStopped()
        return result

    def _ocr_blk_list(self, img: np.ndarray, blk_list: list[TextBlock], *args, **kwargs) -> list[TextBlock]:
        # Interactive OCR is indexed by the original selection. It may only change the text.
        allow_reflow = not (kwargs.get('split_textblk') or pcfg.module.keep_exist_textlines)
        output = []
        for group, layout in vertical_text.regions(img, blk_list, allow_reflow):
            text = vertical_text.read(layout, self.ocr_img) if layout is not None else ''
            if not text:
                super()._ocr_blk_list(img, group, *args, **kwargs)
                output.extend(group)
                continue
            block = vertical_text.output_block(img, group, layout, allow_reflow)
            block.text = text
            output.append(block)
        return output

    def updateParam(self, param_key: str, param_content: object) -> None:
        super().updateParam(param_key, param_content)
        device = self.params['device']['value']
        if self.device != device and self.model is not None:
            self.model.to(device)
        self.device = device
