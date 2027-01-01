import json, os, sys, time, io
import tempfile
import os.path as osp
from pathlib import Path
from typing import List, Union
import base64
import traceback

from .logger import logger as LOGGER
import requests
from PIL import Image
import PIL
import cv2
import numpy as np
import pillow_jxl
from natsort import natsorted

IMG_EXT = ['.bmp', '.jpg', '.png', '.jpeg', '.webp', '.jxl']

NP_INT_TYPES = (np.int_, np.int8, np.int16, np.int32, np.int64, np.uint, np.uint8, np.uint16, np.uint32, np.uint64)
if int(np.version.full_version.split('.')[0]) == 1:
    NP_BOOL_TYPES = (np.bool_, np.bool8)
    NP_FLOAT_TYPES = (np.float_, np.float16, np.float32, np.float64)
else:
    NP_BOOL_TYPES = (np.bool_, np.bool)
    NP_FLOAT_TYPES = (np.float16, np.float32, np.float64)

def to_dict(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.__dict__, ensure_ascii=False))

def serialize_np(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.ScalarType):
        if isinstance(obj, NP_BOOL_TYPES):
            return bool(obj)
        elif isinstance(obj, NP_FLOAT_TYPES):
            return float(obj)
        elif isinstance(obj, NP_INT_TYPES):
            return int(obj)
    return obj

def json_dump_nested_obj(obj, **kwargs):
    def _default(obj):
        if isinstance(obj, (np.ndarray, np.ScalarType)):
            return serialize_np(obj)
        serializer = getattr(obj, 'to_serializable_dict', None)
        if serializer is not None:
            return serializer()
        return obj.__dict__
    return json.dumps(obj, default=lambda o: _default(o), ensure_ascii=False, **kwargs)

# https://stackoverflow.com/questions/26646362/numpy-array-is-not-json-serializable
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.ndarray, np.ScalarType)):
            return serialize_np(obj)
        return json.JSONEncoder.default(self, obj)

def find_all_imgs(img_dir, abs_path=False, sort=False):
    imglist = []
    for filename in os.listdir(img_dir):
        file_suffix = Path(filename).suffix
        if file_suffix.lower() not in IMG_EXT:
            continue
        # 额外检查：确保不包含原始TIF文件，但可以包含预览图
        if file_suffix.lower() in ['.tif', '.tiff']:
            continue
        if abs_path:
            imglist.append(osp.join(img_dir, filename))
        else:
            imglist.append(filename)

    if sort:
        imglist = natsorted(imglist)
        
    return imglist

def create_thumbnail(img_path, max_width=1000):
    """
    为图像创建缩略图，保持宽高比。
    缩略图的最大宽度为 max_width（默认 1000），
    高度将根据原始比例自动计算。

    参数:
        img_path (str): 原始图像的文件路径
        max_width (int): 缩略图最大宽度，默认为 1000

    返回:
        bool: 成功创建缩略图返回 True，否则返回 False
    """
    try:
        # 使用 PIL 打开图像
        with Image.open(img_path) as img:
            # 获取原始尺寸
            original_width, original_height = img.size
            # 如果原图tif是黑白位图转换为灰度
            if img.mode == '1':
                img = img.convert('L')
            # 计算缩放比例并确定新尺寸
            scale_factor = max_width / original_width
            new_width = max_width
            new_height = int(original_height * scale_factor)

            # 使用高质量重采样算法进行缩放（LANCZOS）
            thumbnail = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # 构造缩略图保存路径：原路径目录下，文件名 + _thumb.jpg
            base_path = Path(img_path)
            thumb_path = base_path.parent / f"{base_path.stem}_thumb.jpg"

            # 保存为 JPEG 格式，质量设为 95，启用优化
            thumbnail.save(thumb_path, 'JPEG', quality=95, optimize=True)

            LOGGER.info(f"Thumbnail created: {thumb_path}")
            return True

    except Exception as e:
        LOGGER.error(f"Failed to create thumbnail for {img_path}: {e}")
        return False
def find_tif_files(img_dir, abs_path=False, sort=False):
    """
    查找目录中的TIF文件，用于生成预览图
    """
    imglist = []
    for filename in os.listdir(img_dir):
        file_suffix = Path(filename).suffix.lower()
        if file_suffix in ['.tif', '.tiff']:
            if abs_path:
                imglist.append(osp.join(img_dir, filename))
            else:
                imglist.append(filename)

    if sort:
        imglist = natsorted(imglist)
        
    return imglist

def find_all_files_recursive(tgt_dir: Union[List, str], ext: Union[List, set], exclude_dirs=None):
    if isinstance(tgt_dir, str):
        tgt_dir = [tgt_dir]
    
    if exclude_dirs is None:
        exclude_dirs = set()

    filelst = []
    for d in tgt_dir:
        for root, _, files in os.walk(d):
            if osp.basename(root) in exclude_dirs:
                continue
            for f in files:
                if Path(f).suffix.lower() in ext:
                    filelst.append(osp.join(root, f))
    
    return filelst

def imread(imgpath, read_type=cv2.IMREAD_COLOR, max_retry_limit=5, retry_interval=0.1):
    if not osp.exists(imgpath):
        return None
    
    num_tries = 0
    while True:
        try:
            img = Image.open(imgpath)
            if img.mode == 'CMYK':
                img = img.convert('RGB')
            elif img.mode == 'P':
                img = img.convert('RGBA')
            elif img.mode == 'LA':
                # grayscale + alpha (2-channel) isn't handled below; promote to RGBA
                img = img.convert('RGBA')
            elif img.mode == '1':
                img = img.convert('RGBA' if 'transparency' in img.info else 'RGB')
            if read_type == cv2.IMREAD_GRAYSCALE:
                img = img.convert('L')
            img = np.array(img)
            if img.dtype == np.uint16:
                # Canvas and model inputs use 8-bit channels; keep the high byte
                # so 16-bit PNG tones retain their full-range visual mapping.
                img = (img >> 8).astype(np.uint8)
            if read_type != cv2.IMREAD_GRAYSCALE:
                if img.ndim == 3 and img.shape[-1] == 1:
                    img = img[..., :2]
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

            if img.ndim == 3 and img.shape[-1] == 4:
                if np.all(img[..., -1] == 255):
                    img = np.ascontiguousarray(img[..., :3])
            break
        except PIL.UnidentifiedImageError as e:
            # IMG I/O thread might not finished yet
            num_tries += 1
            if max_retry_limit is not None and num_tries >= max_retry_limit:
                LOGGER.exception(e)
                return None
            LOGGER.warning(f'PIL.UnidentifiedImageError: failed to read {imgpath}, retries: {num_tries} / {max_retry_limit}')
            time.sleep(retry_interval)
    
    return img


def imwrite(img_path: Union[str, Path], img: np.ndarray, ext: str = '.png',
            quality: int = 100, jxl_encode_effort: int = 3) -> None:
    """Publish a complete encoded image in a single same-directory replace.

    >>> with tempfile.TemporaryDirectory() as d:
    ...     imwrite(Path(d) / 'test.jpg', np.zeros((2, 2), dtype=np.uint8))
    ...     (Path(d) / 'test.png').stat().st_size > 0
    True
    """
    ext = ext.lower()
    if ext not in IMG_EXT:
        raise ValueError(f'Unsupported image format: {ext}')
    target = Path(img_path).with_suffix(ext)
    target.parent.mkdir(exist_ok=True, parents=True)
    if ext != '.webp':
        quality = min(quality, 100)
    encode_param = None
    if ext in {'.jpg', '.jpeg'}:
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == '.webp':
        encode_param = [cv2.IMWRITE_WEBP_QUALITY, quality]
    # Use a file object so short/disk-full writes raise rather than trusting
    # ndarray.tofile to report the final buffered write on Windows.
    tmp = tempfile.NamedTemporaryFile(dir=target.parent, prefix='.bt-img-', suffix='.part', delete=False)
    try:
        with tmp:
            if ext == '.jxl':
                Image.fromarray(img).save(tmp, format=Image.registered_extensions()[ext],
                                          quality=quality, lossless=quality > 99, effort=jxl_encode_effort)
            else:
                if img.ndim == 3 and img.shape[-1] in (3, 4):
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if img.shape[-1] == 3 else cv2.COLOR_RGBA2BGRA)
                ok, data = cv2.imencode(ext, img, encode_param)
                if not ok or not data.size or tmp.write(memoryview(data)) != data.nbytes:
                    raise OSError(f'图片编码或写入失败：{target}')
        if not osp.getsize(tmp.name):
            raise OSError(f'图片为空：{target}')
        os.replace(tmp.name, target)
    except BaseException:
        try:
            os.unlink(tmp.name)
        except OSError as cleanup:
            LOGGER.warning('未能清理图片临时文件 %s: %s', tmp.name, cleanup)
        raise


def show_img_by_dict(imgdicts):
    for keyname in imgdicts.keys():
        cv2.imshow(keyname, imgdicts[keyname])
    cv2.waitKey(0)

def text_is_empty(text) -> bool:
    if isinstance(text, str):
        if text.strip() == '':
            return True
    if isinstance(text, list):
        for t in text:
            t_is_empty = text_is_empty(t)
            if not t_is_empty:
                return False
        return True    
    elif text is None:
        return True
    
def empty_func(*args, **kwargs):
    return

def _b64encode(x: bytes) -> str:
    return base64.b64encode(x).decode("utf-8")

def img2b64(img):
    """
    Convert a PIL image to a base64-encoded string.
    """
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buffered = io.BytesIO()
    img.save(buffered, format='PNG')
    return _b64encode(buffered.getvalue())

def save_encoded_image(b64_image: str, output_path: str):
    with open(output_path, "wb") as image_file:
        image_file.write(base64.b64decode(b64_image))

def submit_request(url, data, exist_on_exception=True, auth=None, wait_time = 5):
    response = None
    try:
        while True:
            try:
                response = requests.post(url, data=data, auth=auth)
                response.raise_for_status()
                break
            except Exception as e:
                if wait_time > 0:
                    print(traceback.format_exc(), file=sys.stderr)
                    print(f'sleep {wait_time} sec...')
                    time.sleep(wait_time)
                    continue
                else:
                    raise e
    except Exception as e:
        print(traceback.format_exc(), file=sys.stderr)
        if response is not None:
            print('response content: ' + response.text)
        if exist_on_exception:
            exit()
    return response
