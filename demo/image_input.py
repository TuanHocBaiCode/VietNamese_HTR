"""In-memory input handling; the model canvas matches recipe 61 exactly."""
from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000


def open_upload(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Chọn ảnh có dung lượng từ 1 byte đến 10 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in ('PNG', 'JPEG', 'WEBP', 'BMP'):
                    raise ValueError('Định dạng được hỗ trợ: PNG, JPG, JPEG, WEBP, BMP.')
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError('Ảnh quá lớn. Hãy cắt vùng dòng chữ, tối đa 16 triệu pixel.')
                source = ImageOps.exif_transpose(source)
                rgba = source.convert('RGBA')
                white = Image.new('RGBA', rgba.size, 'white')
                white.alpha_composite(rgba)
                return white.convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError('Không đọc được ảnh. Hãy chọn một ảnh PNG/JPG hợp lệ.') from exc


def prepare_line(image: Image.Image, *, rotation=0, crop=None, invert=False) -> Image.Image:
    if rotation not in (0, 90, 180, 270):
        raise ValueError('Góc xoay không hợp lệ.')
    image = image.rotate(rotation, expand=True)
    if crop is not None:
        left, top, right, bottom = crop
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
            raise ValueError('Vùng cắt phải nằm trong ảnh và có chiều rộng, chiều cao lớn hơn 0.')
        image = image.crop(crop)
    if image.width < 8 or image.height < 8:
        raise ValueError('Vùng chữ quá nhỏ; cần ít nhất 8 × 8 pixel.')
    image = image.convert('L')
    return ImageOps.invert(image) if invert else image


def model_canvas(image: Image.Image) -> Image.Image:
    image = image.convert('L')
    scale = min(64 / image.height, 1024 / image.width)
    width = max(1, min(1024, round(image.width * scale)))
    height = max(1, min(64, round(image.height * scale)))
    resized = image.resize((width, height), Image.Resampling.BICUBIC)
    canvas = Image.new('L', (1024, 64), 255)
    canvas.paste(resized, (0, (64 - height) // 2))
    return canvas


def model_array(image: Image.Image) -> np.ndarray:
    return np.asarray(model_canvas(image), dtype=np.float32).copy()[None, None] / 255
