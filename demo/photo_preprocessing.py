"""Optional photo processing before the unchanged recipe61 model canvas.

These modes were explored on a single supplied photo. They are user-selected,
not an automatic model promotion or a general accuracy improvement claim.
"""
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from demo.image_input import prepare_line

VERSION = 'PhotoPreprocessing-v1'
MODES = {
    'original': 'Giữ nguyên — ảnh sạch',
    'contrast': 'Tăng tương phản',
    'background': 'Cân bằng nền giấy',
    'blue_ink': 'Cân bằng nền — mực xanh',
    'binary': 'Cân bằng nền + nhị phân hóa',
}


def flatten_background(image):
    image = image.convert('L')
    background = image.filter(ImageFilter.GaussianBlur(max(8, image.height * .06)))
    ratio = np.asarray(image, dtype=np.float32) / np.maximum(np.asarray(background, dtype=np.float32), 1)
    flat = Image.fromarray(np.uint8(np.clip(ratio * 255, 0, 255)))
    return ImageOps.autocontrast(flat, cutoff=1)


def otsu(image):
    histogram = np.asarray(image.convert('L').histogram(), dtype=np.float64)
    probability = histogram / histogram.sum()
    mass = np.cumsum(probability)
    moment = np.cumsum(probability * np.arange(256))
    between = (moment[-1] * mass - moment) ** 2 / np.maximum(mass * (1 - mass), 1e-12)
    threshold = int(between.argmax())
    return image.point(lambda v: 255 if v > threshold else 0)


def prepare_photo_line(image, *, rotation=0, crop=None, invert=False, mode='original'):
    if mode not in MODES:
        raise ValueError('Chế độ xử lý ảnh không hợp lệ.')
    # Use exactly the frozen validation/crop/invert behavior for the baseline.
    original = prepare_line(image, rotation=rotation, crop=crop, invert=invert)
    if mode == 'original':
        return original
    if mode == 'contrast':
        return ImageOps.autocontrast(original, cutoff=1)
    if mode == 'blue_ink':
        color = image.rotate(rotation, expand=True)
        if crop is not None:
            color = color.crop(crop)
        red = color.convert('RGB').getchannel('R')
        if invert:
            red = ImageOps.invert(red)
        return flatten_background(red)
    flattened = flatten_background(original)
    return otsu(flattened) if mode == 'binary' else flattened


def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()
