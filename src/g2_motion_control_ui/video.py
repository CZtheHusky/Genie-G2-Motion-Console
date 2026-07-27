from __future__ import annotations

import io
from typing import Any

from PIL import Image, ImageDraw
import numpy as np

from g2_common.vision import ImageFrame


def frame_to_jpeg(frame: ImageFrame) -> bytes:
    if _is_empty_frame(frame):
        return placeholder_jpeg("no camera frame")
    try:
        if _is_encoded_jpeg(frame):
            return _encoded_jpeg_bytes(frame.data)
        return image_frame_to_jpeg(frame)
    except Exception as exc:
        return placeholder_jpeg(f"unsupported frame: {_frame_debug(frame)} {exc}")


def image_frame_to_jpeg(frame: ImageFrame, quality: int = 82) -> bytes:
    if _is_encoded_jpeg(frame):
        return _encoded_jpeg_bytes(frame.data)
    return rgb_to_jpeg(_frame_to_rgb_array(frame), quality=quality)


def placeholder_jpeg(text: str) -> bytes:
    image = Image.new("RGB", (960, 540), (24, 28, 34))
    draw = ImageDraw.Draw(image)
    draw.text((28, 28), text[:180], fill=(230, 235, 240))
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=80)
    return output.getvalue()


def bgr_to_jpeg(image_bgr: np.ndarray, quality: int = 82) -> bytes:
    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected BGR image shape HxWx3, got {image.shape}")
    return rgb_to_jpeg(image[:, :, ::-1], quality=quality)


def rgb_to_jpeg(image_rgb: np.ndarray, quality: int = 82) -> bytes:
    image = Image.fromarray(_jpeg_compatible_rgb(image_rgb), mode="RGB")
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=int(quality))
    return output.getvalue()


def _frame_to_rgb_array(frame: ImageFrame) -> np.ndarray:
    encoding = _encoding_text(frame.encoding)
    image = _frame_to_numpy(frame, encoding)
    if image.ndim == 2:
        return np.repeat(_jpeg_compatible_mono(image)[:, :, None], 3, axis=2)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected image shape HxWx3 or HxW, got {image.shape}")
    if "bgr" in encoding:
        return image[:, :, ::-1]
    if "rgb" in encoding:
        return image
    raise ValueError(f"unsupported color encoding for preview/save: {frame.encoding}")


def _frame_to_numpy(frame: ImageFrame, encoding: str) -> np.ndarray:
    if isinstance(frame.data, np.ndarray):
        image = frame.data
    else:
        dtype = np.uint16 if "16" in encoding else np.uint8
        image = np.frombuffer(frame.data, dtype=dtype)
    if image.ndim > 1:
        return image
    channels = _channels(encoding, frame.encoding)
    if channels == 1:
        return image.reshape((frame.height, frame.width))
    return image.reshape((frame.height, frame.width, channels))


def _jpeg_compatible_rgb(image_rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected RGB image shape HxWx3, got {image.shape}")
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image)
    if image.dtype == np.uint16:
        return _scale_to_uint8(image)
    return np.clip(image, 0, 255).astype(np.uint8)


def _jpeg_compatible_mono(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image)
    if image.dtype == np.uint16:
        return _scale_to_uint8(image)
    return np.clip(image, 0, 255).astype(np.uint8)


def _scale_to_uint8(image: np.ndarray) -> np.ndarray:
    max_value = float(np.max(image))
    if max_value <= 0.0:
        return np.zeros(image.shape, dtype=np.uint8)
    return np.clip(image.astype(np.float32) * (255.0 / max_value), 0, 255).astype(np.uint8)


def _is_empty_frame(frame: ImageFrame) -> bool:
    data = frame.data
    if isinstance(data, np.ndarray):
        return data.size == 0
    return len(data) == 0


def _is_encoded_jpeg(frame: ImageFrame) -> bool:
    encoding = _encoding_text(frame.encoding)
    if "jpeg" in encoding or "jpg" in encoding:
        return True
    data = frame.data
    if isinstance(data, np.ndarray):
        flat = data.reshape(-1)
        return len(flat) >= 2 and int(flat[0]) == 0xFF and int(flat[1]) == 0xD8
    return len(data) >= 2 and data[0] == 0xFF and data[1] == 0xD8


def _encoded_jpeg_bytes(data: bytes | np.ndarray) -> bytes:
    if isinstance(data, np.ndarray):
        return np.asarray(data, dtype=np.uint8).reshape(-1).tobytes()
    return bytes(data)


def _channels(encoding: str, original_encoding: object) -> int:
    if any(token in encoding for token in ("rgb", "bgr")):
        return 3
    if any(token in encoding for token in ("mono", "gray", "8uc1", "16uc1")):
        return 1
    raise ValueError(f"unsupported image encoding: {original_encoding}")


def _encoding_text(encoding: object) -> str:
    parts = [str(encoding), repr(encoding), type(encoding).__name__]
    for attr in ("name", "value"):
        value = getattr(encoding, attr, None)
        if value is not None:
            parts.append(str(value))
            parts.append(repr(value))
    return " ".join(parts).lower()


def _frame_debug(frame: ImageFrame) -> str:
    encoding = frame.encoding
    return (
        f"encoding(str={encoding!s}, repr={encoding!r}, "
        f"type={type(encoding).__name__}, name={getattr(encoding, 'name', None)!r}, "
        f"value={getattr(encoding, 'value', None)!r}), "
        f"size={frame.width}x{frame.height}"
    )


def multipart_frame(jpeg: bytes) -> bytes:
    return b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"


def pose_payload(pose: Any) -> dict[str, Any]:
    return pose.to_dict()
