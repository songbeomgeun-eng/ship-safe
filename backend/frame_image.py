"""
frame_image.py

입력 영상 한 장을 브라우저가 그릴 수 있는 data URL로 바꾼다. 파일로 저장하지 않는다.
"""

from __future__ import annotations
import base64
import struct
import zlib

import numpy as np

from detector import cv2

MAX_WIDTH = 480


def _png(rgb: np.ndarray) -> bytes:
    """OpenCV 없이 만드는 PNG. 작은 모의 화면에만 쓴다."""
    h, w = rgb.shape[:2]
    rows = b"".join(b"\0" + row.tobytes() for row in rgb)      # 줄마다 필터 없음(0) 표시

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def data_url(rgb: np.ndarray) -> str:
    if cv2 is None:
        kind, data = "png", _png(rgb)
    else:
        h, w = rgb.shape[:2]
        if w > MAX_WIDTH:
            rgb = cv2.resize(rgb, (MAX_WIDTH, max(1, round(h * MAX_WIDTH / w))), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise ValueError("영상을 JPEG로 바꾸지 못했습니다")
        kind, data = "jpeg", buffer.tobytes()
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()
