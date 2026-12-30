"""
video_source.py

녹화 영상 또는 모의 화면을 초당 10프레임의 Frame으로 바꿔 준다.
"""

from __future__ import annotations
from typing import Iterator, Sequence, Tuple

import numpy as np

from detector import Frame

SAMPLE_FPS = 10.0       # 제안서의 카메라당 화재 검출 주기


def video_frames(camera: str, path: str, capture=None) -> Iterator[Frame]:
    """녹화 영상을 읽어 0.1초마다 한 장씩 내보낸다. 원본이 10fps보다 느리면 있는 프레임만 쓴다."""
    if capture is None:
        import cv2      # 녹화 영상을 쓸 때만 필요하다
        capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise FileNotFoundError(f"영상을 열 수 없습니다: {path}")
    try:
        fps = capture.get(5)        # cv2.CAP_PROP_FPS
        if not fps or fps <= 0:
            raise ValueError(f"영상의 초당 프레임 수를 알 수 없습니다: {path}")
        index, sent = 0, 0
        while capture.grab():       # grab은 디코딩을 건너뛰므로 쓰지 않을 프레임을 빠르게 넘긴다
            t = index / fps
            index += 1
            if t + 1e-9 < sent / SAMPLE_FPS:
                continue
            ok, bgr = capture.retrieve()
            sent += 1
            yield Frame(camera, round(t, 3), np.ascontiguousarray(bgr[..., ::-1]) if ok else None)
    finally:
        capture.release()


def simulated_frames(camera: str, duration: float,
                     blocked: Sequence[Tuple[float, float]] = ()) -> Iterator[Frame]:
    """영상 없이 흐름만 확인할 때 쓰는 모의 화면(잡음). blocked 구간은 카메라가 가려진 것으로 본다."""
    noise = np.random.default_rng(0).integers(0, 256, (36, 64, 3), dtype=np.uint8)
    for i in range(round(duration * SAMPLE_FPS)):
        t = i / SAMPLE_FPS
        yield Frame(camera, t, None if any(a <= t < b for a, b in blocked) else noise)
