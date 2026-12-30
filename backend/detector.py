"""
detector.py

화재·연기 검출기 인터페이스. 나머지 코드는 Detector.detect()만 알면 되므로
모의 / PC(ONNX) / NPU(DEEPX) 검출기를 바꿔 끼워도 판정·경로 코드는 달라지지 않는다.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import ast

import numpy as np

try:
    import cv2
except ImportError:     # 모의 실행과 시험은 numpy만으로 동작해야 한다
    cv2 = None

FIRE, SMOKE = "fire", "smoke"
MIN_CONFIDENCE = 0.25       # 검출로 인정하는 최소 신뢰도 (가정값. 학습 후 시험 데이터로 조정)
INPUT_SIZE = 640


@dataclass
class Frame:
    camera: str                         # 카메라가 보는 구역의 Node ID
    t: float                            # 영상 시작부터의 시각(초)
    image: Optional[np.ndarray] = None  # H×W×3, RGB, uint8. None이면 영상 없음


@dataclass
class Detection:
    label: str                                  # "fire" | "smoke"
    confidence: float
    box: Tuple[float, float, float, float]      # x1, y1, x2, y2 (화면 크기를 1로 본 비율)


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: Frame) -> List[Detection]:
        raise NotImplementedError


class ScriptedDetector(Detector):
    """모의 검출기. 영상을 보지 않고 정해 둔 시간표대로 결과를 낸다.
    모델 학습 전에 판정·경로·음성 흐름을 확인하는 용도이며, 검출 성능의 근거가 될 수 없다."""

    def __init__(self, events: Dict[str, List[dict]]):
        self.events = events

    def detect(self, frame: Frame) -> List[Detection]:
        return [Detection(e["label"], e.get("confidence", 1.0), tuple(e["box"]))
                for e in self.events.get(frame.camera, []) if e["from"] <= frame.t < e["to"]]


# ---------------- ONNX 모델용 전처리·후처리 ----------------

def _resize_numpy(image: np.ndarray, nw: int, nh: int) -> np.ndarray:
    """양선형 축소. OpenCV가 없을 때만 쓴다 (결과는 cv2.resize와 같지만 느리다)."""
    h, w = image.shape[:2]

    def axis(n_out, n_in):      # 두 이웃 픽셀과 가중치
        pos = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
        lo = pos.astype(int)
        return lo, np.minimum(lo + 1, n_in - 1), (pos - lo).astype(np.float32)

    y0, y1, fy = axis(nh, h)
    x0, x1, fx = axis(nw, w)
    fx, fy = fx[None, :, None], fy[:, None, None]
    top = image[y0][:, x0] * (1 - fx) + image[y0][:, x1] * fx
    bottom = image[y1][:, x0] * (1 - fx) + image[y1][:, x1] * fx
    return np.rint(top * (1 - fy) + bottom * fy).astype(np.uint8)


def letterbox(image: np.ndarray, size: int = INPUT_SIZE):
    """가로세로 비율을 유지해 size×size로 줄이고 남는 곳을 회색(114)으로 채운다.
    반환: (결과 이미지, 배율, 왼쪽 여백, 위쪽 여백)"""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))

    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if cv2 else _resize_numpy(image, nw, nh)
    left, upper = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[upper:upper + nh, left:left + nw] = resized
    return canvas, scale, left, upper


def decode_rows(output: np.ndarray, names: Sequence[str], image_shape, scale: float, left: int, upper: int,
                min_confidence: float = MIN_CONFIDENCE) -> List[Detection]:
    """[x1, y1, x2, y2, 신뢰도, 클래스] 행(모델 입력 픽셀 기준)을 원본 화면 비율로 바꾼다.
    중복 제거(NMS)가 필요 없는 형식(export의 nms=False)만 받는다."""
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 6:
        raise ValueError(f"지원하지 않는 출력 형식 {output.shape}: training/export_onnx.py로 다시 내보내세요 (필요: 1×N×6)")
    h, w = image_shape[:2]
    result = []
    for x1, y1, x2, y2, conf, cls in output[0]:
        if conf < min_confidence:
            continue
        box = np.clip([(x1 - left) / scale / w, (y1 - upper) / scale / h,
                       (x2 - left) / scale / w, (y2 - upper) / scale / h], 0.0, 1.0)
        result.append(Detection(names[int(cls)], float(conf), tuple(float(v) for v in box)))
    return result


def _check_names(names: Sequence[str]) -> List[str]:
    names = [n.lower() for n in names]
    if not {FIRE, SMOKE} <= set(names):
        raise ValueError(f"모델 클래스에 fire와 smoke가 모두 있어야 합니다: {names}")
    return names


class OnnxDetector(Detector):
    """PC용. onnxruntime으로 ONNX 모델을 실행한다."""

    def __init__(self, model_path: str, session=None):
        if session is None:
            import onnxruntime      # 이 검출기를 쓸 때만 필요하다
            session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.session = session
        self.input_name = session.get_inputs()[0].name
        # Ultralytics는 클래스 이름을 {0: 'smoke', 1: 'fire'} 꼴의 문자열로 모델에 저장한다.
        meta = session.get_modelmeta().custom_metadata_map
        if "names" not in meta:
            raise ValueError("모델에 클래스 이름이 없습니다. training/export_onnx.py로 내보낸 모델을 쓰세요.")
        names = ast.literal_eval(meta["names"])
        self.names = _check_names([names[i] for i in sorted(names)])

    def detect(self, frame: Frame) -> List[Detection]:
        canvas, scale, left, upper = letterbox(frame.image)
        x = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]    # 1×3×640×640
        output = self.session.run(None, {self.input_name: x})[0]
        return decode_rows(output, self.names, frame.image.shape, scale, left, upper)


class DeepxDetector(Detector):
    """개발키트용. DEEPX 모델 폴더(*_deepx_model)를 Ultralytics와 DX-RT로 NPU에서 실행한다.
    ⚠ 개발키트가 없어 실행 검증을 하지 못했다. 키트를 받으면 PC 결과와 비교해야 한다."""

    def __init__(self, model_dir: str, model=None):
        if model is None:
            from ultralytics import YOLO    # 이 검출기를 쓸 때만 필요하다
            model = YOLO(model_dir, task="detect")
        self.model = model

    def detect(self, frame: Frame) -> List[Detection]:
        bgr = frame.image[..., ::-1]        # Ultralytics는 numpy 입력을 BGR로 해석한다
        r = self.model(np.ascontiguousarray(bgr), conf=MIN_CONFIDENCE, verbose=False)[0]
        names = _check_names([r.names[i] for i in sorted(r.names)])
        return [Detection(names[int(c)], float(p), tuple(float(v) for v in box))
                for box, p, c in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
