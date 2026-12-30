"""
export_onnx.py — 학습한 모델을 ONNX로 내보내고, 시연 모드의 검출기로 읽히는지 확인한다.

    python training/export_onnx.py --weights training/runs/dfire_yolo26n/weights/best.pt --data training/dfire/data.yaml

--data를 주면 D-Fire 시험 데이터로 변환 전후의 mAP50을 측정해 비교한다.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from detector import INPUT_SIZE, Frame, OnnxDetector  # noqa: E402


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description="ONNX 내보내기")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, help="mAP50을 비교할 data.yaml")
    a = p.parse_args(argv)
    if not a.weights.exists():
        p.error(f"가중치가 없습니다: {a.weights}")

    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    # nms=False: 중복 제거가 필요 없는 출력(1×N×6). 뒤처리가 단순해 PC와 NPU가 같은 형식을 쓴다.
    onnx_path = Path(model.export(format="onnx", imgsz=INPUT_SIZE, nms=False, simplify=True))

    # 출력 형식이나 클래스 이름이 다르면 여기서 오류가 난다.
    OnnxDetector(str(onnx_path)).detect(Frame("check", 0.0, np.zeros((360, 640, 3), dtype=np.uint8)))
    print(f"내보내기 완료, 검출기로 실행 확인: {onnx_path}")

    if a.data:
        before = YOLO(str(a.weights)).val(data=str(a.data), split="test", imgsz=INPUT_SIZE).box.map50
        after = YOLO(str(onnx_path), task="detect").val(data=str(a.data), split="test", imgsz=INPUT_SIZE).box.map50
        print(f"시험 데이터 mAP50 (실측): 변환 전 {before:.3f}, ONNX {after:.3f}, 차이 {after - before:+.3f}")
    return onnx_path


if __name__ == "__main__":
    main()
