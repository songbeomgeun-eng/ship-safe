"""
train.py — YOLO26n을 D-Fire로 전이학습한다. GPU가 있는 PC에서 실행한다.

    python training/train.py --data training/dfire/data.yaml
    python training/train.py --data training/dfire/data.yaml --epochs 1 --fraction 0.01   # 동작 확인용

처음 실행할 때 사전학습 가중치(yolo26n.pt)를 인터넷에서 내려받는다.
"""

from __future__ import annotations
from pathlib import Path
import argparse


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description="화재·연기 모델 학습")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--fraction", type=float, default=1.0, help="학습에 쓸 데이터 비율")
    p.add_argument("--device", default=None, help="예: 0 (첫 번째 GPU), cpu. 생략하면 자동 선택")
    p.add_argument("--name", default="dfire_yolo26n")
    a = p.parse_args(argv)
    if not a.data.exists():
        p.error(f"{a.data}가 없습니다. 먼저 prepare_dfire.py를 실행하세요")

    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(data=str(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, fraction=a.fraction,
                device=a.device, seed=2027, project=str(Path("training/runs").resolve()), name=a.name)
    best = Path(model.trainer.best)
    print(f"학습 완료: {best}")
    print(f"다음: python training/export_onnx.py --weights \"{best}\" --data \"{a.data}\"")
    return best


if __name__ == "__main__":
    main()
