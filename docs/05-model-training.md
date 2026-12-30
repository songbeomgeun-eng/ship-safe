# 5단계: 화재·연기 모델 학습과 ONNX 내보내기

## 현재 상태
**스크립트만 작성했고 실제 학습은 하지 않았다.** 따라서 이 모델의 mAP, 속도 수치는 아직 없다.
테스트는 작은 가짜 데이터와 대역 객체로 데이터 검사와 호출 인자만 확인한다.

## 순서
NVIDIA GPU가 있는 PC를 권장한다.

```bash
pip install -r requirements-train.txt

# 1. D-Fire를 내려받아 압축을 푼 뒤 검사 (https://github.com/gaiasd/DFireDataset)
python training/prepare_dfire.py --source <D-Fire 폴더>

# 2. 짧게 동작 확인 후 본 학습
python training/train.py --data training/dfire/data.yaml --epochs 1 --fraction 0.01
python training/train.py --data training/dfire/data.yaml

# 3. ONNX 내보내기와 변환 전후 mAP50 비교
python training/export_onnx.py --weights training/runs/dfire_yolo26n/weights/best.pt --data training/dfire/data.yaml
```

## 원리
- **전이학습**: 일반 사물로 미리 학습한 YOLO26n에서 시작해 화재·연기만 추가로 가르친다.
- **데이터 분리**: 시험(test) 데이터는 학습과 검증에 쓰지 않는다. 검증용이 없으면 학습 데이터의 10%를 뗀다.
- **클래스 번호 검사**: D-Fire README에는 0번과 1번이 각각 무엇인지 적혀 있지 않다. 기본값은 `0=연기, 1=화재`이며,
  공식 상자 수(화재 14,692, 연기 11,865)와 대소 관계가 맞는지 스크립트가 확인하고 다르면 멈춘다.
- **`nms=False` 내보내기**: 중복 상자를 지우는 뒤처리가 필요 없는 출력(1×N×6)을 쓴다.
  내보낸 뒤 시연 모드의 `OnnxDetector`로 바로 실행해 형식을 확인한다.

## NPU 변환 (개발키트 단계)
Ultralytics 문서 기준으로 x86-64 리눅스에서만 변환할 수 있다. 윈도우에서는 되지 않는다.

```bash
yolo export model=best.pt format=deepx nms=False data=training/dfire/data.yaml
```

같은 문서는 `nms=False`로 변환한 모델의 출력이 원본과 다소 달라질 수 있다고 안내하므로, 장비에서 정확도를 꼭 비교한다.

## 지켜야 할 조건
- Ultralytics와 YOLO26n은 AGPL-3.0이다. 공개 저장소의 라이선스 표기를 팀에서 정해야 한다.
- D-Fire 일부 이미지는 원 제공처의 조건을 따른다. 발표 자료와 저장소에 출처를 적는다.
- 데이터셋, 모델 가중치, 영상은 `.gitignore`로 커밋에서 제외했다.
