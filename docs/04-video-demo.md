# 4단계: 녹화 영상 시연 모드와 교체 가능한 검출기

## 한 줄 설명
녹화 영상을 카메라처럼 읽어 **검출 → 화재 판정 → 보간 → 확산 예측 → AI 경로 탐색**을 한 번에 돌린다.
검출기만 갈아 끼우면 PC와 NPU에서 같은 코드가 동작한다.

## 실행

```bash
# 모의 실행: 영상과 모델 없이 흐름만 확인 (numpy만 필요)
python backend/video_demo.py --script data/demo_detections.json

# 녹화 영상 + PC 모델
pip install -r requirements-vision.txt
python backend/video_demo.py --camera D3_1_C=cam1.mp4 --camera D3_3_C=cam2.mp4 --detector onnx --model best.onnx
```

- `--camera 구역=파일`: 그 카메라가 보는 구역을 지정한다. 여러 번 쓸 수 있다.
- `--position 구역`: 대피자의 현재 위치 (기본 `D3_2_C`)
- `--ack 구역@초`: 담당자가 해제를 누르는 시각
- `--realtime`: 영상 속도에 맞춰 실행

## 코드 흐름
1. `video_source.py`: 영상을 초당 10장으로 줄여 `Frame`으로 내보낸다.
2. `detector.py`: `Detector.detect(frame)`이 화재·연기 상자를 돌려준다.
3. `camera_monitor.py`: 구역별 판정과 연기 농도를 모아 `evaluate_pipeline()`을 호출한다.
4. `video_demo.py`: 여러 카메라를 시간순으로 합치고, 판정이나 경로가 바뀔 때 출력한다.

| 검출기 | 용도 | 확인 상태 |
|---|---|---|
| `ScriptedDetector` | 모의. 정해 둔 시간표대로 결과를 낸다 | 실행 확인 |
| `OnnxDetector` | PC. onnxruntime | 실제 onnxruntime 실행 확인 (시험용 모델). 학습한 화재 모델은 미실행 |
| `DeepxDetector` | 개발키트 NPU. Ultralytics + DX-RT | 대역 객체로 변환만 확인. 실제 장비 미실행 |

## 정해 둔 규칙
- **화재 확정에는 '화재' 검출만 센다.** 흘러온 연기까지 화재로 세면 지나갈 수 있는 길이 막힌다. 연기는 농도로 반영한다.
- **연기 농도** = 연기 상자가 화면에서 차지하는 비율의 최근 15프레임 평균 (가정. 축소 모형에서 보정 필요)
- **의심 구역**은 농도를 최소 0.3으로 본다. 비용이 10배가 되어 다른 길이 있으면 돌아간다 (가정값).
- **가려진 카메라**: 화면이 거의 한 가지 밝기이고 검출도 없으면 미관측으로 처리해 주변 값으로 추정한다 (기준은 가정값).
- 확정 화재 구역의 온도는 카메라로 알 수 없어 상온으로 적는다. 화재 여부는 온도가 아니라 판정 결과로 정한다.

## 검증
- `tests/test_video_demo.py`: 검출기 교체, 카메라 가림, 모의 시연 전체 흐름 (numpy만 필요)
- `tests/test_real_video.py`: 실제 mp4 파일 2개(30fps, 25fps)를 읽어 onnxruntime으로 돌리고 화재 확정, 우회 안내,
  카메라 가림까지 확인한다. 영상은 만들어 낸 색 화면이고 모델은 '붉으면 화재'라고 답하는 시험용이므로
  **검출 성능의 근거가 아니다.** `requirements-vision.txt`가 없으면 건너뛴다.

## 한계
- 의심 단계에서도 비용이 바뀌므로 짧은 오탐에 경로가 잠깐 바뀌었다 돌아올 수 있다. 제안서 3-5의
  '비용 개선폭이 임계값을 넘을 때만 갱신' 규칙은 아직 없다.
- 인원 검출과 NPU 추론 스케줄러(핵심 기술 4)는 포함하지 않았다.
- 이 명령의 결과는 터미널에 출력된다. 웹 지도로 보려면 [7단계](07-web-map.md)를 따른다.
