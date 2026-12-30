# SHIP-SAFE — AI 기반 함정 화재 대응 동적 대피 유도 시스템

5-Deck 가상 함정 Digital Twin 위에서 화재/연기 위험을 실시간으로 전파·예측하고,
안전한 대피경로를 자동으로 재계산해 화면·음성으로 안내하는 해커톤/공모전용 프로토타입입니다.

> ⚠️ **Disclaimer**: 함정 형상·구역 명칭·좌표는 실제 군함의 설계도가 아닌 가상 시뮬레이션
> 데이터입니다. 온도·연기·위험도 수치도 실제 화재공학 기준이 아닌 프로토타입용 근사치입니다.
> 실제 화재를 이용한 테스트는 하지 않으며, 모든 화재는 버튼/코드로 시뮬레이션됩니다.

---

## 이 문서를 먼저 읽어주세요 — 이번 세션에서 실제로 한 일 / 못 한 일

이 프로젝트는 "Phase 1~16 전체를 한 번에 실서비스로 완성해 달라"는 매우 큰 범위의 요청에서
출발했습니다. 아래는 **이 대화(브라우저 기반 sandbox, 인터넷 차단, ESP32 실물 없음)** 안에서
**정직하게 실행·검증까지 마친 부분**과, **코드는 작성했지만 이 세션에서는 실행 검증을 하지
못한 부분**을 구분한 표입니다.

| 구성 요소 | 상태 | 비고 |
|---|---|---|
| `frontend/index.html` (5-Deck Digital Twin, Risk/Route/Voice UI) | ✅ 브라우저에서 직접 동작, JS 문법 검사 통과 | 단독 실행 가능 (더블클릭으로 열기) |
| `backend/ship_layout.py` (그래프 생성 + 검증) | ✅ 이 세션에서 실행·검증 완료 | `validate()` 결과 오류 0건 |
| `backend/risk_engine.py`, `route_engine.py`, `fire_simulation.py` | ✅ 이 세션에서 실행·검증 완료 | 순수 Python + numpy만 사용 |
| `backend/ai_model.py` (로지스틱 회귀, numpy로 직접 학습) | ✅ 이 세션에서 실제로 학습·평가까지 완료 | 아래 "AI 모델" 절 참고 |
| `tests/` (29개 unittest) | ✅ 이 세션에서 실행 → **29/29 통과** | 아래 "테스트 결과" 절 참고 |
| `backend/main.py` (FastAPI) | ✅ 2026-12-30 실제 서버로 실행·검증 | `tests/test_live_server.py` |
| `hardware/esp32/*.ino` | ⚠️ 코드는 완성, **컴파일/업로드 미검증** | 이 세션에 Arduino 툴체인·실물 ESP32가 없습니다 |

즉, **브라우저 프론트엔드와 Route/Risk/AI/시뮬레이션 로직은 실제로 돌아가는 것을 확인했고**,
ESP32 펌웨어는 "실행 가능한 상태로 작성된 코드"이지 "이 세션에서 실행해 본
코드"는 아닙니다. 이 차이를 숨기지 않는 것이 이 README의 목적입니다.

---

## 1. 바로 실행하고 싶다면 — 프론트엔드만

```
frontend/index.html 을 더블클릭해서 브라우저로 엽니다.
```

- 별도 설치/서버 없이 바로 동작합니다 (순수 HTML/CSS/JS 단일 파일).
- 지도를 클릭해 화재를 발생시키거나(🔥 모드), 현재 위치를 지정하거나(📍 모드), 좌표를 조회(🔍 모드)할 수 있습니다.
- Demo 시나리오 5개, Simulation Mode(자동 타임라인 재생)가 포함되어 있습니다.
- 우측 하단 JSON 패널에서 `ship_layout` / 현재 상태 / 위험도 맵 / 경로 결과를 그대로 확인할 수 있습니다.

## 2. 백엔드 로직만 확인하고 싶다면 (FastAPI 없이)

```bash
cd backend
python3 ai_model.py       # AI 모델 학습 + 예측 예시 출력
python3 -c "from ship_layout import ShipGraph; g=ShipGraph(); print(g.validate())"
```

## 3. 테스트 실행

```bash
cd ship-safe
python3 -m unittest discover -s tests -v
```

### 테스트 결과 (2026-12-30, Windows PC에서 실행)

```
Ran 119 tests in 18.228s
OK
```

포함된 테스트:
- `test_route.py` — 화재 없음/화재 회피/다층 우회/경로 차단 후 재계산/No-Route 진단/그래프 검증
- `test_risk.py` — 기본 안전 상태/화재 인접구역 위험도 상승/화재 확정 시 AI 확률과 무관하게 FIRE 강제/원거리 구역 안전 유지
- `test_fire.py` — 화재·연기 추가/제거/연기가 기존 화재를 덮어쓰지 않음/음성 안내가 실제 Route와 일치하는지(섹션 4-2 버그 수정 검증)
- `test_demo_scenario.py` — T=0~30 시연 단계별 상태 변화
- `test_smoke_forecast.py` — 120초 연기 확산 예측/도착 시각 기준 비용/화점 무작위 1,000회에서 화재 노드·폐쇄 간선 통과 0건
- `test_observation.py` — 미관측 구역 보간 (인접 평균, 최대 3회)
- `test_fire_confirm.py` — 15프레임 중 3회 의심·10회 확정, 30초 미검출과 담당자 확인 해제
- `test_video_demo.py` — 영상 입력, 검출기 교체, 카메라 가림, 모의 시연 전체 흐름
- `test_live_server.py` — 실제 서버의 API와 웹 지도 실시간 전송
- `test_dashboard.py` — 잔류 인원(모의), 성능 지표 측정, 입력 영상과 검출 상자
- `test_real_video.py` — 실제 mp4 파일과 onnxruntime 실행 (`requirements-vision.txt` 필요, 없으면 건너뜀)
- `test_training.py` — 데이터셋 검사, 학습·내보내기 호출 인자 (실제 학습은 하지 않음)
- `test_voice_guide.py` — 한국어·영어 구문, 안내 시점, 음성 이어 붙이기

## 녹화 영상 시연 모드

```bash
python backend/serve_demo.py --script data/demo_detections.json          # 웹 지도로 보기 (http://127.0.0.1:8000)
python backend/video_demo.py --script data/demo_detections.json          # 모의 실행 (numpy만 필요)
python tools/make_voice.py                                               # 음성 파일 생성 (윈도우, 최초 1회)
python backend/video_demo.py --script data/demo_detections.json --voice  # 음성 포함
```

실제 영상과 모델을 쓰는 방법은 [docs/04-video-demo.md](docs/04-video-demo.md)에 있습니다.
화재·연기 모델은 아직 학습하지 않았으므로, 모의 실행의 검출 결과는 미리 정한 시간표입니다.

## 단계별 설명 문서
1. [연기 확산 예측과 AI 경로 탐색](docs/01-smoke-forecast-routing.md)
2. [미관측 구역 보간](docs/02-unobserved-interpolation.md)
3. [다중 프레임 화재 판정](docs/03-fire-confirmation.md)
4. [녹화 영상 시연 모드](docs/04-video-demo.md)
5. [모델 학습과 ONNX 내보내기](docs/05-model-training.md)
6. [한국어·영어 음성 안내](docs/06-voice-guidance.md)
7. [웹 지도 연결](docs/07-web-map.md)
8. [잔류 인원(모의), 성능 지표, 입력 영상](docs/08-dashboard.md)

## 4. FastAPI 백엔드 (로컬에서 실행)

```bash
pip install -r requirements.txt
cd backend
uvicorn main:app --reload --port 8000
```

주요 엔드포인트: `GET /api/ship`, `GET /api/state`, `GET /api/risk`, `GET /api/route`,
`POST /api/fire`, `POST /api/smoke`, `POST /api/block`, `POST /api/position`, `POST /api/reset`,
`WS /ws/state` (실시간 브로드캐스트).

---

## 시스템 구조

```
Fire / Sensors (버튼 시뮬레이션 or Mock/ESP32 Sensor)
        ↓
AI Prediction (ai_model.py — numpy 로지스틱 회귀)
        ↓
Risk Engine (risk_engine.py — 화재/연기 확산 근사 + 상태 산출)
        ↓
Safety Rule Engine (risk_engine.evaluate_risk — 확정 화재는 AI와 무관하게 FIRE 강제)
        ↓
Route Engine (route_engine.py — AI 경로 탐색, Safety > Distance)
        ↓
   ┌────┴────┐
   ↓         ↓
  LED       Voice   (frontend: SVG 애니메이션 + Browser TTS / hardware: LedController, VoiceController 인터페이스)
```

**AI와 Rule의 역할 분리(섹션 8/9 대응)**: `ai_model.py`는 화재 확률(0~1)만 "예측"합니다.
실제로 화재가 확정된 Zone(`state.fires`에 등록된 Zone)은 이 확률과 무관하게
`risk_engine.evaluate_risk()`의 Safety Rule이 강제로 `FIRE` 상태로 만듭니다 — AI가 "괜찮다"고
예측해도 확정된 화재는 절대 안전하다고 표시되지 않습니다.

## AI 모델에 대한 솔직한 설명

`ai_model.py`는 규칙을 그대로 흉내 낸 가짜 AI가 아니라, **numpy만으로 직접 구현한 로지스틱
회귀를 실제로 학습시킨 모델**입니다 (외부 ML 라이브러리·인터넷 불필요). 다만:

- 학습에 쓰인 라벨은 실제 화재 실험 데이터가 아니라, "온도·연기·강도가 일정 임계값을 넘으면
  화재로 본다"는 규칙에 12% 노이즈를 섞어 만든 **합성 데이터**입니다.
- 이 세션에서 실제로 학습·평가한 결과: **train accuracy ≈ 0.79, test accuracy ≈ 0.79**
  (`python3 backend/ai_model.py` 로 재현 가능).
- 즉 "AI 예측 단계 ↔ 규칙 기반 안전 확정 단계가 분리된 구조"를 보여주기 위한 교육·데모용
  모델이며, 실제 함정에 적용하려면 실측 센서 데이터로 재학습이 필요합니다.

## 좌표계

- X: 선수(0) → 함미(170)
- Y: 좌현(-) ← 중앙선(0) → 우현(+)
- Z: Deck (1~5, 위로 갈수록 낮은 번호)

## Route Engine

AI 경로 탐색은 120초 후까지의 연기 확산을 예측하고(`smoke_forecast.py`), 각 구역에 **도착할 시각의
예측 농도**로 비용을 정합니다. 간선 비용 = `통과 시간 × (1 + 30 × 도착 시각의 예측 농도)`.
원리와 코드 흐름은 [docs/01-smoke-forecast-routing.md](docs/01-smoke-forecast-routing.md)에 있습니다.
`frontend/index.html`은 웹 시연에서 이 결과를 표시하고, 파일로 직접 열면 자체 JS 계산식을 씁니다.

`FIRE`/`CRITICAL` 상태의 Zone과
`blocked_edges`에 포함된 통로는 이동 불가능하게 처리됩니다(Priority: Safety > Distance).
경로를 찾지 못하면 단순히 "없음"이 아니라, 도달 가능한 화재/위험구역 수·도달 가능한 출구
수·가장 가까운 안전구역까지 알려주는 진단 정보(`NoRouteDiagnosis`)를 함께 반환합니다.

## 이번에 고친 버그 (baseline 코드 대비)

1. **Room/Exit 상태 색상 누락** — 기존 CSS가 `.node-dot.status-*`에만 정의되어 있어 방/출구
   노드는 화재가 나도 시각적으로 표시되지 않던 문제를 `.node-room.status-*`,
   `.node-exit.status-*` 규칙 추가 및 인라인 `fill="transparent"` 제거로 수정했습니다.
2. **음성 안내와 실제 Route 불일치** — 기존에는 Deck 전체 평균 안전도(`bestSide`)로 좌/우를
   추천해 실제 계산된 경로와 다른 방향을 안내할 수 있었습니다. `describe_step()` /
   `build_voice_message()`가 **실제로 계산된 경로의 다음 hop**을 그대로 읽어 안내하도록 수정했고,
   `test_voice_matches_route` 테스트로 일치 여부를 검증합니다.
3. **Dijkstra → AI 경로 탐색**로 전환, Risk Engine에서 AI 예측과 Safety Rule을 명시적으로 분리.

## 이번 라운드 업데이트 (Edge Risk · 방화문 · 실시간 시뮬레이션 · 센서 API)

기존 구조(5-Deck, Node ID 체계, AI 모델, AI 경로 탐색 Route Engine, Web UI)는 그대로 유지하면서
다음을 통합·보완했습니다. 전부 이 세션에서 실행해 검증했습니다(백엔드 29/29 테스트 통과,
Playwright 헤드리스 브라우저로 전체 시뮬레이션 실행 확인).

- **Node Risk / Edge Risk 분리**: `risk_engine.evaluate_edge_risk()` — 통로 자체의 연기 노출
  (smoke_exposure)과 방화문 상태(door_state)를 Node 위험도와 별개로 계산.
- **방화문(Fire Door) 자동 폐쇄**: `risk_engine.compute_door_states()` — 확정 화재(FIRE)에
  인접한 통로만 AUTO_CLOSED 처리. (개발 중 CRITICAL까지 트리거로 넣었더니 AI 확률 기반 위험
  전파가 넓게 퍼져 배 전체가 단절되는 버그를 실제로 재현·발견하고 FIRE 인접으로 좁혀 수정함 —
  아래 "이번에 실제로 잡은 버그" 참고)
- **위험도 0~100 스코어 통일**: 0~29 SAFE / 30~59 CAUTION / 60~79 HIGH / 80~100 CRITICAL,
  고온(≥260℃) 자체만으로도 강제 CRITICAL. 프론트엔드 JS와 backend 모두 동일 기준 사용.
- **화재 실시간 성장**: `fire_simulation.grow_fires()` / frontend `growFires()` — 로그만 찍지
  않고 temperature/smoke/intensity가 실제로 상승하며 Risk Engine에 그대로 반영됨.
- **Simulation Mode 전면 개편**: T=0/5/10/15/20/22/25/30 각 단계가 실제 state 변화(화재 생성 →
  성장 → 방화문 폐쇄 → 경로 재계산 → 도착)를 일으키도록 재작성 (`backend/demo_scenario.py`,
  frontend `SIM_TIMELINE`). oldRoute/newRoute 배열이 실제로 달라지는 것까지 로그로 표시.
- **센서 API**: `POST /api/sensor` 추가 — `{nodeId, temperature, smoke, flame}` 입력을 받아
  flame=True이거나 고온이면 Safety Rule로 확정 화재 처리, 아니면 연기로 처리 후 파이프라인 재계산.
- **Position Provider 인터페이스**: `backend/position_provider.py` — 현재는
  `ManualPositionProvider`, 향후 `UWBPositionProvider`/`BLEPositionProvider`/
  `RFIDPositionProvider`로 교체 가능하도록 인터페이스만 분리(미구현 스텁, 섹션 17 요구사항).
- **ESP32 LED 컨트롤러 TODO 완성**: `ledControllerApplyState()`가 실제로 `/ws/state` JSON을
  파싱해 위험도별 색상 + 추천 경로 GREEN 강조를 반영하도록 구현 (zone↔물리 LED 인덱스 매핑
  테이블만 배선 후 채우면 됨). `communicationSendSensorReading()`이 실제로 `/api/sensor`에 POST.
- **AI 모델 표기 정정**: "센서 데이터 기반 화재 위험 예측 AI 프로토타입"이라는 표현을
  `ai_model.py` 상단에 명시하고, 역할을 "화재 확률 예측"으로 한정한다는 점을 강조.

### 이번에 실제로 잡은 버그 (헤드리스 브라우저/유닛테스트로 재현)

1. **방화문 자동폐쇄 과잉 트리거** — CRITICAL 노드 인접까지 방화문을 닫도록 했더니, 화재 전파
   모델의 확산 반경(그래프 거리 기반 감쇠) 특성상 Deck1~2까지 CRITICAL 판정이 퍼져 계단 접근이
   전부 막히고 그래프 전체가 단절되는 것을 `find_route()`가 `None`을 반환하는 실패 테스트로
   포착. FIRE(확정 화재) 인접으로 트리거를 좁혀 해결.
2. **연기(smoke)가 확정 화재로 오판되던 버그** — `fires` 딕셔너리에 키가 있으면 무조건
   `raw_fire=True`로 처리되어, `add_smoke()`로 넣은 "연기만 있는 구역"까지 Safety Rule에 의해
   강제로 FIRE 상태가 되던 문제. `raw_fire` 플래그를 명시적으로 분리해 수정
   (`test_edge_risk_separate_from_node_risk` 로 검증).
3. **Edge 차단 키 불일치** — 신규 Edge Risk/방화문 로직에서 정렬되지 않은 `edgeId()`를 키로
   써서, 실제 차단 판정에 쓰이는 정렬된 `edgeKey()`(= `state.blockedEdges`/그래프 인접 리스트가
   사용하는 키)와 어긋나 수동 차단·방화문이 반영되지 않을 뻔한 버그를 코드 리뷰 중 발견해 수정.



- `backend/hardware_interfaces.py`의 `ESP32CommunicationProvider`에 실제 HTTP/WebSocket
  클라이언트 코드 구현
- `hardware/esp32/*.ino`를 Arduino IDE/PlatformIO로 컴파일 후 실제 ESP32에 업로드,
  WS2812B LED·온도/연기/화염 센서·DFPlayer Mini 배선
- `ai_model.py`를 실측 센서 로그로 재학습 (현재는 합성 데이터 학습본)
- 금속 함정 구조물에서의 Wi-Fi 신뢰성 문제 해결을 위한 Ethernet/RS-485/CAN 전환 검토

## 알려진 한계 (과장하지 않기 위한 정리)

- "세계 최초" 기술이 아니며, 화재감지·LED 유도·음성 안내·동적 경로 재계산은 기존에도
  존재하는 개념입니다. 이 프로젝트의 차별점은 함정 특화 Multi-Deck 구조 + 좌/중/우 비교 +
  AI 예측/규칙 분리 구조를 하나로 통합했다는 점입니다.
- 온도/연기 확산은 실제 화재공학 시뮬레이션이 아니라 그래프 거리 기반 근사치입니다.
- 개별 승조원 위치추적(RFID/UWB/BLE)은 MVP 범위에 포함하지 않았습니다 (Position Provider
  인터페이스만 열어둠).
