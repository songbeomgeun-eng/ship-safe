"""
main.py

FastAPI 기반 SHIP-SAFE 백엔드.

⚠ 중요: 이 파일은 코드로는 완성되어 있으나, 이 대화가 실행되는 샌드박스는
인터넷이 차단되어 있어 `pip install fastapi uvicorn` 을 실행할 수 없었고,
따라서 이 파일 자체를 이 세션에서 직접 실행/검증하지는 못했다.
반면 route_engine.py / risk_engine.py / ai_model.py / fire_simulation.py 는
순수 Python(+numpy)만 사용하므로 이 세션에서 실제로 실행하고 tests/ 로 검증했다.

로컬에서 실행하는 방법:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
"""

from __future__ import annotations
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ship_layout import ShipGraph, build_ship_layout_json, edge_key
from route_engine import evaluate_pipeline, build_voice_message
from fire_simulation import SimulationState
from demo_scenario import DemoScenario
from risk_engine import TEMPERATURE_CRITICAL

app = FastAPI(title="SHIP-SAFE API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

graph = ShipGraph()
sim = SimulationState()
_prev_route_path: Optional[list] = None
_ws_clients: list[WebSocket] = []


class FireInput(BaseModel):
    nodeId: str
    temperature: float = 350
    smoke: float = 70
    intensity: float = 0.8


class SmokeInput(BaseModel):
    nodeId: str
    smoke: float = 55


class BlockInput(BaseModel):
    fromId: str
    toId: str


class PositionInput(BaseModel):
    nodeId: str


class SensorInput(BaseModel):
    """섹션 11: ESP32 등 실제(또는 모의) 센서가 보내는 원시 측정값.
    flame=True 이거나 temperature가 위험 임계값 이상이면 Safety Rule에 의해
    AI 예측과 무관하게 해당 Node가 FIRE/CRITICAL로 강제 처리된다."""
    nodeId: str
    temperature: float
    smoke: float
    flame: bool = False


def _compute_state():
    """섹션 20: frontend가 각자 risk를 재계산하지 않도록, backend가 유일한 authoritative
    상태를 제공한다. evaluate_pipeline() 하나가 AI->Risk->SafetyRule(방화문)->Route 전체를 수행한다."""
    global _prev_route_path
    risk_map, door_states, edge_risk_map, route, diagnosis = evaluate_pipeline(
        graph, sim.fires, sim.current_position, sim.blocked_edges, sim.manual_doors,
    )
    changed = _prev_route_path is not None and (route is None or _prev_route_path != route.path)
    voice = build_voice_message(graph, route, diagnosis, sim.fires, changed)
    _prev_route_path = route.path if route else None
    return risk_map, door_states, edge_risk_map, route, diagnosis, voice


async def _broadcast_state():
    payload = _serialize_state()
    for ws in list(_ws_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            _ws_clients.remove(ws)


def _serialize_state():
    risk_map, door_states, edge_risk_map, route, diagnosis, voice = _compute_state()
    return {
        "currentPosition": sim.current_position,
        "fires": sim.fires,
        "blockedEdges": list(sim.blocked_edges),
        "doorStates": door_states,
        "risk": {nid: r.__dict__ for nid, r in risk_map.items()},
        "edgeRisk": {eid: r.__dict__ for eid, r in edge_risk_map.items()},
        "route": route.__dict__ if route else None,
        "diagnosis": diagnosis.__dict__ if diagnosis else None,
        "voice": voice,
        "log": sim.log[-30:],
        "elapsed": sim.elapsed,
    }


@app.get("/api/ship")
def get_ship():
    return build_ship_layout_json(graph)


@app.get("/api/state")
def get_state():
    return _serialize_state()


@app.get("/api/risk")
def get_risk():
    risk_map, door_states, edge_risk_map, _, _, _ = _compute_state()
    return {"nodeRisk": {nid: r.__dict__ for nid, r in risk_map.items()},
            "edgeRisk": {eid: r.__dict__ for eid, r in edge_risk_map.items()},
            "doorStates": door_states}


@app.get("/api/route")
def get_route():
    _, _, _, route, diagnosis, _ = _compute_state()
    return {"route": route.__dict__ if route else None, "diagnosis": diagnosis.__dict__ if diagnosis else None}


@app.post("/api/fire")
async def post_fire(body: FireInput):
    sim.add_fire(body.nodeId, body.temperature, body.smoke, body.intensity)
    await _broadcast_state()
    return _serialize_state()


@app.post("/api/smoke")
async def post_smoke(body: SmokeInput):
    sim.add_smoke(body.nodeId, body.smoke)
    await _broadcast_state()
    return _serialize_state()


@app.post("/api/sensor")
async def post_sensor(body: SensorInput):
    """섹션 11 파이프라인: ESP32(또는 Mock) 센서 -> AI Prediction -> Risk Engine
    -> Safety Rule -> Route Engine -> WebSocket 브로드캐스트.
    flame=True 이거나 온도가 임계값 이상이면 Safety Rule Override로 확정 화재 처리한다."""
    if body.flame or body.temperature >= TEMPERATURE_CRITICAL:
        sim.add_fire(body.nodeId, temperature=body.temperature, smoke=body.smoke, intensity=0.9)
    else:
        sim.add_smoke(body.nodeId, smoke=body.smoke, temperature=body.temperature)
    await _broadcast_state()
    return _serialize_state()


@app.post("/api/block")
async def post_block(body: BlockInput):
    sim.block_edge(edge_key(body.fromId, body.toId))
    await _broadcast_state()
    return _serialize_state()


@app.post("/api/position")
async def post_position(body: PositionInput):
    sim.set_position(body.nodeId)
    await _broadcast_state()
    return _serialize_state()


@app.post("/api/reset")
async def post_reset():
    sim.reset()
    await _broadcast_state()
    return _serialize_state()


@app.post("/api/demo/run")
async def run_demo():
    """섹션 19/23: 'Demo 버튼 하나'로 T=0~30 전체 시나리오를 한 번에 실행하고,
    각 단계의 실제 상태 변화(oldRoute/newRoute 포함)를 반환한다."""
    demo = DemoScenario(graph)
    stages = demo.run_full_demo()
    global sim, _prev_route_path
    sim = demo.sim
    _prev_route_path = stages[-1].route_path
    await _broadcast_state()
    return {"stages": [s.__dict__ for s in stages], "finalState": _serialize_state()}


@app.websocket("/ws/state")
async def ws_state(websocket: WebSocket):
    """실시간 상태 브로드캐스트 (Real-time Communication, 섹션 11/24)."""
    await websocket.accept()
    _ws_clients.append(websocket)
    try:
        await websocket.send_json(_serialize_state())
        while True:
            await websocket.receive_text()  # keep-alive ping 용도
    except WebSocketDisconnect:
        if websocket in _ws_clients:
            _ws_clients.remove(websocket)
