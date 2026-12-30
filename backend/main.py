"""
main.py

FastAPI 기반 SHIP-SAFE 백엔드.

/api/*와 /ws/state는 버튼·센서 입력 시뮬레이션, /api/live/*와 /ws/live는 카메라 시연 모드다.
시연 모드는 serve_demo.py로 실행했을 때만 켜진다.

로컬에서 실행하는 방법:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import asyncio

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from ship_layout import ShipGraph, build_ship_layout_json, edge_key
from route_engine import evaluate_pipeline, build_voice_message
from fire_simulation import SimulationState
from demo_scenario import DemoScenario
from live_demo import LiveDemo, json_safe
from risk_engine import TEMPERATURE_CRITICAL

app = FastAPI(title="SHIP-SAFE API", version="0.2.0")
# 웹 화면을 이 서버가 직접 제공하므로 다른 사이트의 접근(CORS)은 허용하지 않는다.
# 허용하면 브라우저에 열린 다른 페이지가 화재 해제 같은 조작을 보낼 수 있다.
INDEX_HTML = Path(__file__).resolve().parents[1] / "frontend" / "index.html"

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
    return json_safe({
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
    })


@app.get("/api/ship")
def get_ship():
    return build_ship_layout_json(graph)


@app.get("/api/state")
def get_state():
    return _serialize_state()


@app.get("/api/risk")
def get_risk():
    risk_map, door_states, edge_risk_map, _, _, _ = _compute_state()
    return json_safe({"nodeRisk": risk_map, "edgeRisk": edge_risk_map, "doorStates": door_states})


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


# ---------------- 카메라 시연 모드 (serve_demo.py로 실행) ----------------

live: Optional[LiveDemo] = None
_live_clients: dict[asyncio.Queue, asyncio.AbstractEventLoop] = {}


def publish_live(payload: dict) -> None:
    """작업 스레드에서 호출된다. 각 브라우저에는 가장 최신 상태만 남긴다."""
    def put(q: asyncio.Queue):
        while not q.empty():
            q.get_nowait()
        q.put_nowait(payload)
    for q, loop in list(_live_clients.items()):
        try:
            loop.call_soon_threadsafe(put, q)
        except RuntimeError:        # 서버가 종료되는 중
            pass


class NodeInput(BaseModel):
    nodeId: str


def _live() -> LiveDemo:
    if live is None:
        raise HTTPException(409, "시연 모드가 아닙니다. serve_demo.py로 실행하세요.")
    return live


# 조작 요청은 모두 JSON 본문을 받는다. 다른 사이트의 단순 폼 전송으로는 호출할 수 없게 하기 위해서다.
class Empty(BaseModel):
    pass


@app.get("/")
def index():
    return FileResponse(INDEX_HTML)


@app.post("/api/live/start")
def live_start(_: Empty):
    _live().start()
    return {"ok": True}


@app.post("/api/live/stop")
def live_stop(_: Empty):
    _live().stop()
    return {"ok": True}


@app.post("/api/live/ack")
def live_ack(body: NodeInput):
    """담당자의 화재 해제 확인. 30초 연속 미검출 조건은 서버가 다시 검사한다."""
    demo = _live()
    if not demo.running:
        raise HTTPException(409, "시연이 실행 중이 아닙니다.")
    try:
        demo.acknowledge(body.nodeId)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True}


@app.post("/api/live/position")
def live_position(body: NodeInput):
    try:
        _live().set_position(body.nodeId)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True}


@app.get("/api/live/frames")
def live_frames():
    """입력 영상과 검출 상자. 저장하지 않으며, 서버를 실행한 컴퓨터의 브라우저에만 보인다."""
    return JSONResponse(json_safe(_live().frames()), headers={"Cache-Control": "no-store"})


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    await websocket.accept()
    if live is None:
        await websocket.send_json({"available": False})
        await websocket.close()
        return
    q: asyncio.Queue = asyncio.Queue()
    _live_clients[q] = asyncio.get_running_loop()
    q.put_nowait(live.payload)

    async def send():
        while True:
            await websocket.send_json(await q.get())

    async def watch_disconnect():
        while True:
            await websocket.receive_text()

    tasks = [asyncio.create_task(send()), asyncio.create_task(watch_disconnect())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if not isinstance(task.exception(), (WebSocketDisconnect, RuntimeError)):
                task.result()
    finally:
        for task in tasks:
            task.cancel()
        del _live_clients[q]
