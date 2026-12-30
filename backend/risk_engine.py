"""
risk_engine.py

Fire/Smoke Propagation + Risk Engine + Safety Rule Engine.

파이프라인:
    화재 입력(fire_simulation)
        -> propagate_fire_environment()   [화재/연기/온도 확산 근사]
        -> ai_model.predict_fire_probability()  [AI 예측: "센서 데이터 기반 화재 위험 예측 AI 프로토타입"]
        -> evaluate_risk()                [Safety Rule Engine: 확정 화재는 AI와 무관하게 강제 처리]
        -> RiskResult (route_engine이 소비)

위험도 기준 (0~100 risk_score, 코드 전체에서 이 기준을 일관되게 사용한다):
    0~29   : SAFE   (내부 상태명 LOW)
    30~59  : CAUTION(내부 상태명 MEDIUM)
    60~79  : HIGH
    80~100 : CRITICAL
    실제 화재 확정(raw_fire) 시에는 위 점수와 무관하게 무조건 FIRE로 강제한다.

주의: temperature/smoke 확산 계산과 임계값은 실제 화재공학 기준이 아니라
프로토타입 시뮬레이션용 근사치다. AI 모델은 "화재 발생 가능성/위험도 예측"까지만
담당하며, 최종 통행 가능 여부는 이 파일의 Safety Rule이 강제로 결정한다
(AI Prediction + Rule-based Safety Override 구조, AI가 최종 결정을 독점하지 않음).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import heapq

from ship_layout import ShipGraph
import ai_model

STATUS_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL", "FIRE"]
STATUS_COST = {"LOW": 0, "MEDIUM": 5, "HIGH": 15, "CRITICAL": float("inf"), "FIRE": float("inf")}
STATUS_LABEL_KO = {"LOW": "SAFE", "MEDIUM": "CAUTION", "HIGH": "HIGH", "CRITICAL": "CRITICAL", "FIRE": "FIRE"}
# LED_STATE: 웹 UI와 ESP32 펌웨어가 동일하게 참조하는 단일 상태 데이터 구조 (섹션 16).
LED_STATE = {"LOW": "GREEN", "MEDIUM": "YELLOW", "HIGH": "ORANGE", "CRITICAL": "RED", "FIRE": "RED_FLASH"}

# 스코어(0~100) 구간 경계값. 이 상수만 바꾸면 코드 전체(Node/Edge 공통)에 일관되게 반영된다.
SCORE_CAUTION = 30
SCORE_HIGH = 60
SCORE_CRITICAL = 80

# smoke(%) 기준 Edge 통행 임계값 (섹션 10: 화재가 없어도 연기만으로 통로를 막을 수 있어야 한다).
EDGE_SMOKE_CAUTION = 40
EDGE_SMOKE_BLOCK = 75


def score_to_status(score: float) -> str:
    if score >= SCORE_CRITICAL:
        return "CRITICAL"
    if score >= SCORE_HIGH:
        return "HIGH"
    if score >= SCORE_CAUTION:
        return "MEDIUM"
    return "LOW"


def led_state_for(status: str) -> str:
    return LED_STATE.get(status, "GREEN")


@dataclass
class RiskResult:
    node_id: str
    temperature: float
    smoke: float
    intensity: float
    distance: float
    fire_probability: float
    risk_score: float   # 0~100, 코드 전체에서 사용하는 단일 기준
    status: str
    rule_forced: bool  # True면 Safety Rule이 AI 예측과 무관하게 상태를 강제한 것


@dataclass
class EdgeRiskResult:
    edge_id: str
    a: str
    b: str
    smoke_exposure: float      # 두 Node의 연기 농도 평균
    temperature_exposure: float
    door_state: str            # OPEN | CLOSED | AUTO_CLOSED
    blocked: bool               # door CLOSED/AUTO_CLOSED 이거나 연기 임계값 초과 시 True
    edge_cost: float            # A* 에 더해지는 통로 자체의 위험 비용


def _dijkstra_from(graph: ShipGraph, sources: List[str]) -> Dict[str, float]:
    dist = {nid: float("inf") for nid in graph.nodes}
    pq = []
    for s in sources:
        dist[s] = 0.0
        heapq.heappush(pq, (0.0, s))
    visited = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        for v, w, _ in graph.adjacency[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def propagate_fire_environment(graph: ShipGraph, fires: Dict[str, dict]) -> Dict[str, dict]:
    """각 화재로부터의 그래프 거리를 이용해 온도/연기를 거리 감쇠로 근사 전파한다."""
    per_fire_dist = {fid: _dijkstra_from(graph, [fid]) for fid in fires}
    env: Dict[str, dict] = {}
    for nid in graph.nodes:
        if nid in fires:
            f = fires[nid]
            env[nid] = {**f, "distance": 0.0, "raw_fire": f.get("raw_fire", True)}
            continue
        temperature, smoke, intensity, min_dist = 22.0, 0.0, 0.0, float("inf")
        for fid, f in fires.items():
            d = per_fire_dist[fid][nid]
            min_dist = min(min_dist, d)
            decay = max(0.0, 1 - d / 90)
            temperature += (f["temperature"] - 22) * decay
            smoke += f["smoke"] * decay
            intensity = max(intensity, f["intensity"] * decay)
        env[nid] = {
            "temperature": round(temperature),
            "smoke": round(min(smoke, 100)),
            "intensity": round(intensity, 2),
            "distance": min_dist,
            "raw_fire": False,
        }
    return env


def observed_environment(graph: ShipGraph, fires: Dict[str, dict], smoke: Dict[str, float]) -> Dict[str, dict]:
    """카메라 관측 모드의 환경값. 연기는 관측·보간한 농도(0~1)를 그대로 쓴다.
    카메라로는 온도를 알 수 없으므로 확정 화재 노드가 아닌 곳의 온도를 꾸며내지 않고 상온으로 둔다."""
    dist = _dijkstra_from(graph, list(fires))
    env: Dict[str, dict] = {}
    for nid in graph.nodes:
        if nid in fires:
            env[nid] = {**fires[nid], "distance": 0.0, "raw_fire": fires[nid].get("raw_fire", True)}
        else:
            env[nid] = {"temperature": 22.0, "smoke": round(100 * smoke.get(nid, 0.0), 1),
                        "intensity": 0.0, "distance": dist[nid], "raw_fire": False}
    return env


# 고온 자체만으로도 강제 위험 처리하는 임계값 (섹션 5: temperature >= 위험 기준이면 통과 불가).
TEMPERATURE_CRITICAL = 260.0  # °C, 프로토타입용 근사 임계값


def evaluate_risk(node_id: str, env_entry: dict) -> RiskResult:
    prob = ai_model.predict_fire_probability(env_entry["temperature"], env_entry["smoke"], env_entry["intensity"])
    risk_score = round(prob * 100, 1)
    rule_forced = bool(env_entry["raw_fire"])

    if rule_forced:
        status = "FIRE"              # Safety Rule 1: 확정 화재는 AI 확률과 무관하게 강제
        risk_score = 100.0
    elif env_entry["temperature"] >= TEMPERATURE_CRITICAL:
        status = "CRITICAL"          # Safety Rule 2: 고온 자체만으로도 강제 CRITICAL (섹션 5)
        risk_score = max(risk_score, SCORE_CRITICAL)
        rule_forced = True
    else:
        status = score_to_status(risk_score)

    return RiskResult(
        node_id=node_id,
        temperature=env_entry["temperature"],
        smoke=env_entry["smoke"],
        intensity=env_entry["intensity"],
        distance=env_entry["distance"],
        fire_probability=prob,
        risk_score=risk_score,
        status=status,
        rule_forced=rule_forced,
    )


def build_risk_map(graph: ShipGraph, fires: Dict[str, dict],
                   smoke: Dict[str, float] | None = None) -> Dict[str, RiskResult]:
    """smoke(노드별 농도 0~1)를 주면 거리 기반 근사 대신 그 값을 사용한다."""
    env = propagate_fire_environment(graph, fires) if smoke is None else observed_environment(graph, fires, smoke)
    return {nid: evaluate_risk(nid, env[nid]) for nid in graph.nodes}


def compute_door_states(graph: ShipGraph, risk_map: Dict[str, RiskResult],
                         manual_doors: Dict[str, str] | None = None) -> Dict[str, str]:
    """섹션 9: 인접 Node에 '확정 화재(FIRE)'가 발생하면 방화문을 자동으로 AUTO_CLOSED 처리한다.
    manual_doors 에 사용자가 명시적으로 지정한 상태(OPEN/CLOSED)가 있으면 그것을 우선한다.

    ※ CRITICAL Node는 이미 STATUS_COST[CRITICAL]=inf 로 Route Engine에서 통행 불가 처리되므로
    도어를 추가로 닫을 필요가 없다. AI 확률 기반 CRITICAL 판정은 화재로부터 여러 hop 떨어진
    구역까지 넓게 퍼질 수 있는데(온도/연기 확산 근사 모델의 특성), 여기서까지 방화문을
    자동으로 닫으면 화재와 무관한 다른 Deck의 통로까지 과도하게 차단되어 버리므로,
    방화문 자동폐쇄는 '실제로 확정된 화재'에 인접한 통로로만 한정한다."""
    manual_doors = manual_doors or {}
    doors: Dict[str, str] = {}
    for e in graph.edges:
        if e.type in ("stair", "sink"):
            doors[e.id] = "OPEN"
            continue
        if e.id in manual_doors:
            doors[e.id] = manual_doors[e.id]
            continue
        ra, rb = risk_map.get(e.a), risk_map.get(e.b)
        dangerous = any(r and r.status == "FIRE" for r in (ra, rb))
        doors[e.id] = "AUTO_CLOSED" if dangerous else "OPEN"
    return doors


def evaluate_edge_risk(graph: ShipGraph, risk_map: Dict[str, RiskResult],
                        door_states: Dict[str, str], user_blocked: set) -> Dict[str, EdgeRiskResult]:
    """섹션 4/10: Node Risk와 별개로 Edge(통로) 자체의 위험도를 평가한다."""
    result: Dict[str, EdgeRiskResult] = {}
    for e in graph.edges:
        ra, rb = risk_map.get(e.a), risk_map.get(e.b)
        smoke_exp = ((ra.smoke if ra else 0) + (rb.smoke if rb else 0)) / 2
        temp_exp = ((ra.temperature if ra else 22) + (rb.temperature if rb else 22)) / 2
        door = door_states.get(e.id, "OPEN")
        smoke_blocked = smoke_exp >= EDGE_SMOKE_BLOCK
        blocked = door in ("CLOSED", "AUTO_CLOSED") or smoke_blocked or e.id in user_blocked
        cost = float("inf") if blocked else (5 if smoke_exp >= EDGE_SMOKE_CAUTION else 0)
        result[e.id] = EdgeRiskResult(
            edge_id=e.id, a=e.a, b=e.b,
            smoke_exposure=round(smoke_exp, 1), temperature_exposure=round(temp_exp, 1),
            door_state=door, blocked=blocked, edge_cost=cost,
        )
    return result
