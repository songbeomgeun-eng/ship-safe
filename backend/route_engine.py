"""
route_engine.py

Dynamic Route Engine (도착 시각에 따라 비용이 달라지는 A*).

간선 비용 = 통과 시간 × (1 + 30 × 도착 시각의 예측 농도)      (제안서 식 (2))
예측 농도는 smoke_forecast.py가 120초 후까지 계산한다.
FIRE / CRITICAL 상태의 Node, 그리고 닫히거나 차단된 통로는 이동 불가능하게 처리한다.

find_route() 가 경로를 찾지 못하면 None 대신 diagnose_no_route() 의 결과를 함께 반환하여
"왜 경로가 없는지"를 설명할 수 있게 한다 (SAFE ROUTE NOT FOUND 로 끝내지 않기 위함).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
import heapq

from ship_layout import ShipGraph
from observation import estimate_smoke
from smoke_forecast import SmokeForecast, forecast_smoke
from risk_engine import (
    RiskResult, EdgeRiskResult, STATUS_COST, build_risk_map,
    compute_door_states, evaluate_edge_risk,
)
import risk_engine as _risk_engine_module  # for _dijkstra_from reuse


@dataclass
class RouteResult:
    path: List[str]
    cost: float                 # 식 (2)의 합 (연기가 없으면 이동 시간(초)과 같다)
    travel_time: float = 0.0    # 출구까지 예상 이동 시간(초). 연기로 느려지는 효과는 미반영
    arrival_times: List[float] = field(default_factory=list)    # path의 각 Node 도착 시각(초)
    predicted_smoke: List[float] = field(default_factory=list)  # 그 시각의 예측 농도(0~1)


@dataclass
class NoRouteDiagnosis:
    blocked_zone_count: int
    blocked_zone_names: List[str]
    reachable_exit_count: int
    nearest_safe_zone: Optional[str]
    nearest_safe_distance: Optional[float]


EXIT_IDS = ["EXIT_FWD", "EXIT_AFT"]


RISK_WEIGHT = 30.0      # 식 (2)의 위험 가중치 λ
WALK_SPEED = 1.0        # 통로 이동 속도 m/s (가정값)
STAIR_SPEED = 0.5       # 계단 이동 속도 m/s (가정값)


def _travel_times(graph: ShipGraph) -> Dict[str, float]:
    """간선별 통과 시간 τ(초)."""
    return {e.id: e.distance / (STAIR_SPEED if e.type == "stair" else WALK_SPEED) for e in graph.edges}


def _remaining_times(graph: ShipGraph, tau: Dict[str, float]) -> Dict[str, float]:
    """A* 휴리스틱: 연기도 차단도 없을 때 안전구역까지 걸리는 최소 시간.
    실제 비용은 항상 이 값 이상이므로 휴리스틱이 비용을 과대평가하지 않는다."""
    best = {"SAFE_EXIT": 0.0}
    heap = [(0.0, "SAFE_EXIT")]
    while heap:
        d, u = heapq.heappop(heap)
        if d > best[u]:
            continue
        for v, _, edge_id in graph.adjacency[u]:
            nd = d + tau[edge_id]
            if nd < best.get(v, float("inf")):
                best[v] = nd
                heapq.heappush(heap, (nd, v))
    return best


def find_route(graph: ShipGraph, start_id: str, risk_map: Dict[str, RiskResult],
                edge_risk_map: Dict[str, EdgeRiskResult],
                forecast: Optional[SmokeForecast] = None):
    """시간 의존 A* 탐색. 각 Node에 도착하는 시각을 함께 계산하고, 그 시각의 예측 농도로
    간선 비용을 정한다. FIRE/CRITICAL Node와 통행 불가 Edge는 비용이 아니라 아예 탐색에서
    제외한다 (섹션 5: '높은 비용'이 아니라 '통과 불가능').

    forecast를 생략하면 현재 농도가 그대로 유지된다고 보고 탐색한다.
    Node마다 비용이 가장 작은 도착 기록 하나만 남기므로, 시간에 따라 비용이 변하는 조건에서
    이론적 최적해를 항상 보장하지는 않는다 (사전 시뮬레이션과 같은 방식).
    성공 시 (RouteResult, None), 실패 시 (None, NoRouteDiagnosis)."""
    def smoke_at(node_id: str, seconds: float) -> float:
        if forecast is not None:
            return forecast.at(node_id, seconds)
        return risk_map[node_id].smoke / 100.0

    tau = _travel_times(graph)
    remaining = _remaining_times(graph, tau)
    g_score = {nid: float("inf") for nid in graph.nodes}
    arrival = {start_id: 0.0}
    prev: Dict[str, str] = {}
    g_score[start_id] = 0.0

    # (예상 총비용, -지금까지 비용, Node). 예상 총비용이 같으면 더 많이 진행한 경로를 먼저 편다.
    open_heap = [(remaining.get(start_id, float("inf")), 0.0, start_id)]
    visited: Set[str] = set()

    while open_heap:
        _, _, u = heapq.heappop(open_heap)
        if u in visited:
            continue
        visited.add(u)
        if u == "SAFE_EXIT":
            break
        for v, _, edge_id in graph.adjacency[u]:
            if v in visited:
                continue
            edge_risk = edge_risk_map.get(edge_id)
            if edge_risk and edge_risk.blocked:
                continue
            if STATUS_COST[risk_map[v].status] == float("inf"):
                continue
            t_arrive = arrival[u] + tau[edge_id]
            tentative = g_score[u] + tau[edge_id] * (1 + RISK_WEIGHT * smoke_at(v, t_arrive))
            if tentative < g_score[v]:
                prev[v] = u
                g_score[v] = tentative
                arrival[v] = t_arrive
                heapq.heappush(open_heap, (tentative + remaining[v], -tentative, v))

    if g_score.get("SAFE_EXIT", float("inf")) == float("inf"):
        return None, diagnose_no_route(graph, start_id, risk_map, visited)

    path = ["SAFE_EXIT"]
    while path[-1] != start_id:
        path.append(prev[path[-1]])
    path = [nid for nid in reversed(path) if nid != "SAFE_EXIT"]
    return RouteResult(
        path=path,
        cost=round(g_score["SAFE_EXIT"], 1),
        travel_time=round(arrival["SAFE_EXIT"], 1),
        arrival_times=[round(arrival[nid], 1) for nid in path],
        predicted_smoke=[round(smoke_at(nid, arrival[nid]), 3) for nid in path],
    ), None


def evaluate_pipeline(graph: ShipGraph, fires: Dict[str, dict], start_id: str,
                       user_blocked_edges: Optional[Set[str]] = None,
                       manual_doors: Optional[Dict[str, str]] = None,
                       observed_smoke: Optional[Dict[str, float]] = None):
    """섹션 21의 전체 인과관계 파이프라인을 한 번에 실행하는 단일 진입점.

        fires (센서/시뮬레이션)
            -> risk_map            (AI Prediction + Safety Rule, risk_engine.build_risk_map)
            -> door_states         (Safety Rule: 인접 위험구역 방화문 자동 폐쇄)
            -> edge_risk_map       (Node Risk와 분리된 Edge Risk: 연기 노출 + 방화문 상태)
            -> forecast            (현재 농도에서 120초 후까지 연기 확산 예측)
            -> route/diagnosis     (A*, 도착 시각의 예측 농도 + 통행 불가 규칙 반영)

    observed_smoke(카메라가 있는 노드의 농도 0~1)를 주면 나머지 노드는 인접 노드 평균으로
    보간해 사용한다. 생략하면 기존처럼 화재로부터의 거리로 연기를 근사한다.

    frontend나 API 핸들러가 각 단계를 따로 재계산하지 않고 이 함수 하나만 호출하면
    되도록 하여 '하나의 authoritative state'를 보장한다 (섹션 20)."""
    user_blocked_edges = user_blocked_edges or set()
    smoke = None
    if observed_smoke is not None:
        # 확정 화재 노드의 연기도 알려진 값이므로 보간의 출발점으로 쓴다.
        known = {nid: f["smoke"] / 100.0 for nid, f in fires.items()}
        known.update(observed_smoke)
        smoke, _ = estimate_smoke(graph, known)
    risk_map = build_risk_map(graph, fires, smoke)
    door_states = compute_door_states(graph, risk_map, manual_doors)
    edge_risk_map = evaluate_edge_risk(graph, risk_map, door_states, user_blocked_edges)
    forecast = forecast_smoke(
        graph,
        smoke_now={nid: r.smoke / 100.0 for nid, r in risk_map.items()},
        fire_nodes=[nid for nid, r in risk_map.items() if r.status == "FIRE"],
        closed_edges=[eid for eid, st in door_states.items() if st in ("CLOSED", "AUTO_CLOSED")],
    )
    route, diagnosis = find_route(graph, start_id, risk_map, edge_risk_map, forecast)
    return risk_map, door_states, edge_risk_map, route, diagnosis


def diagnose_no_route(graph: ShipGraph, start_id: str, risk_map: Dict[str, RiskResult],
                       reached: Set[str]) -> NoRouteDiagnosis:
    blocked = [nid for nid in reached if risk_map[nid].status in ("FIRE", "CRITICAL")]
    reachable_exits = [e for e in EXIT_IDS if e in reached]
    dist_from_start = _risk_engine_module._dijkstra_from(graph, [start_id])
    nearest_safe, nearest_dist = None, float("inf")
    for nid in graph.nodes:
        if risk_map[nid].status == "LOW" and dist_from_start[nid] < nearest_dist:
            nearest_safe, nearest_dist = nid, dist_from_start[nid]
    return NoRouteDiagnosis(
        blocked_zone_count=len(blocked),
        blocked_zone_names=[graph.nodes[n].name for n in blocked[:5]],
        reachable_exit_count=len(reachable_exits),
        nearest_safe_zone=graph.nodes[nearest_safe].name if nearest_safe else None,
        nearest_safe_distance=round(nearest_dist, 1) if nearest_dist != float("inf") else None,
    )


def describe_step(graph: ShipGraph, from_id: str, to_id: str) -> str:
    """실제 계산된 Route의 다음 hop을 기반으로 방향 안내 문장을 만든다."""
    a, b = graph.nodes[from_id], graph.nodes[to_id]
    side_label = {"P": "좌현", "C": "중앙", "S": "우현"}
    if b.deck != a.deck:
        return f"계단을 이용하여 Deck {b.deck}(으)로 이동하십시오."
    if b.type == "exit":
        return f"{b.name} 방향으로 이동하여 대피를 완료하십시오."
    if b.side != a.side:
        return f"{side_label[b.side]} 방향으로 이동하십시오."
    direction = "후방" if b.station > a.station else "전방"
    return f"{side_label[b.side]} 통로를 따라 {direction}으로 이동하십시오."


def build_voice_message(graph: ShipGraph, route: Optional[RouteResult],
                         diagnosis: Optional[NoRouteDiagnosis],
                         fires: Dict[str, dict], route_changed: bool,
                         old_route: Optional[RouteResult] = None,
                         closed_doors: Optional[List[str]] = None) -> str:
    parts = []
    for fid in fires:
        n = graph.nodes[fid]
        parts.append(f"Deck {n.deck} {n.name}에서 화재가 발생했습니다. 해당 구역으로 이동하지 마십시오.")
    if closed_doors:
        parts.append(f"화재 확산으로 방화문 {len(closed_doors)}개가 자동 폐쇄되었습니다.")
    if route is None:
        parts.append("시뮬레이션상 사용 가능한 대피경로가 없습니다.")
        return " ".join(parts)
    if route_changed:
        if old_route and old_route.path:
            old_side = graph.nodes[old_route.path[1]].side if len(old_route.path) > 1 else None
            new_side = graph.nodes[route.path[1]].side if len(route.path) > 1 else None
            side_label = {"P": "좌현", "C": "중앙", "S": "우현"}
            if old_side and new_side and old_side != new_side:
                parts.append(f"기존 {side_label.get(old_side,old_side)} 대피경로가 위험합니다. {side_label.get(new_side,new_side)} 통로로 이동하십시오.")
            else:
                parts.append("기존 대피 경로에 위험이 감지되어 새로운 경로로 재계산했습니다.")
        else:
            parts.append("기존 대피 경로에 위험이 감지되어 새로운 경로로 재계산했습니다.")
    if len(route.path) < 2:
        parts.append("이미 안전구역에 도착했습니다.")
    else:
        parts.append(describe_step(graph, route.path[0], route.path[1]))
        if len(route.path) > 2:
            parts.append(describe_step(graph, route.path[1], route.path[2]))
    return " ".join(parts)
