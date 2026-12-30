"""
route_engine.py

Dynamic Route Engine (A*, Safety > Distance).

Total Cost = distance_weight * distance + status_cost(risk)
FIRE / CRITICAL 상태의 Node, 그리고 blocked_edges 에 포함된 통로는 이동 불가능하게 처리한다.

find_route() 가 경로를 찾지 못하면 None 대신 diagnose_no_route() 의 결과를 함께 반환하여
"왜 경로가 없는지"를 설명할 수 있게 한다 (SAFE ROUTE NOT FOUND 로 끝내지 않기 위함).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Set
import heapq

from ship_layout import ShipGraph
from risk_engine import (
    RiskResult, EdgeRiskResult, STATUS_COST, build_risk_map,
    compute_door_states, evaluate_edge_risk,
)
import risk_engine as _risk_engine_module  # for _dijkstra_from reuse


@dataclass
class RouteResult:
    path: List[str]
    cost: float


@dataclass
class NoRouteDiagnosis:
    blocked_zone_count: int
    blocked_zone_names: List[str]
    reachable_exit_count: int
    nearest_safe_zone: Optional[str]
    nearest_safe_distance: Optional[float]


EXIT_IDS = ["EXIT_FWD", "EXIT_AFT"]


def _heuristic(graph: ShipGraph, node_id: str) -> float:
    n = graph.nodes[node_id]
    if n.type == "sink":
        return 0.0
    best = float("inf")
    for exit_id in EXIT_IDS:
        en = graph.nodes[exit_id]
        approx = abs(n.x - en.x) * 0.1 + abs(n.deck - 1) * 0.9
        best = min(best, approx)
    return best


def find_route(graph: ShipGraph, start_id: str, risk_map: Dict[str, RiskResult],
                edge_risk_map: Dict[str, EdgeRiskResult]):
    """A* 탐색. Node Risk(도착 Node의 상태) + Edge Risk(통로 자체의 연기/방화문 상태)를
    모두 비용에 반영한다 (섹션 4/6). FIRE/CRITICAL Node와 통행 불가 Edge는 비용이 아니라
    아예 탐색에서 제외한다 (섹션 5: '높은 비용'이 아니라 '통과 불가능').
    성공 시 (RouteResult, None), 실패 시 (None, NoRouteDiagnosis)."""
    g_score = {nid: float("inf") for nid in graph.nodes}
    f_score = {nid: float("inf") for nid in graph.nodes}
    prev: Dict[str, str] = {}
    g_score[start_id] = 0.0
    f_score[start_id] = _heuristic(graph, start_id)

    open_heap = [(f_score[start_id], start_id)]
    visited: Set[str] = set()

    while open_heap:
        _, u = heapq.heappop(open_heap)
        if u in visited:
            continue
        visited.add(u)
        if u == "SAFE_EXIT":
            break
        for v, dist, edge_id in graph.adjacency[u]:
            if v in visited:
                continue
            edge_risk = edge_risk_map.get(edge_id)
            if edge_risk and edge_risk.blocked:
                continue
            node_cost = STATUS_COST[risk_map[v].status]
            if node_cost == float("inf"):
                continue
            edge_cost = edge_risk.edge_cost if edge_risk else 0
            tentative = g_score[u] + dist * 0.1 + node_cost + edge_cost
            if tentative < g_score[v]:
                prev[v] = u
                g_score[v] = tentative
                f_score[v] = tentative + _heuristic(graph, v)
                heapq.heappush(open_heap, (f_score[v], v))

    if g_score.get("SAFE_EXIT", float("inf")) == float("inf"):
        return None, diagnose_no_route(graph, start_id, risk_map, visited)

    path = ["SAFE_EXIT"]
    cur = "SAFE_EXIT"
    while cur != start_id:
        cur = prev[cur]
        path.insert(0, cur)
    path = [nid for nid in path if nid != "SAFE_EXIT"]
    return RouteResult(path=path, cost=round(g_score["SAFE_EXIT"], 1)), None


def evaluate_pipeline(graph: ShipGraph, fires: Dict[str, dict], start_id: str,
                       user_blocked_edges: Optional[Set[str]] = None,
                       manual_doors: Optional[Dict[str, str]] = None):
    """섹션 21의 전체 인과관계 파이프라인을 한 번에 실행하는 단일 진입점.

        fires (센서/시뮬레이션)
            -> risk_map            (AI Prediction + Safety Rule, risk_engine.build_risk_map)
            -> door_states         (Safety Rule: 인접 위험구역 방화문 자동 폐쇄)
            -> edge_risk_map       (Node Risk와 분리된 Edge Risk: 연기 노출 + 방화문 상태)
            -> route/diagnosis     (A*, Node Risk + Edge Risk 반영)

    frontend나 API 핸들러가 각 단계를 따로 재계산하지 않고 이 함수 하나만 호출하면
    되도록 하여 '하나의 authoritative state'를 보장한다 (섹션 20)."""
    user_blocked_edges = user_blocked_edges or set()
    risk_map = build_risk_map(graph, fires)
    door_states = compute_door_states(graph, risk_map, manual_doors)
    edge_risk_map = evaluate_edge_risk(graph, risk_map, door_states, user_blocked_edges)
    route, diagnosis = find_route(graph, start_id, risk_map, edge_risk_map)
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
