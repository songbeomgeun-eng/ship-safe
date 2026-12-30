"""
ship_layout.py

가상 5-Deck 함정의 좌표계·Node·Edge 그래프를 생성한다.
※ 실제 군함의 내부 설계도가 아닌, 공모전 프로토타입용 가상 데이터입니다.

좌표계:
    X: 선수(0) → 함미(170)
    Y: 좌현(-) ← 중앙선(0) → 우현(+)
    Z: Deck (1~5)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

STATION_X = [20, 50, 80, 110, 140]
PROFILE = [0.30, 0.80, 1.00, 0.85, 0.50]  # 선수→함미 반폭(half-beam) 비율

DECK_DEFS = [
    {"id": 1, "name": "Deck 1 · 함교/지휘통제 구역", "max_half_beam": 7.6,
     "rooms": [(0, "C", "함교"), (1, "P", "통신실"), (2, "C", "지휘통제실"),
               (3, "S", "레이더실"), (4, "C", "헬기격납고")]},
    {"id": 2, "name": "Deck 2 · 전투체계 구역", "max_half_beam": 9.4,
     "rooms": [(0, "P", "통신전자실"), (1, "C", "전투체계실"), (2, "S", "무장구역"),
               (3, "P", "VLS 구역"), (4, "C", "생활공간")]},
    {"id": 3, "name": "Deck 3 · 승조원 생활 구역", "max_half_beam": 10.8,
     "rooms": [(0, "S", "의무실"), (1, "P", "승조원 침실 A"), (2, "C", "식당"),
               (3, "S", "승조원 침실 B"), (4, "P", "휴게실")]},
    {"id": 4, "name": "Deck 4 · 기관 구역", "max_half_beam": 10.2,
     "rooms": [(0, "C", "기어룸"), (1, "P", "가스터빈 엔진실"), (2, "S", "발전실"),
               (3, "P", "연료저장구역"), (4, "C", "추진기관실")]},
    {"id": 5, "name": "Deck 5 · 하부 장비 구역", "max_half_beam": 6.6,
     "rooms": [(0, "C", "배관구역"), (1, "S", "전기전자장비실"), (2, "P", "장비창고"),
               (3, "S", "저장고 A"), (4, "P", "저장고 B")]},
]

STAIRS = [(1, "C", "A"), (3, "C", "B"), (2, "P", "C")]


@dataclass
class Node:
    id: str
    deck: int
    type: str        # corridor | room | exit | sink
    name: str
    x: float
    y: float
    side: str = "C"
    station: int = -1
    stairs: List[str] = field(default_factory=list)


@dataclass
class Edge:
    id: str
    a: str
    b: str
    distance: float
    type: str


def half_beams(max_half_beam: float) -> List[float]:
    return [max_half_beam * f for f in PROFILE]


def edge_key(a: str, b: str) -> str:
    return "__".join(sorted([a, b]))


class ShipGraph:
    """가상 함정의 Node/Edge 그래프. 검증(validate)까지 포함한다."""

    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.edges: List[Edge] = []
        self._build()
        self.adjacency = self._build_adjacency()

    def _build(self):
        for deck in DECK_DEFS:
            hb = half_beams(deck["max_half_beam"])
            row_ids = []
            for i, x in enumerate(STATION_X):
                p_id, c_id, s_id = f"D{deck['id']}_{i}_P", f"D{deck['id']}_{i}_C", f"D{deck['id']}_{i}_S"
                self.nodes[p_id] = Node(p_id, deck["id"], "corridor", "좌현 통로", x, -hb[i]*0.55, "P", i)
                self.nodes[c_id] = Node(c_id, deck["id"], "corridor", "중앙 통로", x, 0.0, "C", i)
                self.nodes[s_id] = Node(s_id, deck["id"], "corridor", "우현 통로", x, hb[i]*0.55, "S", i)
                self.edges.append(Edge(edge_key(p_id, c_id), p_id, c_id, max(hb[i]*0.55, 3), "lateral"))
                self.edges.append(Edge(edge_key(c_id, s_id), c_id, s_id, max(hb[i]*0.55, 3), "lateral"))
                row_ids.append((p_id, c_id, s_id))
            for i in range(len(row_ids) - 1):
                for side_idx in range(3):
                    a, b = row_ids[i][side_idx], row_ids[i+1][side_idx]
                    self.edges.append(Edge(edge_key(a, b), a, b, 30, "longitudinal"))

            for ri, (station, side, name) in enumerate(deck["rooms"]):
                side_idx = {"P": 0, "C": 1, "S": 2}[side]
                corridor_id = row_ids[station][side_idx]
                cn = self.nodes[corridor_id]
                rid = f"D{deck['id']}_R{ri}"
                dx = 12
                dy = -9 if side == "P" else (9 if side == "S" else -12)
                self.nodes[rid] = Node(rid, deck["id"], "room", name, cn.x+dx, cn.y+dy, side, station)
                self.edges.append(Edge(edge_key(rid, corridor_id), rid, corridor_id, 6, "room"))

        # 계단 (Deck 간 수직 연결)
        for idx, side, label in STAIRS:
            for d in range(2, 6):
                upper = f"D{d-1}_{idx}_{side}"
                lower = f"D{d}_{idx}_{side}"
                if upper in self.nodes and lower in self.nodes:
                    self.edges.append(Edge(edge_key(lower, upper), lower, upper, 9, "stair"))
                    self.nodes[upper].stairs.append(label)
                    self.nodes[lower].stairs.append(label)

        # 출구 + 가상 안전구역 싱크
        self.nodes["EXIT_FWD"] = Node("EXIT_FWD", 1, "exit", "전방 비상 출구", STATION_X[0]-16, 0.0)
        self.nodes["EXIT_AFT"] = Node("EXIT_AFT", 1, "exit", "후방 비상 출구", STATION_X[4]+16, 0.0)
        self.edges.append(Edge(edge_key("D1_0_C", "EXIT_FWD"), "D1_0_C", "EXIT_FWD", 12, "exit"))
        self.edges.append(Edge(edge_key("D1_4_C", "EXIT_AFT"), "D1_4_C", "EXIT_AFT", 12, "exit"))

        self.nodes["SAFE_EXIT"] = Node("SAFE_EXIT", 0, "sink", "안전구역", 0.0, 0.0)
        self.edges.append(Edge(edge_key("EXIT_FWD", "SAFE_EXIT"), "EXIT_FWD", "SAFE_EXIT", 0, "sink"))
        self.edges.append(Edge(edge_key("EXIT_AFT", "SAFE_EXIT"), "EXIT_AFT", "SAFE_EXIT", 0, "sink"))

    def _build_adjacency(self) -> Dict[str, List[tuple]]:
        adj: Dict[str, List[tuple]] = {nid: [] for nid in self.nodes}
        for e in self.edges:
            adj[e.a].append((e.b, e.distance, e.id))
            adj[e.b].append((e.a, e.distance, e.id))
        return adj

    def validate(self) -> List[str]:
        """섹션 27 Data Validation 요구사항 구현. 문제가 있으면 에러 메시지 목록을 반환한다."""
        errors = []
        node_ids = set(self.nodes.keys())
        if len(node_ids) != len(self.nodes):
            errors.append("중복된 Node ID가 존재합니다.")
        for e in self.edges:
            if e.a not in node_ids or e.b not in node_ids:
                errors.append(f"Edge {e.id} 가 존재하지 않는 Node를 참조합니다.")
        decks_present = {n.deck for n in self.nodes.values() if n.deck > 0}
        if decks_present != {1, 2, 3, 4, 5}:
            errors.append(f"5개 Deck이 모두 존재하지 않습니다: {decks_present}")
        for exit_id in ("EXIT_FWD", "EXIT_AFT"):
            if exit_id not in node_ids:
                errors.append(f"{exit_id} 출구 노드가 없습니다.")
        for idx, side, label in STAIRS:
            for d in range(2, 6):
                lower = f"D{d}_{idx}_{side}"
                upper = f"D{d-1}_{idx}_{side}"
                if not any(nb == upper for nb, _, _ in self.adjacency.get(lower, [])):
                    errors.append(f"계단 {label}: {lower} ↔ {upper} 연결이 유효하지 않습니다.")
        return errors


def build_ship_layout_json(graph: ShipGraph) -> dict:
    """섹션 26 요구사항: 프론트엔드와 동일한 스키마의 JSON 구조를 생성."""
    return {
        "ship": {"name": "Virtual Aegis-class Destroyer (가상)", "length": 170, "beam": 21.6, "decks": 5},
        "coordinateSystem": {"x": "bow_to_stern", "y": "port_to_starboard", "z": "deck"},
        "nodes": [
            {"id": n.id, "deck": n.deck, "type": n.type, "name": n.name, "x": n.x, "y": n.y, "side": n.side}
            for n in graph.nodes.values()
        ],
        "edges": [{"id": e.id, "from": e.a, "to": e.b, "distance": e.distance, "type": e.type} for e in graph.edges],
        "exits": ["EXIT_FWD", "EXIT_AFT"],
        "stairs": [{"station": idx, "side": side, "label": label} for idx, side, label in STAIRS],
    }
