"""
observation.py

카메라가 보지 못하는 구역의 연기 농도를 주변 관측값으로 추정한다 (제안서 식 (3)).

    Ĉ_i = (1 / |O(i)|) · Σ_{j∈O(i)} C_j        O(i): 값이 있는 인접 노드

한 번 추정한 노드는 다음 회차에서 '값이 있는 노드'로 쓰며, 최대 3회 반복한다.
따라서 관측된 노드에서 세 칸 떨어진 구역까지 값이 전파된다.
"""

from __future__ import annotations
from typing import Dict, Tuple

from ship_layout import ShipGraph

MAX_ROUNDS = 3

OBSERVED = "observed"       # 카메라가 직접 본 값
ESTIMATED = "estimated"     # 이웃 평균으로 추정한 값
UNKNOWN = "unknown"         # 3회 안에 값이 닿지 않은 구역 (농도는 0으로 둔다)


def estimate_smoke(graph: ShipGraph, observed: Dict[str, float],
                   max_rounds: int = MAX_ROUNDS) -> Tuple[Dict[str, float], Dict[str, str]]:
    """관측 농도(0~1)를 받아 (전체 노드 농도, 노드별 값의 출처)를 반환한다.
    관측값은 추정으로 바뀌지 않는다. 가상 안전구역(sink)은 실제 공간이 아니므로 제외한다."""
    spaces = [n.id for n in graph.nodes.values() if n.type != "sink"]
    values = {nid: observed[nid] for nid in spaces if nid in observed}
    source = {nid: OBSERVED for nid in values}

    for _ in range(max_rounds):
        # 같은 회차의 추정끼리 섞이지 않도록 새 값을 따로 모은 뒤 한꺼번에 반영한다.
        new = {}
        for nid in spaces:
            if nid in values:
                continue
            near = [values[v] for v, _, _ in graph.adjacency[nid] if v in values]
            if near:
                new[nid] = sum(near) / len(near)
        if not new:
            break
        values.update(new)
        source.update((nid, ESTIMATED) for nid in new)

    for nid in spaces:
        values.setdefault(nid, 0.0)
        source.setdefault(nid, UNKNOWN)
    return values, source
