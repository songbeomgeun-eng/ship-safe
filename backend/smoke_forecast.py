"""
smoke_forecast.py

현재 연기 농도에서 출발해 앞으로 120초 동안의 농도를 예측한다 (제안서 식 (1)).

    C_i(t+Δt) = C_i(t) + Δt · Σ_j k_ij · [C_j(t) - C_i(t)] + Δt · s_i

    C : 노드의 연기 농도 (0~1. risk_engine의 smoke 0~100%를 100으로 나눈 값)
    k : 간선별 확산 계수 (1/s). 계단은 위로 갈 때 크고 아래로 갈 때 작다.
    s : 확정 화재 노드의 연기 발생량 (1/s)

아래 계수는 모두 사전 시뮬레이션에서 가져온 '가정값'이며 실측값이 아니다.
사전 시뮬레이션과 마찬가지로 간선 길이는 k에 반영하지 않는다.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np

from ship_layout import ShipGraph

HORIZON_S = 120.0           # 예측 구간
SNAPSHOT_S = 5.0            # 예측 결과를 저장하는 간격
STEP_S = 2.5                # 확산식 계산 간격 Δt

DIFFUSION_K = 0.035         # 기본 확산 계수 (가정값)
STAIR_UP_FACTOR = 1.6       # 계단 상승 방향 배율 (가정값)
STAIR_DOWN_FACTOR = 0.4     # 계단 하강 방향 배율 (가정값)
CLOSED_DOOR_FACTOR = 0.1    # 닫힌 방화문으로 새는 비율 (가정값)
FIRE_SOURCE = 0.05          # 확정 화재 노드의 연기 발생량 (가정값)


@dataclass
class SmokeForecast:
    """snapshots[n][i] = 지금부터 n × 5초 뒤 노드 i의 예측 농도."""
    index: Dict[str, int]
    snapshots: np.ndarray

    def at(self, node_id: str, seconds: float) -> float:
        """seconds초 뒤의 예측 농도. 120초 이후는 마지막 예측값을 유지한다."""
        i = self.index.get(node_id)
        if i is None:           # 가상 안전구역(sink)은 실제 공간이 아니므로 연기가 없다
            return 0.0
        n = min(len(self.snapshots) - 1, int(seconds / SNAPSHOT_S))
        return float(self.snapshots[n, i])


def forecast_smoke(graph: ShipGraph, smoke_now: Dict[str, float],
                   fire_nodes: Iterable[str] = (),
                   closed_edges: Iterable[str] = ()) -> SmokeForecast:
    """smoke_now(노드별 농도 0~1)에서 시작해 120초까지 예측한다.

    fire_nodes   : 연기를 계속 만들어 내는 확정 화재 노드
    closed_edges : 방화문이 닫힌 간선 ID. 연기가 완전히 막히지 않고 일부 샌다고 본다.
    """
    node_ids = [n.id for n in graph.nodes.values() if n.type != "sink"]
    index = {nid: i for i, nid in enumerate(node_ids)}
    edges = [e for e in graph.edges if e.type != "sink"]
    closed = set(closed_edges)

    # k_out[e]: a→b 방향으로 흐를 때, k_in[e]: b→a 방향으로 흐를 때의 확산 계수
    a = np.array([index[e.a] for e in edges])
    b = np.array([index[e.b] for e in edges])
    k_out = np.full(len(edges), DIFFUSION_K)
    k_in = k_out.copy()
    for i, e in enumerate(edges):
        if e.type == "stair":
            a_to_b_is_up = graph.nodes[e.b].deck < graph.nodes[e.a].deck  # Deck 번호가 작을수록 위층
            k_out[i] *= STAIR_UP_FACTOR if a_to_b_is_up else STAIR_DOWN_FACTOR
            k_in[i] *= STAIR_DOWN_FACTOR if a_to_b_is_up else STAIR_UP_FACTOR
        if e.id in closed:
            k_out[i] *= CLOSED_DOOR_FACTOR
            k_in[i] *= CLOSED_DOOR_FACTOR

    source = np.zeros(len(node_ids))
    source[[index[n] for n in fire_nodes]] = FIRE_SOURCE

    c = np.clip(np.array([smoke_now.get(nid, 0.0) for nid in node_ids], dtype=float), 0.0, 1.0)
    snapshots: List[np.ndarray] = [c]
    for _ in range(round(HORIZON_S / SNAPSHOT_S)):
        for _ in range(round(SNAPSHOT_S / STEP_S)):
            diff = c[a] - c[b]                                  # 양수면 a→b로 흐른다
            flow = np.where(diff > 0, k_out, k_in) * diff * STEP_S
            change = (np.bincount(b, flow, len(node_ids))       # 들어온 양
                      - np.bincount(a, flow, len(node_ids)))    # 나간 양
            c = np.clip(c + change + source * STEP_S, 0.0, 1.0)
        snapshots.append(c)
    return SmokeForecast(index=index, snapshots=np.array(snapshots))
