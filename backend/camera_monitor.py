"""
camera_monitor.py

카메라 검출 결과를 경로 안내까지 연결한다.

    검출 -> 구역별 화재 판정(fire_confirm) + 연기 농도 추정
         -> 미관측 구역 보간(observation) -> 120초 예측 -> 경로 탐색 (evaluate_pipeline)
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set

import numpy as np

from detector import FIRE, SMOKE, Detection, Frame
from fire_confirm import CONFIRMED, SUSPECT, WINDOW, FireConfirmer
from observation import estimate_smoke
from risk_engine import EdgeRiskResult, RiskResult
from route_engine import NoRouteDiagnosis, RouteResult, evaluate_pipeline
from ship_layout import ShipGraph

SUSPECT_MIN_SMOKE = 0.3     # 의심 구역의 최소 농도. 비용을 10배로 올려 우회를 유도한다 (가정값)
BLOCKED_STD = 5.0           # 화면 밝기의 표준편차가 이보다 작으면 가려진 것으로 본다 (가정값)
AMBIENT_TEMPERATURE = 22.0  # 카메라는 온도를 재지 못하므로 상온으로 둔다 (측정값 아님)


def smoke_area(detections: List[Detection], grid: int = 100) -> float:
    """연기 상자가 화면에서 차지하는 비율(0~1). 겹친 부분은 한 번만 센다.
    이 비율을 연기 농도로 쓰는 것은 가정이며, 축소 모형에서 보정해야 한다."""
    mask = np.zeros((grid, grid), dtype=bool)
    for d in detections:
        if d.label == SMOKE:
            x1, y1, x2, y2 = (round(v * grid) for v in d.box)
            mask[y1:y2, x1:x2] = True
    return float(mask.mean())


def is_blocked(image: Optional[np.ndarray]) -> bool:
    return image is None or float(np.std(image)) < BLOCKED_STD


@dataclass
class Snapshot:
    states: Dict[str, str]              # 카메라 구역별 판정 상태
    unobserved: List[str]               # 지금 영상이 없거나 가려진 카메라
    smoke_source: Dict[str, str]        # 전체 구역의 농도 출처 (observed/estimated/unknown)
    risk: Dict[str, RiskResult]
    route: Optional[RouteResult]
    diagnosis: Optional[NoRouteDiagnosis]
    fires: List[str]
    edges: Dict[str, EdgeRiskResult]    # 통로별 통행 가능 여부와 방화문 상태
    clear_seconds: Dict[str, float]     # 확정 화재 구역의 연속 미검출 시간(초)
    guidance: Optional[List[List[str]]] = None      # 이 시점에 새로 말할 음성 안내 (voice_guide의 구문 키)


class CameraMonitor:
    def __init__(self, graph: ShipGraph, cameras: List[str], position: str):
        for nid in [*cameras, position]:
            if nid not in graph.nodes or graph.nodes[nid].type == "sink":
                raise ValueError(f"지도에 없는 구역입니다: {nid}")
        self.graph = graph
        self.position = position
        self.blocked_edges: Set[str] = set()
        self.manual_doors: Dict[str, str] = {}
        self.confirmers = {c: FireConfirmer() for c in cameras}
        self._smoke: Dict[str, Deque[float]] = {c: deque(maxlen=WINDOW) for c in cameras}

    def update(self, frame: Frame, detections: List[Detection]) -> bool:
        """프레임 하나를 반영한다. 판정 상태나 관측 여부가 바뀌었으면 True."""
        c = self.confirmers[frame.camera]
        before = (c.state, c.observed)
        if not detections and is_blocked(frame.image):
            c.update(None, frame.t)
        else:
            # '화재' 검출만 확정에 쓴다. 흘러온 연기까지 화재로 세면 지나갈 수 있는 길이 막힌다.
            c.update(any(d.label == FIRE for d in detections), frame.t)
            self._smoke[frame.camera].append(smoke_area(detections))
        if not c.observed:
            if c.state != CONFIRMED:
                self._smoke[frame.camera].clear()
        return (c.state, c.observed) != before

    def video_ended(self, camera: str, t: float) -> None:
        """영상이 끝난 카메라. 1초 뒤부터 미관측으로 처리된다."""
        self.confirmers[camera].update(None, t)

    def acknowledge(self, camera: str, t: float) -> bool:
        """담당자 확인. 30초 미검출 조건을 채우지 못했으면 False."""
        return self.confirmers[camera].acknowledge(t)

    def _density(self, camera: str) -> float:
        """최근 15프레임 평균 농도. 프레임마다 흔들리는 검출 상자의 영향을 줄인다."""
        values = self._smoke[camera]
        return sum(values) / len(values) if values else 0.0

    def evaluate(self) -> Snapshot:
        fires, observed = {}, {}
        for cam, c in self.confirmers.items():
            density = self._density(cam)
            if c.state == CONFIRMED:
                fires[cam] = {"temperature": AMBIENT_TEMPERATURE, "smoke": 100 * density,
                              "intensity": 1.0, "raw_fire": True}
            if c.observed:
                observed[cam] = max(density, SUSPECT_MIN_SMOKE) if c.state == SUSPECT else density
        risk, _, edges, route, diagnosis = evaluate_pipeline(
            self.graph, fires, self.position, self.blocked_edges, self.manual_doors, observed_smoke=observed)
        _, source = estimate_smoke(self.graph, observed)
        return Snapshot(states={cam: c.state for cam, c in self.confirmers.items()},
                        unobserved=[cam for cam, c in self.confirmers.items() if not c.observed],
                        smoke_source=source, risk=risk, route=route, diagnosis=diagnosis, fires=list(fires), edges=edges,
                        clear_seconds={cam: self.confirmers[cam].clear_seconds for cam in fires})
