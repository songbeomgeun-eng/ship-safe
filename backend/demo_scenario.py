"""
demo_scenario.py

섹션 19 요구사항: "Demo 버튼 하나"를 눌렀을 때
정상 상태 -> 화재 발생 -> 화재 확산 -> 기존 경로 위험 -> 방화문/통로 차단
-> AI/Risk 재평가 -> A* 재탐색 -> 새로운 대피경로 -> 음성 안내 -> LED 안내 -> 안전구역 도착
이 실제 상태 변경으로 이어지는 것을 하나의 함수 호출 시퀀스로 재현한다.

각 stage 함수는 SimulationState를 실제로 변경하고, evaluate_pipeline() 결과와
이전 결과를 비교해 "무엇이 바뀌었는지"를 구조화된 로그(emoji 포함, 섹션 18)로 남긴다.
프론트엔드 JS의 SIM_TIMELINE은 이와 동일한 단계를 그대로 재현한다 (동일 causal chain).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

from ship_layout import ShipGraph
from fire_simulation import SimulationState
from route_engine import evaluate_pipeline, RouteResult


@dataclass
class StageResult:
    t: int
    label: str
    logs: List[str] = field(default_factory=list)
    route_path: Optional[List[str]] = None
    route_changed: bool = False
    voice: str = ""


class DemoScenario:
    """섹션 19의 T=0,5,10,15,20,22,25,30 데모를 그대로 구현."""

    def __init__(self, graph: Optional[ShipGraph] = None):
        self.graph = graph or ShipGraph()
        self.sim = SimulationState(default_position="D3_2_C")
        self._prev_route: Optional[RouteResult] = None
        self.stages: List[StageResult] = []

    def _snapshot(self, t: int, label: str, extra_logs: Optional[List[str]] = None) -> StageResult:
        risk_map, door_states, edge_risk_map, route, diagnosis = evaluate_pipeline(
            self.graph, self.sim.fires, self.sim.current_position,
            self.sim.blocked_edges, self.sim.manual_doors,
        )
        changed = self._prev_route is not None and (
            route is None or self._prev_route.path != (route.path if route else None)
        )
        closed = [eid for eid, st in door_states.items() if st == "AUTO_CLOSED"]
        from route_engine import build_voice_message
        voice = build_voice_message(self.graph, route, diagnosis, self.sim.fires, changed,
                                     old_route=self._prev_route, closed_doors=closed if changed else None)
        logs = list(extra_logs or [])
        if changed:
            old_txt = " → ".join(self._prev_route.path) if self._prev_route else "(없음)"
            new_txt = " → ".join(route.path) if route else "(경로 없음)"
            logs.append(f"⚠ 기존 대피경로 위험/차단 감지: {old_txt}")
            logs.append(f"🧭 새로운 대피경로 계산: {new_txt}")
            logs.append("🟢 새로운 경로로 대피 유도 시작")
        self._prev_route = route
        result = StageResult(t=t, label=label, logs=logs,
                              route_path=route.path if route else None,
                              route_changed=changed, voice=voice)
        self.stages.append(result)
        return result

    def run_full_demo(self) -> List[StageResult]:
        self.sim.reset(default_position="D3_2_C")
        self.stages = []
        self._prev_route = None

        # T=0 — 정상 상태
        self._snapshot(0, "정상 상태", ["✅ T=0 정상 상태, 승조원 위치 D3_2_C"])

        # T=5 — 화재 발생
        self.sim.add_fire("D3_1_P", temperature=280, smoke=45, intensity=0.5)
        self._snapshot(5, "화재 발생", ["🔥 T=5 D3_1_P 화재 발생"])

        # T=10 — 화재 성장 (온도/연기/강도 실제 상승)
        self.sim.grow_fires(dt_ticks=1.0)
        self._snapshot(10, "화재 성장", [f"🌡 T=10 D3_1_P 온도={self.sim.fires['D3_1_P']['temperature']:.0f}℃ "
                                       f"연기={self.sim.fires['D3_1_P']['smoke']:.0f}%"])

        # T=15 — 좌현 통로 위험 (경로는 아직 좌현 경유일 수 있음, 다음 stage에서 강제 차단)
        self._snapshot(15, "좌현 통로 위험 확산", ["🌫 T=15 좌현 인접 구역 위험도 상승"])

        # T=20 — 화재 추가 성장 + Port 통로 방화문 강제 폐쇄 (CRITICAL 확정)
        self.sim.grow_fires(dt_ticks=1.5)
        self.sim.set_door("D3_1_P__D3_2_P", "AUTO_CLOSED")
        self._snapshot(20, "방화문 자동 폐쇄", ["🚪 T=20 D3_1_P↔D3_2_P 방화문 자동 폐쇄"])

        # T=22 — Route Engine 자동 재계산 (T=20 상태 변화가 이미 반영된 상태를 재확인)
        stage22 = self._snapshot(22, "경로 재계산", ["🧭 T=22 Route Engine 재계산 확인"])

        # T=25 — 새로운 경로 확정 + 음성 안내
        self._snapshot(25, "신규 경로 확정 및 음성 안내",
                        [f"🔈 T=25 음성 안내: {stage22.voice}"])

        # T=30 — Exit 도착 시뮬레이션 (route를 따라 실제로 이동시킨 뒤 종료)
        final = self.stages[-1]
        if final.route_path and len(final.route_path) > 1:
            self.sim.set_position(final.route_path[-1])
        arrived = self.sim.current_position in ("EXIT_FWD", "EXIT_AFT")
        self._snapshot(30, "안전구역 도착",
                        ["🏁 T=30 " + ("안전구역 도착 — 시뮬레이션 종료" if arrived
                                      else "이동 완료 (경로 종점 도달) — 시뮬레이션 종료")])
        return self.stages
