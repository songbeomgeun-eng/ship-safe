"""
fire_simulation.py

화재/연기 입력과 시뮬레이션 상태(현재 위치, 차단된 통로, 방화문, 경과시간)를 관리한다.
실제 센서 대신 버튼/API 입력으로 화재를 생성한다 (섹션 20, 33: 실제 화재 금지).
"""

from __future__ import annotations
from typing import Dict, Set

# 화재 성장 한계값 (섹션 3 Stage 2 — 시간이 지나며 실제로 값이 커져야 한다는 요구사항).
FIRE_TEMP_CAP = 550.0
FIRE_SMOKE_CAP = 100.0
FIRE_INTENSITY_CAP = 1.0
FIRE_TEMP_GROWTH_PER_TICK = 35.0
FIRE_SMOKE_GROWTH_PER_TICK = 6.0
FIRE_INTENSITY_GROWTH_PER_TICK = 0.06


class SimulationState:
    def __init__(self, default_position: str = "D3_2_C"):
        self.fires: Dict[str, dict] = {}
        self.blocked_edges: Set[str] = set()
        self.manual_doors: Dict[str, str] = {}
        self.current_position: str = default_position
        self.elapsed: float = 0.0
        self.log: list[str] = []

    def add_fire(self, node_id: str, temperature: float = 350, smoke: float = 70, intensity: float = 0.8):
        self.fires[node_id] = {"temperature": temperature, "smoke": smoke, "intensity": intensity, "raw_fire": True}
        self._log(f"🔥 FIRE DETECTED at {node_id} (temp={temperature}, smoke={smoke}, intensity={intensity})")

    def add_smoke(self, node_id: str, smoke: float = 55, temperature: float = 120, intensity: float = 0.4):
        if node_id in self.fires and self.fires[node_id].get("raw_fire") and self.fires[node_id]["intensity"] >= 0.6:
            self._log(f"{node_id} 는 이미 화재 상태입니다 (연기 명령 무시)")
            return
        # 섹션 10: 연기만 있는 상태는 확정 화재(raw_fire)가 아니다 — Node는 FIRE로 강제되지 않지만
        # Edge Risk(연기 노출)는 evaluate_edge_risk 에서 별도로 상승/차단될 수 있다.
        self.fires[node_id] = {"temperature": temperature, "smoke": smoke, "intensity": intensity, "raw_fire": False}
        self._log(f"🌫 SMOKE DETECTED at {node_id}")

    def grow_fires(self, dt_ticks: float = 1.0):
        """섹션 3 Stage 2: 시간이 지나면서 temperature/smoke/intensity가 실제로 상승한다.
        Risk Engine은 이 값을 그대로 입력받으므로, 값이 변하면 위험도/경로도 함께 변한다."""
        for node_id, f in self.fires.items():
            f["temperature"] = min(FIRE_TEMP_CAP, f["temperature"] + FIRE_TEMP_GROWTH_PER_TICK * dt_ticks)
            f["smoke"] = min(FIRE_SMOKE_CAP, f["smoke"] + FIRE_SMOKE_GROWTH_PER_TICK * dt_ticks)
            f["intensity"] = min(FIRE_INTENSITY_CAP, f["intensity"] + FIRE_INTENSITY_GROWTH_PER_TICK * dt_ticks)
        self.elapsed += dt_ticks
        if self.fires:
            self._log(f"⏱ t={self.elapsed:.0f}s — 화재 성장 (온도/연기/강도 상승)")

    def clear_fire(self, node_id: str):
        if node_id in self.fires:
            del self.fires[node_id]
            self._log(f"{node_id} 화재/연기 진압 완료")

    def block_edge(self, edge_id: str):
        self.blocked_edges.add(edge_id)
        self._log(f"🚪 ROUTE BLOCKED (수동 차단): {edge_id}")

    def set_door(self, edge_id: str, state: str):
        self.manual_doors[edge_id] = state
        self._log(f"🚪 방화문 {edge_id} → {state}")

    def set_position(self, node_id: str):
        self.current_position = node_id
        self._log(f"👤 현재 위치 갱신: {node_id}")

    def reset(self, default_position: str = "D3_2_C"):
        self.fires.clear()
        self.blocked_edges.clear()
        self.manual_doors.clear()
        self.current_position = default_position
        self.elapsed = 0.0
        self._log("SYSTEM RESET")

    def _log(self, message: str):
        self.log.append(message)
        if len(self.log) > 200:
            self.log.pop(0)
