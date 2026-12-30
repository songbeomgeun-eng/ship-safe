"""
occupancy.py

카메라가 보는 구역의 잔류 인원을 기록한다 (제안서 4-1: 관측 구역의 인원 계수).
개인을 식별하지 않고 인원수만 다룬다. 지금은 모의 시간표만 있으며, 사람 검출 모델이 준비되면
count(frame)을 가진 다른 계수기로 바꾼다.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional

from detector import Frame


class ScriptedPeopleCounter:
    """모의 인원 계수기. 영상을 보지 않고 시간표의 값을 낸다. {"from": 시각, "count": 인원}은 다음 항목까지 유지된다."""
    simulated = True

    def __init__(self, schedule: Dict[str, List[dict]]):
        self.schedule = {cam: sorted(rows, key=lambda r: r["from"]) for cam, rows in schedule.items()}

    def count(self, frame: Frame) -> Optional[int]:
        value = None
        for row in self.schedule.get(frame.camera, []):
            if row["from"] <= frame.t:
                value = row["count"]
        return value


@dataclass
class ZoneCount:
    count: int
    at: float       # 이 인원을 마지막으로 확인한 영상 시각(초)


class OccupancyTracker:
    """구역별로 마지막에 확인한 인원을 기억한다.
    카메라가 가려지면 0명으로 바꾸지 않는다. 보이지 않는 것과 사람이 없는 것은 다르기 때문이다."""

    def __init__(self, counter):
        self.counter = counter
        self.zones: Dict[str, ZoneCount] = {}

    def update(self, frame: Frame) -> None:
        count = self.counter.count(frame)
        if count is not None:
            self.zones[frame.camera] = ZoneCount(count, frame.t)
