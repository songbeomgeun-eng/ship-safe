"""
fire_confirm.py

여러 프레임을 모아 화재를 판정한다 (제안서 2-3, 그림 5). 카메라(구역)마다 하나씩 만든다.

    정상 --15프레임 중 3회 이상--> 의심 --15프레임 중 10회 이상--> 확정
    확정 --30초 연속 미검출 그리고 담당자 확인--> 정상

한 프레임의 오탐으로 통로를 막지 않고, 확정된 화재는 자동으로 풀리지 않게 하는 것이 목적이다.
"""

from __future__ import annotations
from collections import deque
from typing import Deque, Optional

WINDOW = 15             # 판정에 쓰는 최근 프레임 수 (초당 10프레임이면 1.5초)
SUSPECT_COUNT = 3
CONFIRM_COUNT = 10
CLEAR_SECONDS = 30.0    # 해제에 필요한 연속 미검출 시간
MAX_GAP_S = 1.0         # 영상이 이보다 오래 끊기면 '미관측'으로 본다 (가정값)

NORMAL, SUSPECT, CONFIRMED = "NORMAL", "SUSPECT", "CONFIRMED"


class FireConfirmer:
    def __init__(self):
        self.state = NORMAL
        self.observed = False                       # 지금 영상이 들어오고 있는가
        self._hits: Deque[bool] = deque(maxlen=WINDOW)
        self._last_frame: Optional[float] = None    # 마지막으로 영상을 받은 시각
        self._clear_since: Optional[float] = None   # 연속 미검출이 시작된 시각

    @property
    def hits(self) -> int:
        """최근 15프레임 중 화재가 검출된 횟수."""
        return sum(self._hits)

    def update(self, detected: Optional[bool], t: float) -> str:
        """프레임 하나의 결과를 반영한다. t는 초 단위 시각.
        detected=None은 영상이 없거나 카메라가 가려졌다는 뜻이며 '미검출'로 세지 않는다."""
        if self._last_frame is not None and t < self._last_frame:
            raise ValueError("시각이 거꾸로 갔습니다")
        gap = self._last_frame is None or t - self._last_frame > MAX_GAP_S
        if gap:
            # 보지 못한 시간은 불이 꺼졌다는 근거가 아니므로 30초를 처음부터 다시 센다.
            self.observed = False
            self._hits.clear()
            self._clear_since = None
        if detected is None:
            if gap and self.state == SUSPECT:
                self.state = NORMAL                 # 의심 근거가 된 프레임이 모두 오래되었다
            return self.state

        self.observed = True
        self._last_frame = t
        self._hits.append(bool(detected))
        if detected:
            self._clear_since = None
        elif self._clear_since is None:
            self._clear_since = t

        if self.state != CONFIRMED:                 # 확정은 acknowledge()로만 풀린다
            if self.hits >= CONFIRM_COUNT:
                self.state = CONFIRMED
            else:
                self.state = SUSPECT if self.hits >= SUSPECT_COUNT else NORMAL
        return self.state

    @property
    def clear_seconds(self) -> float:
        """지금까지 이어진 연속 미검출 시간(초)."""
        return 0.0 if self._clear_since is None else self._last_frame - self._clear_since

    def can_clear(self, t: float) -> bool:
        """담당자가 해제할 수 있는 상태인가: 확정 상태이고, 영상이 이어진 채 30초간 미검출."""
        return (self.state == CONFIRMED and self._clear_since is not None
                and t - self._last_frame <= MAX_GAP_S
                and self.clear_seconds >= CLEAR_SECONDS)

    def acknowledge(self, t: float) -> bool:
        """담당자 확인. 30초 미검출 조건이 채워진 뒤에만 받아들이고, 해제했으면 True를 반환한다."""
        if not self.can_clear(t):
            return False
        self.state = NORMAL
        self._hits.clear()
        return True
