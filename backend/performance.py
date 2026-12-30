"""
performance.py

시연 중 실제 시계로 잰 성능 지표. 재지 못한 값은 None으로 두고 추정하지 않는다.

    처리 속도(FPS)   : 최근 5초 동안 카메라마다 1초에 처리한 프레임 수
    프레임 처리 시간 : 검출과 화재 판정에 걸린 시간의 최근 5초 평균 (영상 읽기 제외)
    안내 소요 시간   : 영상에 화재가 나타난 순간부터 안내를 내보낸 순간까지
"""

from __future__ import annotations
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple
import time

from detector import FIRE, Detection, Frame
from fire_confirm import MAX_GAP_S, WINDOW

WINDOW_S = 5.0
APPEARANCE, FIRST_DETECTION = "appearance", "first_detection"


class PerformanceMeter:
    """영상 시각 t의 프레임은 (started + t)에 화면에 나온 것으로 본다. 처리가 밀리면 그만큼 지연에 더해진다."""

    def __init__(self, fire_at: Optional[Dict[str, float]] = None, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.started = clock()
        self._fire_at = dict(fire_at or {})     # 사람이 미리 확인한 화재 출현 시각 (영상 시각)
        self._done: Dict[str, Deque[float]] = {}
        self._cost: Deque[Tuple[float, float]] = deque()
        self._recent: Dict[str, Deque[Tuple[float, bool]]] = {}
        self._announced: set = set()
        self.latencies: List[dict] = []

    def frame_done(self, frame: Frame, detections: Sequence[Detection], seconds: float) -> None:
        now = self.clock()
        self._done.setdefault(frame.camera, deque()).append(now)
        if frame.image is not None:             # 영상이 없는 프레임은 검출하지 않으므로 평균에서 뺀다
            self._cost.append((now, seconds))
            recent = self._recent.setdefault(frame.camera, deque(maxlen=WINDOW))
            if recent and frame.t - recent[-1][0] > MAX_GAP_S:
                recent.clear()                  # 화재 판정(fire_confirm)과 같은 기준으로 끊긴 영상을 잇지 않는다
            recent.append((frame.t, any(d.label == FIRE for d in detections)))

    def guidance_issued(self, fires: Sequence[str]) -> None:
        """안내를 내보낸 직후에 부른다. 새로 확정된 화재만 지연을 기록한다."""
        now = self.clock()
        for cam in fires:
            if cam in self._announced:
                continue
            first = next((t for t, hit in self._recent.get(cam, ()) if hit), None)
            appeared = self._fire_at.pop(cam, None)     # 같은 구역의 두 번째 화재에는 쓰지 않는다
            if first is None:
                continue
            known = appeared is not None and appeared <= first
            self.latencies.append({"camera": cam, "basis": APPEARANCE if known else FIRST_DETECTION,
                                   "seconds": now - self.started - (appeared if known else first)})
        self._announced = set(fires)

    def summary(self) -> dict:
        now = self.clock()
        fps = {}
        for cam, times in self._done.items():
            while times and times[0] < now - WINDOW_S:
                times.popleft()
            span = times[-1] - times[0] if times else 0.0
            fps[cam] = (len(times) - 1) / span if span >= 1.0 else None     # 1초도 재지 않은 값은 믿을 수 없다
        while self._cost and self._cost[0][0] < now - WINDOW_S:
            self._cost.popleft()
        ms = 1000 * sum(s for _, s in self._cost) / len(self._cost) if self._cost else None
        return {"fps": fps, "frameMs": ms, "latencies": list(self.latencies)}
