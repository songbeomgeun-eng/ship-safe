"""
live_demo.py

시연 모드(video_demo.run)를 별도 스레드에서 실행하고, 결과를 웹 지도에 보낼 JSON으로 바꾼다.
브라우저는 계산하지 않고 이 값을 그대로 그리므로 화면과 음성 안내가 항상 같은 결과를 쓴다.
"""

from __future__ import annotations
from dataclasses import asdict, is_dataclass
from itertools import takewhile
from typing import Any, Callable, List, Optional
import math
import queue
import threading

from camera_monitor import CameraMonitor, Snapshot
from fire_confirm import CLEAR_SECONDS
from observation import UNKNOWN
from risk_engine import STATUS_ORDER
from ship_layout import ShipGraph
from video_demo import DemoSetup, run
from voice_guide import LANGUAGES, VoicePlayer, render_text

# 화면 표시용 연기 등급. 카메라 모드에서는 온도를 모르므로 위험도 점수만으로는 짙은 연기도 '안전'으로 보인다.
DISPLAY_SMOKE_MEDIUM = 10.0     # % (가정값)
DISPLAY_SMOKE_HIGH = 30.0       # % (제안서의 고농도 구간 기준 0.3)
LOG_LINES = 50


def json_safe(value: Any) -> Any:
    """무한대와 NaN은 JSON에 없는 값이라 응답이 통째로 실패한다. None으로 바꾼다."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def display_status(status: str, smoke: float, source: str) -> str:
    """지도 색상용 등급. 경로 계산에는 쓰지 않는다. 관측이 닿지 않은 곳은 '안전'이 아니라 '미확인'이다."""
    if source == UNKNOWN and status == "LOW":
        return "UNKNOWN"
    by_smoke = "HIGH" if smoke >= DISPLAY_SMOKE_HIGH else "MEDIUM" if smoke >= DISPLAY_SMOKE_MEDIUM else "LOW"
    return max(status, by_smoke, key=STATUS_ORDER.index)


def snapshot_payload(snap: Snapshot) -> dict:
    return json_safe({
        "states": snap.states,
        "unobserved": snap.unobserved,
        "clearSeconds": snap.clear_seconds,
        "fires": snap.fires,
        "risk": {nid: {"smoke": r.smoke, "riskScore": r.risk_score,
                       "source": snap.smoke_source.get(nid, UNKNOWN),
                       "status": display_status(r.status, r.smoke, snap.smoke_source.get(nid, UNKNOWN))}
                 for nid, r in snap.risk.items()},
        "edges": {eid: {"smokeExposure": e.smoke_exposure, "doorState": e.door_state, "blocked": e.blocked}
                  for eid, e in snap.edges.items()},
        "route": snap.route,
        "diagnosis": snap.diagnosis,
    })


class LiveDemo:
    """publish(payload)는 상태가 바뀔 때마다 작업 스레드에서 호출된다."""

    def __init__(self, setup: DemoSetup, publish: Callable[[dict], None] = lambda payload: None,
                 player: Optional[VoicePlayer] = None):
        self.setup, self.publish, self.player = setup, publish, player
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._commands: queue.SimpleQueue = queue.SimpleQueue()
        self.position = setup.position
        self.payload = self._base()

    def _base(self) -> dict:
        return {"available": True, "running": False, "finished": False, "error": None, "t": 0.0,
                "simulated": self.setup.simulated, "serverVoice": self.player is not None, "cameras": self.setup.cameras, "position": self.position,
                "clearRequired": CLEAR_SECONDS, "log": [], "guidance": None, "guidanceId": 0, "snapshot": None}

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """처음부터 다시 시작한다."""
        with self._lock:
            self._halt()
            self._stop, self._commands = threading.Event(), queue.SimpleQueue()
            self._thread = threading.Thread(target=self._work, args=(self._stop, self._commands), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._halt()
            self.position = self.setup.position     # 다음 시연은 처음 위치에서 시작한다
            self.payload = self._base()
            self.publish(self.payload)

    def _halt(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self.player:
            self.player.stop()

    def acknowledge(self, camera: str) -> None:
        if camera not in self.setup.cameras:
            raise ValueError(f"카메라가 없는 구역입니다: {camera}")
        self._commands.put(("ack", camera))

    def set_position(self, node_id: str) -> None:
        node = ShipGraph().nodes.get(node_id)
        if node is None or node.type == "sink":
            raise ValueError(f"지도에 없는 구역입니다: {node_id}")
        self.position = node_id
        if self.running:
            self._commands.put(("position", node_id))
        else:
            self.payload = {**self.payload, "position": node_id}
            self.publish(self.payload)

    def _work(self, stop: threading.Event, commands: queue.SimpleQueue) -> None:
        payload = {**self._base(), "running": True}
        log: List[dict] = []
        try:
            monitor = CameraMonitor(ShipGraph(), self.setup.cameras, self.position)
            sources = {cam: takewhile(lambda f: not stop.is_set(), frames)
                       for cam, frames in self.setup.make_sources().items()}
            for t, notes, snap in run(monitor, sources, self.setup.detector, realtime=True,
                                      commands=commands, every_evaluation=True):
                if stop.is_set():
                    return
                log = [{"t": t, "text": n} for n in reversed(notes)] + log
                payload = {**payload, "t": t, "log": log[:LOG_LINES], "position": monitor.position,
                           "snapshot": snapshot_payload(snap)}
                if snap.guidance:
                    payload["guidance"] = {lang: render_text(snap.guidance, lang) for lang in LANGUAGES}
                    payload["guidanceId"] += 1
                    if self.player:
                        self.player.play(snap.guidance)
                self.payload = payload
                self.publish(payload)
            if stop.is_set():
                return
            payload = {**payload, "running": False, "finished": True}
        except Exception as e:      # 스레드의 오류는 그냥 두면 사라지므로 화면에 알린다
            payload = {**payload, "running": False, "error": f"{type(e).__name__}: {e}"}
        self.payload = payload
        self.publish(payload)
