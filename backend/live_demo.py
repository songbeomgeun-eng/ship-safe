"""
live_demo.py

시연 모드(video_demo.run)를 별도 스레드에서 실행하고, 결과를 웹 지도에 보낼 JSON으로 바꾼다.
브라우저는 계산하지 않고 이 값을 그대로 그리므로 화면과 음성 안내가 항상 같은 결과를 쓴다.
"""

from __future__ import annotations
from dataclasses import asdict, is_dataclass
from itertools import takewhile
from typing import Any, Callable, Dict, List, Optional, Tuple
import math
import queue
import threading

from camera_monitor import CameraMonitor, Snapshot, is_blocked
from detector import Detection, Frame
from fire_confirm import CLEAR_SECONDS
from frame_image import data_url
from observation import UNKNOWN
from occupancy import OccupancyTracker
from performance import PerformanceMeter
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
        self._frames: Dict[str, Tuple[Frame, List[Detection]]] = {}     # 카메라별 가장 최근 프레임 (메모리에만 둔다)
        self.payload = self._base()

    def _base(self) -> dict:
        return {"available": True, "running": False, "finished": False, "error": None, "t": 0.0,
                "simulated": self.setup.simulated, "serverVoice": self.player is not None,
                "simulatedVideo": self.setup.simulated_video, "cameras": self.setup.cameras, "position": self.position,
                "people": None, "peopleSimulated": bool(self.setup.people and self.setup.people.simulated),
                "performance": None,
                "clearRequired": CLEAR_SECONDS, "log": [], "guidance": None, "guidanceId": 0, "snapshot": None}

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """처음부터 다시 시작한다."""
        with self._lock:
            self._halt()
            self._frames = {}
            self._stop, self._commands = threading.Event(), queue.SimpleQueue()
            self._thread = threading.Thread(target=self._work, args=(self._stop, self._commands), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._halt()
            self.position = self.setup.position     # 다음 시연은 처음 위치에서 시작한다
            self._frames = {}
            self.payload = self._base()
            self.publish(self.payload)

    def frames(self) -> List[dict]:
        """화면에 보여 줄 카메라별 최근 영상과 그 영상의 검출 상자. 요청이 있을 때만 압축한다."""
        latest, result = self._frames, []
        for cam in self.setup.cameras:
            frame, detections = latest.get(cam, (None, []))
            image = frame.image if frame else None
            result.append({
                "camera": cam, "t": frame.t if frame else None,
                "image": data_url(image) if image is not None else None,
                # 모의 검출의 신뢰도는 잰 값이 아니므로 보내지 않는다
                "boxes": [{"label": d.label, "box": d.box,
                           "confidence": None if self.setup.simulated else d.confidence} for d in detections]})
        return result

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
            people = OccupancyTracker(self.setup.people) if self.setup.people else None
            meter = PerformanceMeter(self.setup.fire_at)
            frames = self._frames

            def on_frame(frame: Frame, detections: List[Detection], seconds: float) -> None:
                meter.frame_done(frame, detections, seconds)
                frames[frame.camera] = (frame, detections)
                if people and not is_blocked(frame.image):
                    people.update(frame)

            for t, notes, snap in run(monitor, sources, self.setup.detector, realtime=True, commands=commands,
                                      every_evaluation=True, on_frame=on_frame, started=meter.started):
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
                    meter.guidance_issued(snap.fires)
                payload["performance"] = json_safe(meter.summary())
                if people:
                    payload["people"] = {cam: {"count": z.count, "at": z.at, "current": cam not in snap.unobserved}
                                         for cam, z in people.zones.items()}
                self.payload = payload
                self.publish(payload)
            if stop.is_set():
                return
            payload = {**payload, "running": False, "finished": True}
        except Exception as e:      # 스레드의 오류는 그냥 두면 사라지므로 화면에 알린다
            payload = {**payload, "running": False, "error": f"{type(e).__name__}: {e}"}
        self.payload = payload
        self.publish(payload)
