"""
video_demo.py — 녹화 영상 입력 시연 모드

모의 실행 (영상·모델 없이 흐름만 확인):
    python backend/video_demo.py --script data/demo_detections.json

녹화 영상 + PC 모델:
    python backend/video_demo.py --camera D3_1_C=cam1.mp4 --camera D3_3_C=cam2.mp4 --detector onnx --model best.onnx

녹화 영상 + NPU 모델 (개발키트):
    python backend/video_demo.py --camera D3_1_C=cam1.mp4 --detector deepx --model best_deepx_model
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Tuple
import argparse
import heapq
import json
import queue
import time

from camera_monitor import CameraMonitor, Snapshot
from detector import DeepxDetector, Detection, Detector, Frame, OnnxDetector, ScriptedDetector
from occupancy import ScriptedPeopleCounter
from ship_layout import ShipGraph
from voice_guide import LANGUAGES, Announcer, VoicePlayer, render_text
from video_source import simulated_frames, video_frames

EVALUATE_EVERY_S = 1.0      # 상태 변화가 없어도 연기 농도 변화를 반영해 다시 계산하는 주기

STATE_KO = {"NORMAL": "정상", "SUSPECT": "화재 의심", "CONFIRMED": "화재 확정"}


def run(monitor: CameraMonitor, sources: Dict[str, Iterator[Frame]], detector: Detector,
        acks: List[Tuple[str, float]] = (), realtime: bool = False,
        commands: Optional[queue.SimpleQueue] = None,
        every_evaluation: bool = False,
        on_frame: Optional[Callable[[Frame, List[Detection], float], None]] = None,
        started: Optional[float] = None) -> Iterator[Tuple[float, List[str], Snapshot]]:
    """모든 카메라의 프레임을 시간순으로 처리하고, 판정·경로·안내가 바뀔 때마다
    (시각, 바뀐 내용, 전체 상태)를 내보낸다. 처음 상태는 항상 한 번 내보낸다.

    commands: 실행 중에 받는 조작. ("ack", 카메라 구역) 또는 ("position", 새 위치)
    every_evaluation: 바뀐 내용이 없어도 다시 계산할 때마다 내보낸다 (화면 갱신용)
    on_frame: 프레임을 처리할 때마다 (프레임, 검출 결과, 검출과 판정에 걸린 초)로 부른다 (영상 표시와 성능 측정용)
    started: 영상 시각 0초에 해당하는 time.monotonic() 값"""
    acks = sorted(acks, key=lambda a: a[1])
    names = monitor.graph.nodes
    announcer = Announcer(monitor.graph)
    prev: Optional[Snapshot] = None
    next_eval = 0.0
    ended: List[str] = []
    lost = set()
    started = time.monotonic() if started is None else started

    for frame in heapq.merge(*_with_end_marks(sources), key=lambda f: f.t):
        if realtime:
            time.sleep(max(0.0, started + frame.t - time.monotonic()))
        notes = []
        pressed = []
        while acks and acks[0][1] <= frame.t:
            pressed.append(acks.pop(0))
        while commands is not None and not commands.empty():
            kind, value = commands.get()
            if kind == "ack":
                pressed.append((value, frame.t))
            else:
                monitor.position = value
                notes.append(f"현재 위치: {value}({names[value].name})")
        for cam, t in pressed:
            ok = monitor.acknowledge(cam, t)
            notes.append(f"담당자 확인: {cam} " + ("화재 해제" if ok else "해제 거부 (30초 연속 미검출 조건 미충족)"))

        if isinstance(frame, _EndMark):
            ended.append(frame.camera)
            notes.append(f"영상 종료: {frame.camera}")
            changed = False
        else:
            begin = time.perf_counter()
            detections = detector.detect(frame) if frame.image is not None else []
            changed = monitor.update(frame, detections)
            if on_frame:
                on_frame(frame, detections, time.perf_counter() - begin)
        for cam in ended:
            monitor.video_ended(cam, frame.t)

        if not (changed or notes or frame.t >= next_eval):
            continue
        next_eval = frame.t + EVALUATE_EVERY_S
        now = monitor.evaluate()
        for cam, state in now.states.items():
            if prev is None or prev.states[cam] != state:
                if prev is not None or state != "NORMAL":
                    notes.append(f"판정: {cam}({names[cam].name}) {STATE_KO[state]}")
        if prev is not None:
            for c in now.unobserved:
                if c not in prev.unobserved:
                    lost.add(c)
                    notes.append(f"미관측: {c} (주변 값으로 추정)")
            for c in sorted(lost - set(now.unobserved)):    # 시작 직후 첫 영상은 '재개'가 아니다
                lost.remove(c)
                notes.append(f"관측 재개: {c}")
        path = now.route.path if now.route else None
        if prev is None or path != (prev.route.path if prev.route else None):
            notes.append("경로: " + (" → ".join(path) if path else "없음"))
        now.guidance = announcer.update(frame.t, now.fires, "SUSPECT" in now.states.values(), now.route)
        prev = now
        if notes or now.guidance or every_evaluation:
            yield frame.t, notes, now


class _EndMark(Frame):
    """영상이 끝났음을 알리는 표시."""


def _with_end_marks(sources: Dict[str, Iterator[Frame]]):
    def stream(camera, frames):
        t = 0.0
        for f in frames:
            t = f.t
            yield f
        yield _EndMark(camera, t)
    return [stream(c, s) for c, s in sources.items()]


def _pair(text: str, sep: str) -> Tuple[str, str]:
    left, found, right = text.partition(sep)
    if not (found and left and right):
        raise argparse.ArgumentTypeError(f"'{sep}'로 구분해 입력하세요: {text}")
    return left, right


@dataclass
class DemoSetup:
    """명령줄 옵션을 해석한 결과. 터미널 시연과 웹 시연이 함께 쓴다."""
    cameras: List[str]
    make_sources: Callable[[], Dict[str, Iterator[Frame]]]      # 호출할 때마다 처음부터 다시 읽는다
    detector: Detector
    position: str
    acks: List[Tuple[str, float]]
    simulated: bool                                             # 검출 결과가 모의 시간표인가
    simulated_video: bool = False                               # 입력 영상도 모의 화면인가
    people: Optional[ScriptedPeopleCounter] = None              # 인원 계수기. 없으면 인원을 표시하지 않는다
    fire_at: Dict[str, float] = field(default_factory=dict)     # 영상에 화재가 나타나는 시각 (지연 측정용)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--camera", action="append", default=[], type=lambda s: _pair(s, "="),
                   metavar="구역=영상파일", help="여러 번 쓸 수 있다")
    p.add_argument("--detector", choices=["scripted", "onnx", "deepx"], default="scripted")
    p.add_argument("--model", help="onnx 파일 또는 *_deepx_model 폴더")
    p.add_argument("--script", help="모의 검출 시간표(JSON)")
    p.add_argument("--position", default="D3_2_C", help="대피자의 현재 구역")
    p.add_argument("--fire-at", action="append", default=[], type=lambda s: _pair(s, "@"), metavar="구역@초",
                   help="영상에 화재가 나타나는 시각. 사람이 영상을 보고 확인해 넣는다 (웹 화면의 지연 측정용)")
    p.add_argument("--voice", action="store_true", help="음성 안내 재생 (영상 속도로 실행, tools/make_voice.py 먼저 실행)")


def prepare(p: argparse.ArgumentParser, a: argparse.Namespace) -> DemoSetup:
    script = None
    if a.detector == "scripted":
        if not a.script:
            p.error("모의 검출기에는 --script가 필요합니다")
        with open(a.script, encoding="utf-8") as f:
            script = json.load(f)
        detector: Detector = ScriptedDetector({c: v["events"] for c, v in script["cameras"].items()})
        print("[모의] 검출 결과는 미리 정한 시간표입니다. 모델의 검출 성능과 관계없습니다.")
    else:
        if not a.model or not a.camera:
            p.error("--model과 --camera가 필요합니다")
        detector = OnnxDetector(a.model) if a.detector == "onnx" else DeepxDetector(a.model)

    def make_sources() -> Dict[str, Iterator[Frame]]:
        if a.camera:
            return {cam: video_frames(cam, path) for cam, path in a.camera}
        return {cam: simulated_frames(cam, script["duration"], v.get("blocked", []))
                for cam, v in script["cameras"].items()}

    cameras = list(dict(a.camera) or script["cameras"])
    CameraMonitor(ShipGraph(), cameras, a.position)     # 구역 이름이 틀렸으면 시작하기 전에 알린다
    scripted = script["cameras"] if script else {}
    fire_at = {c: v["fire_at"] for c, v in scripted.items() if "fire_at" in v}
    try:
        fire_at.update({c: float(t) for c, t in a.fire_at})
    except ValueError:
        p.error("--fire-at의 시각은 숫자(초)로 입력하세요")
    unknown = set(dict(a.fire_at)) - set(cameras)
    if unknown:
        p.error(f"--fire-at에 카메라가 없는 구역이 있습니다: {', '.join(sorted(unknown))}")
    people = {c: v["people"] for c, v in scripted.items() if "people" in v and c in cameras}
    return DemoSetup(cameras, make_sources, detector, a.position,
                     [(x["camera"], x["at"]) for x in (script or {}).get("acks", [])], script is not None,
                     simulated_video=not a.camera, people=ScriptedPeopleCounter(people) if people else None,
                     fire_at=fire_at)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="SHIP-SAFE 녹화 영상 시연 모드")
    add_arguments(p)
    p.add_argument("--ack", action="append", default=[], type=lambda s: _pair(s, "@"),
                   metavar="구역@초", help="담당자가 화재 해제를 누르는 시각")
    p.add_argument("--realtime", action="store_true", help="영상 속도에 맞춰 실행")
    a = p.parse_args(argv)
    setup = prepare(p, a)
    player = VoicePlayer() if a.voice else None
    acks = [(c, float(t)) for c, t in a.ack] or setup.acks

    monitor = CameraMonitor(ShipGraph(), setup.cameras, setup.position)
    for t, notes, snap in run(monitor, setup.make_sources(), setup.detector, acks, a.realtime or a.voice):
        for i, note in enumerate(notes):
            print(f"{t:6.1f}s  {note}" if i == 0 else f"{'':9}{note}")
        if snap.guidance:
            for lang in LANGUAGES:
                print(f"{'':9}음성({lang}): {render_text(snap.guidance, lang)}")
            if player:
                player.play(snap.guidance)
    if player:
        player.wait()
        player.close()


if __name__ == "__main__":
    main()
