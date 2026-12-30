"""
voice_guide.py

한국어·영어 음성 안내. 미리 만들어 둔 구문 음성(WAV)을 탐색 결과에 따라 이어 붙여 재생한다.
음성 합성 서버나 인터넷을 쓰지 않는다 (제안서 핵심 기술 5).

    build_guidance() : 경로와 화재 -> 구문 키 목록 (언어와 무관)
    render_text()    : 구문 키 -> 문장 (화면 표시용)
    VoicePlayer      : 구문 키 -> WAV 이어 붙이기 -> 재생

문구는 예시이며 실제 적용할 때는 해당 선박의 비상 대응 절차에 맞춘다.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence
import io
import os
import subprocess
import tempfile
import time
import wave

from route_engine import RouteResult
from ship_layout import DECK_DEFS, ShipGraph

LANGUAGES = ("ko", "en")
VOICE_DIR = Path(__file__).resolve().parents[1] / "assets" / "voice"

ROOM_EN = {
    "함교": "bridge", "통신실": "radio room", "지휘통제실": "command and control room", "레이더실": "radar room",
    "헬기격납고": "helicopter hangar", "통신전자실": "communications electronics room", "전투체계실": "combat system room",
    "무장구역": "weapons area", "VLS 구역": "launch system area", "생활공간": "living area", "의무실": "sick bay",
    "승조원 침실 A": "crew quarters A", "식당": "mess hall", "승조원 침실 B": "crew quarters B", "휴게실": "lounge",
    "기어룸": "gear room", "가스터빈 엔진실": "gas turbine room", "발전실": "generator room",
    "연료저장구역": "fuel storage area", "추진기관실": "propulsion room", "배관구역": "piping area",
    "전기전자장비실": "electrical equipment room", "장비창고": "equipment storage", "저장고 A": "storeroom A",
    "저장고 B": "storeroom B",
}
SIDES = {"P": ("좌현 통로", "port side passage"), "C": ("중앙 통로", "center passage"),
         "S": ("우현 통로", "starboard passage")}


def _build_phrases() -> Dict[str, Dict[str, str]]:
    p = {
        "fire": ("화재 발생.", "Fire on"),
        "changed": ("경로 변경.", "Route changed."),
        "leave_room": ("통로로 나가십시오.", "Go out to the passage."),
        "exit_EXIT_FWD": ("전방 비상 출구로 대피하십시오.", "Evacuate through the forward emergency exit."),
        "exit_EXIT_AFT": ("후방 비상 출구로 대피하십시오.", "Evacuate through the aft emergency exit."),
        "arrived": ("비상 출구에 도착했습니다.", "You have reached the emergency exit."),
        "no_route": ("이동하지 말고 문을 닫은 뒤 구조를 기다리십시오.",
                     "Stay where you are. Close the door and wait for rescue."),
    }
    p["cleared"] = ("화재 경보 해제. 담당자의 안내에 따르십시오.", "Fire alarm cleared. Follow the instructions of the crew.")
    for deck in DECK_DEFS:
        p[f"up_{deck['id']}"] = (f"계단으로 {deck['id']}번 갑판까지 올라가십시오.", f"Take the stairs up to deck {deck['id']}.")
        p[f"down_{deck['id']}"] = (f"계단으로 {deck['id']}번 갑판까지 내려가십시오.", f"Take the stairs down to deck {deck['id']}.")
        p[f"deck_{deck['id']}"] = (f"{deck['id']}번 갑판", f"deck {deck['id']},")
        for i, (_, _, name) in enumerate(deck["rooms"]):
            p[f"place_D{deck['id']}_R{i}"] = (name.replace("VLS 구역", "발사체계 구역"), ROOM_EN[name] + ".")
    for side, (ko, en) in SIDES.items():
        p[f"place_{side}"] = (ko, en + ".")
        p[f"cross_{side}"] = (f"{ko}로 이동하십시오.", f"Take the {en}.")
        p[f"fwd_{side}"] = (f"{ko}를 따라 선수 방향으로 이동하십시오.", f"Follow the {en} toward the bow.")
        p[f"aft_{side}"] = (f"{ko}를 따라 선미 방향으로 이동하십시오.", f"Follow the {en} toward the stern.")
    p["place_EXIT_FWD"] = ("전방 비상 출구", "forward emergency exit.")
    p["place_EXIT_AFT"] = ("후방 비상 출구", "aft emergency exit.")
    return {key: dict(zip(LANGUAGES, text)) for key, text in p.items()}


PHRASES = _build_phrases()

# 안내 하나는 '문장'의 목록이고, 문장은 구문 키의 목록이다. 화재 문장만 언어별로 어순이 다르다.
Sentence = List[str]


def _fire_sentence(graph: ShipGraph, node_id: str) -> Sentence:
    n = graph.nodes[node_id]
    place = f"place_{n.side}" if n.type == "corridor" else f"place_{node_id}"
    return ["fire", f"deck_{n.deck}", place]


def _step(graph: ShipGraph, a_id: str, b_id: str) -> str:
    a, b = graph.nodes[a_id], graph.nodes[b_id]
    if b.type == "exit":
        return f"exit_{b_id}"
    if a.type == "room":
        return "leave_room"
    if a.deck != b.deck:
        return f"up_{b.deck}" if b.deck < a.deck else f"down_{b.deck}"
    if a.side != b.side:
        return f"cross_{b.side}"
    return ("aft_" if b.station > a.station else "fwd_") + b.side


def build_guidance(graph: ShipGraph, route: Optional[RouteResult], fires: Iterable[str] = (),
                   route_changed: bool = False, max_steps: int = 3) -> List[Sentence]:
    """화재 위치 → 경로 변경 여부 → 바로 다음 이동 max_steps개 → 목적지 출구 순으로 안내한다.
    긴 경로를 한 번에 다 말하면 기억하기 어려워 가까운 이동과 최종 목적지만 말한다."""
    result = [_fire_sentence(graph, f) for f in fires]
    if route is None:
        return result + [["no_route"]]
    if len(route.path) < 2:
        return result + [["arrived"]]
    if route_changed:
        result.append(["changed"])
    steps: List[str] = []
    for a, b in zip(route.path, route.path[1:]):
        key = _step(graph, a, b)
        kind = key.split("_")[0]
        if steps and (steps[-1] == key or kind in ("up", "down") and steps[-1].startswith(kind + "_")):
            steps[-1] = key         # 같은 통로는 한 번만, 이어진 계단은 마지막 갑판만 말한다
        else:
            steps.append(key)
    result += [[k] for k in steps[:-1][:max_steps]] + [[steps[-1]]]
    return result


def spoken_keys(guidance: Sequence[Sentence], lang: str) -> List[str]:
    """언어별 어순에 맞춘 재생 순서. 한국어: 갑판-장소-화재 발생 / 영어: Fire on-deck-place."""
    keys: List[str] = []
    for s in guidance:
        keys += [*s[1:], s[0]] if lang == "ko" and s[0] == "fire" else s
    return keys


def render_text(guidance: Sequence[Sentence], lang: str) -> str:
    return " ".join(PHRASES[k][lang] for k in spoken_keys(guidance, lang))


class VoicePlayer:
    """구문 WAV를 이어 붙여 재생한다. 파일은 <폴더>/<언어>/<구문 키>.wav."""

    def __init__(self, voice_dir: Path = VOICE_DIR, languages: Sequence[str] = LANGUAGES):
        self.voice_dir, self.languages = Path(voice_dir), tuple(languages)
        missing = [str(p) for p in map(self._path, *zip(*[(k, la) for la in self.languages for k in PHRASES]))
                   if not p.is_file()]
        if missing:     # 비상시에 일부 구문만 빠진 안내가 나가지 않도록 시작할 때 모두 확인한다
            raise FileNotFoundError(f"음성 파일 {len(missing)}개가 없습니다 (예: {missing[0]}). "
                                    "먼저 python tools/make_voice.py를 실행하세요.")
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)     # 재생 중인 파일을 둘 곳
        self._count, self._ends_at = 0, 0.0
        self._process: Optional[subprocess.Popen] = None

    def _path(self, key: str, lang: str) -> Path:
        return self.voice_dir / lang / f"{key}.wav"

    def compose(self, guidance: Sequence[Sentence], gap_s: float = 0.15) -> bytes:
        """모든 언어의 안내를 차례로 이어 붙인 WAV 데이터를 만든다."""
        out, params = io.BytesIO(), None
        with wave.open(out, "wb") as w:
            for lang in self.languages:
                for key in spoken_keys(guidance, lang):
                    with wave.open(str(self._path(key, lang)), "rb") as r:
                        fmt = r.getparams()[:3]     # 채널 수, 표본 크기, 표본화율
                        if params is None:
                            params = fmt
                            w.setnchannels(fmt[0]), w.setsampwidth(fmt[1]), w.setframerate(fmt[2])
                        elif fmt != params:
                            raise ValueError(f"음성 파일 형식이 서로 다릅니다: {self._path(key, lang)} {fmt} != {params}")
                        w.writeframes(r.readframes(r.getnframes()))
                    w.writeframes(b"\0" * (int(params[2] * gap_s) * params[0] * params[1]))
        return out.getvalue()

    def play(self, guidance: Sequence[Sentence]) -> None:
        """재생을 시작하고 바로 돌아온다. 이전 안내가 나오고 있으면 끊는다 (지난 경로를 계속 말하면 위험하다)."""
        data = self.compose(guidance)
        with wave.open(io.BytesIO(data)) as w:
            duration = w.getnframes() / w.getframerate()
        self._count += 1
        path = os.path.join(self._tmp.name, f"{self._count}.wav")
        with open(path, "wb") as f:
            f.write(data)
        if os.name == "nt":
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            if self._process and self._process.poll() is None:
                self._process.terminate()
                self._process.wait()
            self._process = subprocess.Popen(["aplay", "-q", path])     # 라즈베리파이
        self._ends_at = time.monotonic() + duration

    def stop(self) -> None:
        """나오고 있는 안내를 바로 멈춘다."""
        if os.name == "nt":
            import winsound
            winsound.PlaySound(None, 0)
        elif self._process and self._process.poll() is None:
            self._process.terminate()
            self._process.wait()
        self._ends_at = 0.0

    def wait(self) -> None:
        """나오고 있는 안내가 끝날 때까지 기다린다."""
        time.sleep(max(0.0, self._ends_at - time.monotonic()))

    def close(self) -> None:
        self._tmp.cleanup()


class Announcer:
    """언제 말할지 정한다. 확정 화재가 있을 때만 안내하고, 새 화재나 경로 변경이 있을 때 다시 말한다.
    화재 의심으로 경로가 잠깐 바뀐 경우에는 판정이 날 때까지 최대 HOLD_S초 기다려 짧은 오탐에 안내가 흔들리지 않게 한다."""

    HOLD_S = 3.0        # 가정값. 검출률 70%에서 확정까지 걸리는 시간의 중앙값(1.4초, 계산값)보다 길게 잡았다

    def __init__(self, graph: ShipGraph):
        self.graph = graph
        self._fires: List[str] = []
        self._path: Optional[List[str]] = None
        self._suspect_since: Optional[float] = None

    def update(self, t: float, fires: Sequence[str], suspect: bool,
               route: Optional[RouteResult]) -> Optional[List[Sentence]]:
        """말할 내용이 있으면 안내를, 없으면 None을 반환한다."""
        if not suspect:
            self._suspect_since = None
        elif self._suspect_since is None:
            self._suspect_since = t
        path = route.path if route else None
        if not fires:
            had_fire, self._fires, self._path = bool(self._fires), [], None
            return [["cleared"]] if had_fire else None

        new_fires = [f for f in fires if f not in self._fires]
        first = not self._fires
        changed = not first and path != self._path
        if not new_fires:
            holding = self._suspect_since is not None and t - self._suspect_since < self.HOLD_S
            if not changed or holding:
                self._fires = list(fires)
                return None
        self._fires, self._path = list(fires), path
        return build_guidance(self.graph, route, new_fires, route_changed=changed)
