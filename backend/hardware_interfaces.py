"""
hardware_interfaces.py

섹션 15/16/17 요구사항: Risk Engine / Route Engine이 특정 하드웨어나 통신 방식에
종속되지 않도록, 아래 인터페이스를 통해서만 하드웨어와 상호작용한다.

지금 당장 실제 ESP32가 연결되어 있지 않아도 Mock*Provider 로 전체 파이프라인을
끝까지 실행/테스트할 수 있고, 실제 장비가 준비되면 ESP32*Provider 로 교체만 하면 된다.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict


class SensorProvider(ABC):
    @abstractmethod
    def read(self, node_id: str) -> dict:
        """{'temperature':..., 'smoke':..., 'flame': bool} 형태로 반환."""
        raise NotImplementedError


class LedController(ABC):
    @abstractmethod
    def set_zone_color(self, node_id: str, color: str) -> None:
        """color: 'GREEN' | 'YELLOW' | 'ORANGE' | 'RED' | 'OFF'"""
        raise NotImplementedError

    @abstractmethod
    def flash_route(self, path: list[str]) -> None:
        raise NotImplementedError


class VoiceController(ABC):
    @abstractmethod
    def speak(self, zone_id: str, message: str) -> None:
        raise NotImplementedError


class CommunicationProvider(ABC):
    @abstractmethod
    def send(self, topic: str, payload: dict) -> None:
        raise NotImplementedError

    @abstractmethod
    def is_connected(self) -> bool:
        raise NotImplementedError


# ---------------- Mock 구현 (하드웨어 없이 전체 파이프라인 실행) ----------------

class MockSensorProvider(SensorProvider):
    def __init__(self, sim_state):
        self.sim_state = sim_state

    def read(self, node_id: str) -> dict:
        f = self.sim_state.fires.get(node_id)
        if f:
            return {"temperature": f["temperature"], "smoke": f["smoke"], "flame": f["intensity"] > 0.6}
        return {"temperature": 22, "smoke": 0, "flame": False}


class MockLedController(LedController):
    def __init__(self):
        self.state: Dict[str, str] = {}

    def set_zone_color(self, node_id: str, color: str) -> None:
        self.state[node_id] = color

    def flash_route(self, path: list[str]) -> None:
        for nid in path:
            self.state[nid] = "GREEN"


class MockVoiceController(VoiceController):
    def __init__(self):
        self.last_messages: Dict[str, str] = {}

    def speak(self, zone_id: str, message: str) -> None:
        self.last_messages[zone_id] = message


class MockCommunicationProvider(CommunicationProvider):
    def __init__(self):
        self.connected = True
        self.sent: list[tuple] = []

    def send(self, topic: str, payload: dict) -> None:
        self.sent.append((topic, payload))

    def is_connected(self) -> bool:
        return self.connected


# ---------------- ESP32 연동용 스텁 (실제 장비 연결 시 구현) ----------------

class ESP32CommunicationProvider(CommunicationProvider):
    """
    실제 ESP32 연결 시 사용할 구현체.
    Wi-Fi(HTTP/WebSocket) 로 시작하고, 이후 Ethernet/RS-485/CAN 으로 교체 가능하도록
    이 클래스 내부만 바꾸면 되게 설계되어 있다 (Risk/Route Engine은 변경 불필요).

    ⚠ 이 클래스는 실제 ESP32 장비 없이는 이 세션에서 테스트할 수 없어 코드만 제공한다.
    """

    def __init__(self, host: str, port: int = 80):
        self.host = host
        self.port = port
        self.connected = False

    def send(self, topic: str, payload: dict) -> None:
        # 예: requests.post(f"http://{self.host}:{self.port}/{topic}", json=payload)
        raise NotImplementedError("실제 ESP32 장비 연결 후 HTTP/WebSocket 클라이언트 코드를 구현하세요.")

    def is_connected(self) -> bool:
        return self.connected
