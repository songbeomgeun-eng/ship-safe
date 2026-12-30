"""
position_provider.py

섹션 17: 현재는 사용자가 지도를 클릭해 수동으로 위치를 지정하지만(MVP),
향후 실제 위치추적 장비로 교체할 수 있도록 인터페이스로 분리해 둔다.
Risk/Route Engine은 이 인터페이스의 구체 구현이 무엇인지 알 필요가 없다
(hardware_interfaces.py 의 SensorProvider/LedController 와 동일한 설계 원칙).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional


class PositionProvider(ABC):
    @abstractmethod
    def get_current_position(self) -> str:
        """현재 승조원의 Node ID를 반환한다."""
        raise NotImplementedError

    @abstractmethod
    def set_current_position(self, node_id: str) -> None:
        raise NotImplementedError


class ManualPositionProvider(PositionProvider):
    """MVP 기본 구현: 지도 클릭(API 호출)으로 위치를 수동 지정."""

    def __init__(self, default_position: str = "D3_2_C"):
        self._position = default_position

    def get_current_position(self) -> str:
        return self._position

    def set_current_position(self, node_id: str) -> None:
        self._position = node_id


# ---------------- 향후 확장용 스텁 (실제 장비 없이는 이 세션에서 구현/검증 불가) ----------------

class UWBPositionProvider(PositionProvider):
    """UWB 앵커/태그 기반 실시간 위치추적으로 교체할 때 사용할 구현체.
    ⚠ 실제 UWB 하드웨어가 없어 이 세션에서는 코드 구조만 제공한다."""

    def __init__(self, anchor_config: Optional[dict] = None):
        self.anchor_config = anchor_config or {}

    def get_current_position(self) -> str:
        raise NotImplementedError("UWB 앵커 연동 후 삼변측량 결과를 가장 가까운 Node ID로 매핑해야 합니다.")

    def set_current_position(self, node_id: str) -> None:
        raise NotImplementedError("UWB Provider는 외부에서 위치를 강제로 설정하지 않습니다.")


class BLEPositionProvider(PositionProvider):
    """BLE 비콘 근접 기반 위치추정으로 교체할 때 사용할 구현체. (미구현 스텁)"""

    def get_current_position(self) -> str:
        raise NotImplementedError("BLE 비콘 RSSI 기반 근접 Node 매핑을 구현하세요.")

    def set_current_position(self, node_id: str) -> None:
        raise NotImplementedError


class RFIDPositionProvider(PositionProvider):
    """출입구 RFID 태그 리더 기반 위치추정으로 교체할 때 사용할 구현체. (미구현 스텁)"""

    def get_current_position(self) -> str:
        raise NotImplementedError("RFID 리더 통과 이벤트를 Node ID로 매핑하세요.")

    def set_current_position(self, node_id: str) -> None:
        raise NotImplementedError
