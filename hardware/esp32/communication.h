#pragma once
#include "sensor_controller.h"

/*
  통신 계층 추상화.
  지금은 Wi-Fi + WebSocket 으로 구현하지만, 함정 내부 금속 구조물로 인한
  무선 신뢰성 문제를 고려해 향후 Ethernet / RS-485 / CAN 으로 교체할 수 있도록
  이 파일(및 .ino 구현)만 바꾸면 되게 분리해두었다. main.ino / led_controller /
  sensor_controller 는 통신 방식에 의존하지 않는다.
*/

void communicationInit(const char* host, uint16_t port);
void communicationLoop();
void communicationSendFireEvent(const char* nodeId, float temperature, float smoke, float intensity);
void communicationSendSensorReading(const char* nodeId, SensorReading reading);
void communicationSendReset();
