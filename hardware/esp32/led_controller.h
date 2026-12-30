/*
  led_controller.h / .ino
  WS2812B LED strip 제어. Route 상태를 GREEN 흐름 애니메이션으로, 위험 구역은 RED로 표시한다.
  실제 LED_COUNT / PIN 은 현장 배선에 맞게 조정해야 한다.
*/
#pragma once
#include <Adafruit_NeoPixel.h>

#define LED_PIN     27
#define LED_COUNT   60

extern Adafruit_NeoPixel strip;

void ledControllerInit();
void ledControllerSetZoneColor(int zoneIndex, const char* color); // "GREEN"|"YELLOW"|"ORANGE"|"RED"|"OFF"
void ledControllerApplyState(const char* stateJson);
