/*
  main.ino
  SHIP-SAFE ESP32 Hardware Controller

  ⚠ 이 파일은 실제 ESP32 장비 및 Arduino 툴체인이 없는 이 세션에서는
     컴파일/업로드하여 검증하지 못했다. 백엔드의 hardware_interfaces.py 와
     동일한 역할 분리(LED / Sensor / Communication)를 그대로 반영한 코드다.

  역할:
    - Wi-Fi로 백엔드(FastAPI)에 연결
    - 버튼 입력으로 화재/연기 시뮬레이션 트리거 (실제 화재 사용 금지)
    - led_controller.ino 의 함수로 WS2812B LED 상태 갱신
    - sensor_controller.ino 의 함수로 온도/연기/화염 센서 값을 주기적으로 전송
    - communication.ino 의 함수로 백엔드와 HTTP/WebSocket 통신

  필요 라이브러리 (Arduino Library Manager):
    - WiFi.h (ESP32 core)
    - WebSocketsClient (links2004/arduinoWebSockets)
    - Adafruit_NeoPixel (WS2812B 제어)
    - ArduinoJson
*/

#include <WiFi.h>
#include "led_controller.h"
#include "sensor_controller.h"
#include "communication.h"

const char* WIFI_SSID = "SHIP-SAFE-DEMO";
const char* WIFI_PASSWORD = "changeme";
const char* BACKEND_HOST = "192.168.1.100";
const uint16_t BACKEND_PORT = 8000;

const int BUTTON_FIRE_PIN = 25;
const int BUTTON_RESET_PIN = 26;

// 이 ESP32 장치가 물리적으로 설치된 Node ID (섹션 11: 센서 데이터는 특정 Node에 귀속된다).
// 배선 위치에 맞는 실제 Node ID로 배포 시 변경한다 (예: 격실별로 ESP32 1대씩 설치).
const char* SENSOR_NODE_ID = "D3_1_P";

void setup() {
  Serial.begin(115200);
  pinMode(BUTTON_FIRE_PIN, INPUT_PULLUP);
  pinMode(BUTTON_RESET_PIN, INPUT_PULLUP);

  ledControllerInit();
  sensorControllerInit();

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    Serial.println("WiFi 연결 대기중...");
  }
  Serial.println("WiFi 연결 완료");

  communicationInit(BACKEND_HOST, BACKEND_PORT);
}

unsigned long lastSensorSend = 0;

void loop() {
  communicationLoop();  // WebSocket 상태 수신 → ledControllerApplyState() 호출

  if (digitalRead(BUTTON_FIRE_PIN) == LOW) {
    communicationSendFireEvent("D3_1_P", 360.0, 70.0, 0.85);  // 시뮬레이션 버튼 입력
    delay(400); // 디바운스
  }
  if (digitalRead(BUTTON_RESET_PIN) == LOW) {
    communicationSendReset();
    delay(400);
  }

  if (millis() - lastSensorSend > 2000) {
    SensorReading r = sensorControllerRead();
    communicationSendSensorReading(SENSOR_NODE_ID, r);
    lastSensorSend = millis();
  }
}
