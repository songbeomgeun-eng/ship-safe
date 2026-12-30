#include "communication.h"
#include "led_controller.h"
#include <WiFiClient.h>
#include <WebSocketsClient.h>
#include <ArduinoJson.h>
#include <HTTPClient.h>

static WebSocketsClient webSocket;
static String backendBaseUrl;

static void onWsEvent(WStype_t type, uint8_t* payload, size_t length) {
  if (type == WStype_TEXT) {
    // 백엔드 main.py 의 /ws/state 가 브로드캐스트하는 상태 JSON을 그대로 LED에 반영
    ledControllerApplyState((const char*)payload);
  }
}

void communicationInit(const char* host, uint16_t port) {
  backendBaseUrl = String("http://") + host + ":" + String(port);
  webSocket.begin(host, port, "/ws/state");
  webSocket.onEvent(onWsEvent);
  webSocket.setReconnectInterval(3000);
}

void communicationLoop() {
  webSocket.loop();
}

static void postJson(const String& path, const String& jsonBody) {
  HTTPClient http;
  http.begin(backendBaseUrl + path);
  http.addHeader("Content-Type", "application/json");
  http.POST(jsonBody);
  http.end();
}

void communicationSendFireEvent(const char* nodeId, float temperature, float smoke, float intensity) {
  StaticJsonDocument<256> doc;
  doc["nodeId"] = nodeId;
  doc["temperature"] = temperature;
  doc["smoke"] = smoke;
  doc["intensity"] = intensity;
  String body;
  serializeJson(doc, body);
  postJson("/api/fire", body);
}

void communicationSendSensorReading(const char* nodeId, SensorReading reading) {
  // 섹션 11: 백엔드 main.py 의 POST /api/sensor 로 실측값을 전송한다.
  // 파이프라인: ESP32 센서 -> /api/sensor -> AI Prediction -> Risk Engine
  //            -> Safety Rule(온도/화염 임계값 강제) -> Route Engine -> /ws/state 브로드캐스트
  StaticJsonDocument<256> doc;
  doc["nodeId"] = nodeId;
  doc["temperature"] = reading.temperature;
  doc["smoke"] = reading.smoke;
  doc["flame"] = reading.flame;
  String body;
  serializeJson(doc, body);
  postJson("/api/sensor", body);
}

void communicationSendReset() {
  HTTPClient http;
  http.begin(backendBaseUrl + "/api/reset");
  http.addHeader("Content-Type", "application/json");
  http.POST("{}");
  http.end();
}
