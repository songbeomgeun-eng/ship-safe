#include "led_controller.h"
#include <ArduinoJson.h>

Adafruit_NeoPixel strip(LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800);

static uint32_t colorFor(const char* color) {
  if (strcmp(color, "GREEN") == 0)  return strip.Color(0, 255, 60);
  if (strcmp(color, "YELLOW") == 0) return strip.Color(255, 200, 0);
  if (strcmp(color, "ORANGE") == 0) return strip.Color(255, 110, 0);
  if (strcmp(color, "RED") == 0)    return strip.Color(255, 20, 20);
  return strip.Color(0, 0, 0); // OFF
}

void ledControllerInit() {
  strip.begin();
  strip.show();
}

void ledControllerSetZoneColor(int zoneIndex, const char* color) {
  if (zoneIndex < 0 || zoneIndex >= LED_COUNT) return;
  strip.setPixelColor(zoneIndex, colorFor(color));
  strip.show();
}

/*
  Node ID(예: "D3_1_P") ↔ 실제 LED strip 상의 zoneIndex 매핑 테이블.
  이것만은 배선을 마친 뒤 실제 현장에서 채워 넣어야 하는 유일한 부분이다
  (온도/연기 임계값, 색상 매핑 등 다른 모든 로직은 이미 완성되어 있다).
  아래는 예시이며, 실제 배포 시 ship_layout.json 의 nodes 목록과
  현장 LED strip 배선 순서를 대조해 채운다.
*/
struct ZoneMapping { const char* nodeId; int zoneIndex; };
static const ZoneMapping ZONE_MAP[] = {
  {"D3_1_P", 0}, {"D3_2_P", 1}, {"D3_2_C", 2}, {"D3_2_S", 3}, {"D3_3_S", 4},
  // TODO: 나머지 Node ID ↔ zoneIndex 매핑을 실제 배선에 맞게 추가한다.
};
static const int ZONE_MAP_COUNT = sizeof(ZONE_MAP) / sizeof(ZONE_MAP[0]);

static int zoneIndexForNode(const char* nodeId) {
  for (int i = 0; i < ZONE_MAP_COUNT; i++) {
    if (strcmp(ZONE_MAP[i].nodeId, nodeId) == 0) return ZONE_MAP[i].zoneIndex;
  }
  return -1; // 매핑되지 않은(=이 LED strip이 담당하지 않는) Node
}

// risk_engine.py 의 LED_STATE 매핑과 동일한 기준을 사용한다 (웹 UI/ESP32 단일 소스).
static const char* colorForStatus(const char* status) {
  if (strcmp(status, "LOW") == 0)      return "GREEN";
  if (strcmp(status, "MEDIUM") == 0)   return "YELLOW";
  if (strcmp(status, "HIGH") == 0)     return "ORANGE";
  if (strcmp(status, "CRITICAL") == 0) return "RED";
  if (strcmp(status, "FIRE") == 0)     return "RED"; // RED_FLASH는 loop()에서 별도로 깜빡임 처리
  return "OFF";
}

/*
  백엔드 /ws/state 가 보내는 상태 JSON을 파싱해 LED 전체를 갱신한다.
  JSON 형태 (main.py _serialize_state() 참고):
    { "risk": { "<nodeId>": { "status": "LOW"|"MEDIUM"|"HIGH"|"CRITICAL"|"FIRE", ... }, ... },
      "route": { "path": ["<nodeId>", ...] } | null, ... }
  우선순위: route 경로에 포함된 Node는 항상 GREEN(대피 유도), 그 외에는 자신의 위험 상태 색상.
*/
void ledControllerApplyState(const char* stateJson) {
  DynamicJsonDocument doc(8192);
  DeserializationError err = deserializeJson(doc, stateJson);
  if (err) {
    Serial.print("LED state JSON parse error: ");
    Serial.println(err.c_str());
    return;
  }

  // 1) 먼저 모든 매핑된 zone을 위험 상태 색상으로 설정
  JsonObject riskObj = doc["risk"].as<JsonObject>();
  for (JsonPair kv : riskObj) {
    const char* nodeId = kv.key().c_str();
    int zoneIndex = zoneIndexForNode(nodeId);
    if (zoneIndex < 0) continue;
    const char* status = kv.value()["status"] | "LOW";
    ledControllerSetZoneColor(zoneIndex, colorForStatus(status));
  }

  // 2) 추천 대피경로에 포함된 zone은 GREEN으로 덮어써서 방향을 강조한다.
  if (!doc["route"].isNull()) {
    JsonArray path = doc["route"]["path"].as<JsonArray>();
    for (JsonVariant v : path) {
      int zoneIndex = zoneIndexForNode(v.as<const char*>());
      if (zoneIndex >= 0) ledControllerSetZoneColor(zoneIndex, "GREEN");
    }
  }
}
