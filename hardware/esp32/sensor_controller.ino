#include "sensor_controller.h"
#include <Arduino.h>

#define TEMP_PIN 34   // 아날로그 온도 센서 (또는 DHT22 DATA 핀으로 교체)
#define SMOKE_PIN 35  // MQ-2 아날로그 출력
#define FLAME_PIN 32  // KY-026 디지털 출력 (LOW = 화염 감지, 모듈에 따라 다름)

void sensorControllerInit() {
  pinMode(TEMP_PIN, INPUT);
  pinMode(SMOKE_PIN, INPUT);
  pinMode(FLAME_PIN, INPUT);
}

SensorReading sensorControllerRead() {
  SensorReading r;
  // 아래 변환식은 사용하는 실제 센서의 데이터시트에 맞춰 보정해야 하는
  // 예시값이며, 실제 화재공학적으로 검증된 값이 아니다 (프로토타입용).
  int rawTemp = analogRead(TEMP_PIN);
  int rawSmoke = analogRead(SMOKE_PIN);
  r.temperature = map(rawTemp, 0, 4095, 15, 120);   // 예시 스케일링
  r.smoke = map(rawSmoke, 0, 4095, 0, 100);
  r.flame = digitalRead(FLAME_PIN) == LOW;
  return r;
}
