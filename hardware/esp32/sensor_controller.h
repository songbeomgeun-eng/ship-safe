#pragma once

struct SensorReading {
  float temperature;
  float smoke;
  bool flame;
};

void sensorControllerInit();
SensorReading sensorControllerRead();
