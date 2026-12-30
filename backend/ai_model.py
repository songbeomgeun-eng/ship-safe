"""
ai_model.py

AI Prediction Module — "센서 데이터 기반 화재 위험 예측 AI 프로토타입"
(Sensor-based Fire Risk Prediction AI Prototype)
Sensor(temperature, smoke, fire_intensity) → 화재 확률(fire_probability) 예측.

역할 한정 (섹션 13): 이 모델의 역할은 "화재 발생 가능성 / 위험도 예측"까지다.
대피경로 자체는 이 모델이 결정하지 않으며, AI Prediction + Safety Rule +
A* Route Engine(route_engine.py)이 함께 결정한다.

중요:
    - 이 모듈은 "규칙을 흉내낸 가짜 AI"가 아니라 실제로 학습되는 로지스틱 회귀 모델이다.
    - scikit-learn 없이 numpy만으로 gradient descent를 직접 구현했다 (인터넷/추가 설치 불필요).
    - 학습에 사용하는 데이터는 실제 함정 화재 데이터가 아니라, 온도/연기/화재강도가 높을수록
      화재일 가능성이 높다는 상식적 규칙에 노이즈를 더해 만든 "합성(synthetic) 데이터"이다.
      절대로 실제 함정에서 수집한 화재 데이터를 학습했다고 표현하지 않는다.
    - 이 모델의 출력(fire_probability)은 최종 판단이 아니라 Risk Engine의 입력값 중 하나이며,
      실제 화재가 확정된 Zone은 Safety Rule Engine이 AI 예측과 무관하게 강제로 FIRE 처리한다
      (ai_model 은 "예측", risk_engine 의 규칙은 "안전 확정" — 역할이 분리되어 있다).
"""

from __future__ import annotations
import numpy as np

RNG = np.random.default_rng(42)


def _generate_synthetic_dataset(n: int = 4000):
    """온도(0~500C), 연기(0~100%), 화재강도(0~1)로부터 합성 라벨을 생성한다."""
    temperature = RNG.uniform(0, 500, n)
    smoke = RNG.uniform(0, 100, n)
    intensity = RNG.uniform(0, 1, n)

    # 정답(ground truth) 규칙: ai_model이 학습해서 "찾아내야 하는" 패턴.
    # aiPredictFireProbability()의 계수와는 별개로 독립적인 규칙으로 정의한다.
    score = (
        (temperature > 260).astype(float) * 1.4
        + (smoke > 55).astype(float) * 1.1
        + (intensity > 0.6).astype(float) * 1.3
        + RNG.normal(0, 0.6, n)
    )
    label = (score > 1.6).astype(float)

    X = np.stack([temperature / 500.0, smoke / 100.0, intensity], axis=1)
    return X, label


def _train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.5, epochs: int = 800):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(epochs):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        grad_w = X.T @ (p - y) / n
        grad_b = np.mean(p - y)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def _accuracy(X, y, w, b) -> float:
    z = X @ w + b
    p = 1 / (1 + np.exp(-z))
    pred = (p >= 0.5).astype(float)
    return float(np.mean(pred == y))


# ---- 모듈 로드 시 실제로 학습을 수행한다 ----
_X_train, _y_train = _generate_synthetic_dataset(4000)
_X_test, _y_test = _generate_synthetic_dataset(1000)
WEIGHTS, BIAS = _train_logistic_regression(_X_train, _y_train)
TRAIN_ACCURACY = _accuracy(_X_train, _y_train, WEIGHTS, BIAS)
TEST_ACCURACY = _accuracy(_X_test, _y_test, WEIGHTS, BIAS)


def predict_fire_probability(temperature: float, smoke: float, intensity: float) -> float:
    """실제 학습된 로지스틱 회귀 모델로 화재 확률을 예측한다."""
    x = np.array([temperature / 500.0, smoke / 100.0, intensity])
    z = float(x @ WEIGHTS + BIAS)
    prob = 1 / (1 + np.exp(-z))
    return round(prob, 4)


if __name__ == "__main__":
    print("=== AI Prediction Module: 학습 결과 ===")
    print(f"학습 데이터 정확도(train accuracy): {TRAIN_ACCURACY:.3f}")
    print(f"검증 데이터 정확도(test accuracy):  {TEST_ACCURACY:.3f}")
    print(f"학습된 weights: {WEIGHTS}, bias: {BIAS:.3f}")
    examples = [
        (380, 72, 0.85, "문서 예시 34번: FIRE DETECTED 상황"),
        (25, 0, 0.0, "평상시 안전 상태"),
        (300, 60, 0.5, "경계 근처 상황"),
    ]
    for t, s, i, desc in examples:
        print(f"{desc} → temp={t}, smoke={s}, intensity={i} => fire_probability={predict_fire_probability(t, s, i)}")
