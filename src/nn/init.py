"""가중치 초기화: 학습을 시작하기 전에 가중치에 넣어 둘 처음 값을 정한다.

모두 (n_in, n_out) 모양의 배열을 돌려준다. 편향은 초기화 방식과 상관없이 0으로 시작한다
(가중치가 서로 다르면 대칭이 이미 깨지므로 편향은 0이어도 된다).

| 방식   | 분포                              | 표준편차 (n_in = 784, n_out = 128 예) |
|--------|-----------------------------------|----------------------------------------|
| zero   | 모두 0                            | 0                                      |
| random | 표준정규분포 N(0, 1)              | 1                                      |
| xavier | N(0, √(2 / (n_in + n_out)))       | √(2/912) ≈ 0.047                       |
| he     | N(0, √(2 / n_in))                 | √(2/784) ≈ 0.051                       |

명세의 N(0, √…)에서 두 번째 값은 **표준편차**로 해석했다(He, Xavier 원 논문의 분산 2/n_in,
2/(n_in+n_out)에 제곱근을 씌운 값과 같다).
"""

import numpy as np


def zeros(n_in, n_out, rng=None):
    """모든 가중치를 0으로. 은닉 뉴런이 모두 같은 값을 계산하고 같은 기울기를 받아 대칭이 깨지지 않는다."""
    return np.zeros((n_in, n_out))


def random_normal(n_in, n_out, rng=None):
    """표준정규분포 N(0, 1). 입력 개수 n_in을 고려하지 않아, 층이 넓을수록 출력이 크게 부푼다."""
    rng = rng if rng is not None else np.random.default_rng()
    return rng.standard_normal((n_in, n_out))


def xavier_normal(n_in, n_out, rng=None):
    """Xavier(Glorot) 초기화 N(0, √(2/(n_in+n_out))). 순전파와 역전파의 분산을 함께 유지 (Sigmoid/Tanh용)."""
    rng = rng if rng is not None else np.random.default_rng()
    return rng.normal(0.0, np.sqrt(2.0 / (n_in + n_out)), (n_in, n_out))


def he_normal(n_in, n_out, rng=None):
    """He(Kaiming) 초기화 N(0, √(2/n_in)). ReLU가 절반을 0으로 지워 분산이 반으로 주는 것을 2배로 보충."""
    rng = rng if rng is not None else np.random.default_rng()
    return rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out))


INITIALIZERS = {"zero": zeros, "random": random_normal, "xavier": xavier_normal, "he": he_normal}


def get(name):
    """이름("zero", "random", "xavier", "he")으로 초기화 함수를 찾는다."""
    try:
        return INITIALIZERS[name]
    except KeyError:
        raise ValueError(f"알 수 없는 초기화 '{name}'. 가능한 값: {list(INITIALIZERS)}") from None
