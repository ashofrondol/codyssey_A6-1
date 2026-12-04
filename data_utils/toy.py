"""작은 합성 데이터: XOR, 반달(make_moons). Scikit-learn 없이 NumPy로 만든다."""

import numpy as np


def make_xor():
    """XOR 진리표. 입력 (4, 2), 정답 (4, 1). 직선 하나로는 나눌 수 없는 가장 작은 문제다."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[0], [1], [1], [0]], dtype=np.float64)
    return X, y


def make_moons(n=200, noise=0.1, rng=None):
    """서로 맞물린 반달 두 개. Scikit-learn make_moons와 같은 공식을 NumPy로 쓴 것.

    위 반달: (cos t, sin t),  아래 반달: (1 − cos t, 0.5 − sin t),  t ∈ [0, π]
    """
    rng = rng if rng is not None else np.random.default_rng()
    n1 = n // 2
    n2 = n - n1
    t1 = np.linspace(0, np.pi, n1)
    t2 = np.linspace(0, np.pi, n2)
    X = np.vstack([np.c_[np.cos(t1), np.sin(t1)], np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]])
    X += rng.normal(0, noise, X.shape)
    y = np.r_[np.zeros(n1), np.ones(n2)].reshape(-1, 1)
    return X, y
