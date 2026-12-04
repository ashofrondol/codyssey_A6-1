"""기울기 검증(Gradient Checking): 역전파로 구한 기울기가 맞는지 수치 미분으로 확인한다.

수치 미분(중심차분):  ∂f/∂x ≈ [f(x + ε) − f(x − ε)] / (2ε),  ε = 1e-5

- 역전파(해석적 기울기)는 빠르지만, 국소 미분 공식을 하나라도 틀리면 조용히 틀린 값을 낸다.
- 수치 미분은 공식 없이 "조금 움직여 보고 얼마나 변하나"만 보므로 틀릴 수 없지만, 원소 하나마다
  순전파를 2번 해야 해서 파라미터가 n개면 2n번 계산한다. 그래서 학습에는 쓰지 않고 검증에만 쓴다.
"""

import numpy as np

from core.autograd import no_grad

EPS = 1e-5


def numerical_gradient(f, param, eps=EPS):
    """param의 각 원소를 ±eps만큼 움직여 f()의 기울기를 수치로 구한다.

    Args:
        f: 인자 없이 스칼라 손실(float)을 돌려주는 함수. param.data를 읽어 계산해야 한다.
        param: 기울기를 구할 Tensor. 원소를 하나씩 바꿨다가 되돌린다.
    """
    grad = np.zeros_like(param.data)
    it = np.nditer(param.data, flags=["multi_index"])
    with no_grad():
        for _ in it:
            i = it.multi_index
            old = param.data[i]
            param.data[i] = old + eps
            f_plus = f()
            param.data[i] = old - eps
            f_minus = f()
            param.data[i] = old
            grad[i] = (f_plus - f_minus) / (2 * eps)
    return grad


def relative_error(analytic, numerical, tiny=1e-12):
    """두 기울기의 상대 오차  ‖a − n‖ / max(‖a‖ + ‖n‖, tiny).

    절대 오차는 기울기 크기에 따라 기준이 달라진다(0.001 차이도 기울기가 1000이면 작고 0.01이면 크다).
    전체 크기로 나누면 기울기 크기와 상관없이 "몇 자리까지 맞나"를 같은 눈금으로 비교할 수 있다.
    둘 다 0이면 분모가 0이 되므로 tiny로 막는다(이때는 오차 0으로 본다).
    """
    a, n = np.ravel(analytic), np.ravel(numerical)
    return float(np.linalg.norm(a - n) / max(np.linalg.norm(a) + np.linalg.norm(n), tiny))


def check_gradients(loss_fn, params, eps=EPS):
    """loss_fn()의 역전파 기울기와 수치 기울기를 파라미터마다 비교한다.

    Args:
        loss_fn: 인자 없이 스칼라 손실 Tensor를 돌려주는 함수 (매번 새 그래프를 만든다).
        params: {이름: Tensor} 기울기를 확인할 Tensor들.

    Returns:
        {이름: (상대 오차, 역전파 기울기, 수치 기울기)}
    """
    for p in params.values():
        p.zero_grad()
    loss = loss_fn()
    loss.backward()
    analytic = {name: p.grad.copy() for name, p in params.items()}
    results = {}
    for name, p in params.items():
        num = numerical_gradient(lambda: loss_fn().item(), p, eps)
        results[name] = (relative_error(analytic[name], num), analytic[name], num)
    return results
