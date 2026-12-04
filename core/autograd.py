"""자동 미분 엔진: 계산 그래프를 거꾸로 따라가며 연쇄 법칙으로 기울기를 전파한다.

Tensor의 연산은 결과 Tensor에 두 가지를 남긴다.
    _prev     : 이 값을 만든 입력 Tensor들 (그래프의 화살표)
    _backward : "출력의 기울기를 받아 입력들의 기울기에 더하는" 함수 (그 연산의 국소 미분)

backward()는 출력에서 시작해 그래프를 위상 정렬(topological sort)한 뒤, 출력에 가까운 노드부터
_backward를 부른다. 각 _backward는 "받은 기울기 × 자기 국소 미분"을 입력에 더하므로,
노드를 하나 지날 때마다 국소 미분이 곱해진다. 이것이 코드로 쓴 연쇄 법칙이다.
"""

from contextlib import contextmanager

import numpy as np

_GRAD_ENABLED = True


def is_grad_enabled():
    """지금 연산을 그래프에 기록하는지 돌려준다."""
    return _GRAD_ENABLED


@contextmanager
def no_grad():
    """with 블록 안의 연산은 그래프를 만들지 않는다 (평가, 파라미터 갱신, 수치 미분용).

    그래프를 만들지 않으면 메모리를 아끼고, 파라미터 갱신(θ ← θ − η·g) 자체가
    다음 backward에 섞여 들어가는 실수도 막는다.
    """
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


def topological_order(root):
    """root에 도달하는 모든 노드를 "입력 → 출력" 순서로 나열한다.

    재귀 대신 스택을 써서, 층이 아주 깊은 그래프에서도 재귀 한도에 걸리지 않게 한다.
    한 노드는 그 노드를 입력으로 쓰는 모든 노드보다 앞에 온다.
    """
    order, visited = [], set()
    stack = [(root, False)]
    while stack:
        node, children_done = stack.pop()
        if children_done:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        for child in node._prev:
            if id(child) not in visited:
                stack.append((child, False))
    return order


def backward(root, grad=None):
    """root에서 시작해 연결된 모든 노드에 기울기를 전파한다.

    Args:
        root: 보통 스칼라 손실 Tensor.
        grad: root에 대한 최종 출력의 기울기. 생략하면 1 (dL/dL = 1)이고, 이때 root는 스칼라여야 한다.

    기울기는 덮어쓰지 않고 **더한다**(+=). 한 값이 여러 곳에 쓰이면 각 경로의 기울기를
    합해야 하기 때문이다(다변수 연쇄 법칙). 그래서 학습 루프에서는 매 걸음 backward 전에
    zero_grad()로 지난 걸음의 기울기를 지워야 한다.
    """
    if grad is None:
        if root.data.size != 1:
            raise ValueError("스칼라가 아닌 Tensor는 backward(grad)에 출력 기울기를 직접 넘겨야 한다.")
        grad = np.ones_like(root.data)
    root.grad = root.grad + np.asarray(grad, dtype=root.data.dtype)
    for node in reversed(topological_order(root)):
        node._backward()


def unbroadcast(grad, shape):
    """브로드캐스팅으로 늘어난 축을 합쳐서, 기울기를 원래 입력 모양으로 되돌린다.

    순전파에서 (N, 3) + (3,)은 (3,)짜리 편향을 N번 복사해 더한 것과 같다.
    복사된 N개가 모두 출력에 영향을 주었으므로, 역전파에서는 N개의 기울기를 **더해야** 한다.
      1) 앞에 새로 붙은 축(예: N)은 그 축으로 합친다.
      2) 원래 크기가 1이던 축(예: (1, 3)의 1)은 keepdims로 합쳐 크기 1을 유지한다.
    """
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)
