"""손실 함수: 예측이 정답과 얼마나 다른지를 스칼라 Tensor 하나로 만든다."""

import numpy as np

from core.tensor import Tensor

PROB_EPS = 1e-12  # log(0)을 막기 위한 아주 작은 수


def mse_loss(pred, target):
    """평균 제곱 오차  mean((pred − target)²)."""
    target = target if isinstance(target, Tensor) else Tensor(target)
    return ((pred - target) ** 2).mean()


def binary_cross_entropy(prob, target):
    """이진 교차 엔트로피  −mean(y log p + (1 − y) log(1 − p)).  prob는 sigmoid 출력(0~1).

    p가 정확히 0이나 1이 되면 log(0) = −∞라서 [ε, 1 − ε]로 자른다.
    """
    y = target.data if isinstance(target, Tensor) else np.asarray(target, dtype=prob.data.dtype)
    p = prob.clip(PROB_EPS, 1 - PROB_EPS)
    return -(Tensor(y) * p.log() + Tensor(1 - y) * (1 - p).log()).mean()


def binary_cross_entropy_with_logits(logits, target):
    """sigmoid와 BCE를 한 번에. 수치적으로 더 안정적이다(큰 로짓에서도 log(0)이 생기지 않는다).

    −[y log σ(z) + (1 − y) log(1 − σ(z))] = softplus(z) − y·z,  softplus(z) = log(1 + eᶻ)
    """
    y = target.data if isinstance(target, Tensor) else np.asarray(target, dtype=logits.data.dtype)
    # softplus(z) = max(z, 0) + log(1 + e^{−|z|}) 를 Tensor 연산으로
    abs_z = logits.relu() + (-logits).relu()
    softplus = logits.relu() + ((-abs_z).exp() + 1).log()
    return (softplus - logits * Tensor(y)).mean()


def cross_entropy(logits, labels):
    """다중 분류 교차 엔트로피. logits (N, C), labels (N,) 정수 클래스.

    −mean(log softmax(z)[정답]). log_softmax를 한 연산으로 계산해 softmax 후 log보다 안정적이다.
    기울기는 (softmax(z) − one_hot(y)) / N 이 된다.
    """
    labels = np.asarray(labels.data if isinstance(labels, Tensor) else labels).astype(int)
    logp = logits.log_softmax(axis=1)
    picked = logp[np.arange(len(labels)), labels]
    return -picked.mean()
