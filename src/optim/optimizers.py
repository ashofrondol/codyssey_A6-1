"""옵티마이저: 구한 기울기로 파라미터를 얼마나, 어느 방향으로 고칠지 정한다.

학습 한 걸음의 순서 (train_xor.py, train_mnist.py 참고)
    1. optimizer.zero_grad()   ← 지난 걸음의 기울기를 지운다 (backward는 기울기를 "더하므로")
    2. loss = loss_fn(model(x), y)
    3. loss.backward()         ← 모든 파라미터의 grad가 채워진다
    4. optimizer.step()        ← grad로 파라미터를 고친다

L2 정규화(weight decay)는 손실에 (λ/2)·‖W‖²를 더한 것과 같다. 그 미분 λW를 기울기에 더한다.
편향은 입력에 곱해지지 않아 모델의 민감도와 관계가 없으므로, 관례대로 2차원 이상(가중치)에만 건다.
"""

import numpy as np

from core.autograd import no_grad


class Optimizer:
    def __init__(self, params, lr, weight_decay=0.0):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.weight_decay = weight_decay

    def zero_grad(self):
        """모든 파라미터의 기울기를 0으로. 매 걸음 backward 전에 부른다."""
        for p in self.params:
            p.zero_grad()

    def _grad(self, p):
        g = p.grad
        if self.weight_decay and p.ndim >= 2:
            g = g + self.weight_decay * p.data  # d/dW (λ/2)‖W‖² = λW
        return g

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """확률적 경사하강법  θ ← θ − η·g.  momentum > 0이면  v ← βv + g,  θ ← θ − η·v."""

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum
        self.velocity = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        with no_grad():
            for p, v in zip(self.params, self.velocity):
                g = self._grad(p)
                if self.momentum:
                    v *= self.momentum
                    v += g
                    g = v
                p.data -= self.lr * g


class Adam(Optimizer):
    """Adam = Momentum(방향을 평균) + RMSProp(크기를 평균) + 치우침 보정.

        m ← β₁m + (1 − β₁)g          ← Momentum 부분: 기울기의 이동 평균 (어느 쪽으로 갈지)
        v ← β₂v + (1 − β₂)g²         ← RMSProp 부분: 기울기 제곱의 이동 평균 (평소 얼마나 큰지)
        m̂ = m / (1 − β₁ᵗ), v̂ = v / (1 − β₂ᵗ)   ← 0에서 시작한 m, v가 처음에 작게 치우친 것을 보정
        θ ← θ − η · m̂ / (√v̂ + ε)    ← 방향(m̂)을 크기(√v̂)로 나눠 파라미터마다 보폭을 맞춘다
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr, weight_decay)
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        self.t += 1
        with no_grad():
            for p, m, v in zip(self.params, self.m, self.v):
                g = self._grad(p)
                m *= self.b1
                m += (1 - self.b1) * g
                v *= self.b2
                v += (1 - self.b2) * g * g
                m_hat = m / (1 - self.b1**self.t)
                v_hat = v / (1 - self.b2**self.t)
                p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
