"""옵티마이저: 구한 기울기로 파라미터를 얼마나, 어느 방향으로 고칠지 정한다.

학습 한 걸음의 순서 (train_xor.py, train_mnist.py 참고)
    1. optimizer.zero_grad()   ← 지난 걸음의 기울기를 지운다 (backward는 기울기를 "더하므로")
    2. loss = loss_fn(model(x), y)
    3. loss.backward()         ← 모든 파라미터의 grad가 채워진다
    4. optimizer.step()        ← grad로 파라미터를 고친다

규제(regularization) 옵션. 편향은 입력에 곱해지지 않아 모델의 민감도와 관계가 없으므로,
관례대로 모두 2차원 이상(가중치 행렬)에만 건다.
    weight_decay=λ  L2: 손실에 (λ/2)·‖W‖²를 더한 것과 같다. 그 미분 λW를 기울기에 더한다.
    l1=λ            L1: 손실에 λ·Σ|w|를 더한 것과 같다. 그 미분 λ·sign(w)를 기울기에 더한다.
    max_norm=c      Max-norm: 한 걸음 갱신한 뒤, 뉴런 하나로 들어오는 가중치(W의 열 하나)의
                    길이가 c보다 길면 길이가 c가 되도록 줄인다 (Srivastava 외 2014).
    AdamW           L2를 기울기에 섞지 않고, 매 걸음 가중치를 (1 − η·λ)배로 따로 줄인다
                    (Loshchilov & Hutter 2019).
"""

import numpy as np

from core.autograd import no_grad


class Optimizer:
    def __init__(self, params, lr, weight_decay=0.0, l1=0.0, max_norm=None):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.weight_decay = weight_decay
        self.l1 = l1
        self.max_norm = max_norm

    def zero_grad(self):
        """모든 파라미터의 기울기를 0으로. 매 걸음 backward 전에 부른다."""
        for p in self.params:
            p.zero_grad()

    def _grad(self, p):
        g = p.grad
        if self.weight_decay and p.ndim >= 2:
            g = g + self.weight_decay * p.data  # d/dW (λ/2)‖W‖² = λW
        if self.l1 and p.ndim >= 2:
            g = g + self.l1 * np.sign(p.data)  # d/dw λ|w| = λ·sign(w)  (w = 0이면 0)
        return g

    def _constrain(self):
        """max-norm: W (n_in, n_out)의 열 j = 뉴런 j로 들어오는 가중치. 길이가 c를 넘으면 c로 줄인다."""
        if self.max_norm is None:
            return
        for p in self.params:
            if p.ndim >= 2:
                norms = np.sqrt((p.data**2).sum(axis=0, keepdims=True))
                p.data *= np.minimum(1.0, self.max_norm / np.maximum(norms, 1e-12))

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """확률적 경사하강법  θ ← θ − η·g.  momentum > 0이면  v ← βv + g,  θ ← θ − η·v."""

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0, l1=0.0, max_norm=None):
        super().__init__(params, lr, weight_decay, l1, max_norm)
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
            self._constrain()


class Adam(Optimizer):
    """Adam = Momentum(방향을 평균) + RMSProp(크기를 평균) + 치우침 보정.

        m ← β₁m + (1 − β₁)g          ← Momentum 부분: 기울기의 이동 평균 (어느 쪽으로 갈지)
        v ← β₂v + (1 − β₂)g²         ← RMSProp 부분: 기울기 제곱의 이동 평균 (평소 얼마나 큰지)
        m̂ = m / (1 − β₁ᵗ), v̂ = v / (1 − β₂ᵗ)   ← 0에서 시작한 m, v가 처음에 작게 치우친 것을 보정
        θ ← θ − η · m̂ / (√v̂ + ε)    ← 방향(m̂)을 크기(√v̂)로 나눠 파라미터마다 보폭을 맞춘다
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, l1=0.0, max_norm=None):
        super().__init__(params, lr, weight_decay, l1, max_norm)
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
            self._constrain()


class AdamW(Adam):
    """Adam + 분리된 weight decay (Loshchilov & Hutter 2019).

    Adam + L2는 λW가 기울기에 섞여 √v̂로 나눠지므로, 평소 기울기가 큰 가중치일수록 덜 줄어든다.
    AdamW는 λW를 기울기에 넣지 않고, Adam 갱신 전에 가중치를 (1 − η·λ)배로 따로 줄인다.
    그래서 모든 가중치가 같은 비율로 줄어든다. 순서는 PyTorch의 torch.optim.AdamW와 같다.
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, l1=0.0, max_norm=None):
        super().__init__(params, lr, betas, eps, weight_decay=0.0, l1=l1, max_norm=max_norm)
        self.decoupled_wd = weight_decay

    def step(self):
        with no_grad():
            for p in self.params:
                if p.ndim >= 2:
                    p.data *= 1 - self.lr * self.decoupled_wd
        super().step()
