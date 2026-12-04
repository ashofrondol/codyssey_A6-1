"""레이어: Linear, 활성화 함수(ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU), Dropout, Sequential.

활성화 레이어는 core.Tensor의 해당 연산을 부르기만 한다. 순전파·역전파 수식은 Tensor 연산에 있다.
"""

import numpy as np

from core.tensor import Tensor
from nn import init as init_lib
from nn.module import Module, Parameter


class Linear(Module):
    """완전연결층  y = x W + b.

    Args:
        n_in, n_out: 입력, 출력 특성 수. W는 (n_in, n_out), b는 (n_out,).
        init: "zero" | "random" | "xavier" | "he" 가중치 초기화 방식.
        rng: 난수 생성기 (재현성을 위해 밖에서 시드를 고정해 넘긴다).

    x가 (배치 N, n_in)이면 xW는 (N, n_out)이고, b (n_out,)는 브로드캐스팅으로 N개 행에 모두 더해진다.
    그래서 역전파에서 b의 기울기는 N개 행의 기울기를 합한 값이 된다(core.autograd.unbroadcast).
    """

    def __init__(self, n_in, n_out, init="he", rng=None):
        super().__init__()
        self.n_in, self.n_out, self.init = n_in, n_out, init
        self.W = Parameter(init_lib.get(init)(n_in, n_out, rng))
        self.b = Parameter(np.zeros(n_out))

    def forward(self, x):
        return x @ self.W + self.b

    def __repr__(self):
        return f"Linear({self.n_in}, {self.n_out}, init='{self.init}')"


class ReLU(Module):
    """ReLU(x) = max(0, x). 미분은 양수 1, 음수 0."""

    def forward(self, x):
        return x.relu()

    def __repr__(self):
        return "ReLU()"


class Sigmoid(Module):
    """σ(x) = 1 / (1 + e⁻ˣ). 미분은 σ(1 − σ), 최대 0.25."""

    def forward(self, x):
        return x.sigmoid()

    def __repr__(self):
        return "Sigmoid()"


class Softmax(Module):
    """softmax(z)ᵢ = e^{zᵢ} / Σⱼ e^{zⱼ}. 점수를 합이 1인 확률로 바꾼다."""

    def __init__(self, axis=-1):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        return x.softmax(self.axis)

    def __repr__(self):
        return "Softmax()"


class Tanh(Module):
    """tanh(x). 미분은 1 − tanh², 최대 1. (보너스 2)"""

    def forward(self, x):
        return x.tanh()

    def __repr__(self):
        return "Tanh()"


class LeakyReLU(Module):
    """LeakyReLU(x) = x (x > 0), slope·x (x ≤ 0). 음수 쪽에도 작은 기울기를 남긴다. (보너스 2)"""

    def __init__(self, slope=0.01):
        super().__init__()
        self.slope = slope

    def forward(self, x):
        return x.leaky_relu(self.slope)

    def __repr__(self):
        return f"LeakyReLU({self.slope})"


class ELU(Module):
    """ELU(x) = x (x > 0), α(eˣ − 1) (x ≤ 0). 음수 쪽이 −α로 부드럽게 수렴한다. (보너스 2)"""

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return x.elu(self.alpha)

    def __repr__(self):
        return f"ELU({self.alpha})"


class Dropout(Module):
    """Inverted Dropout. (보너스 1)

    학습 때: 각 뉴런을 확률 p로 끄고(0), 살아남은 뉴런은 1/(1 − p)배 키운다.
            → 기댓값이 그대로라서, 평가 때는 아무것도 하지 않아도 된다.
    평가 때: 입력을 그대로 내보낸다.
    """

    def __init__(self, p=0.5, rng=None):
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError("p는 0 이상 1 미만이어야 한다.")
        self.p = p
        self.rng = rng if rng is not None else np.random.default_rng()

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = (self.rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * Tensor(keep)

    def __repr__(self):
        return f"Dropout(p={self.p})"


class Sequential(Module):
    """레이어를 차례로 연결한 모델."""

    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __repr__(self):
        inner = "\n".join(f"  ({i}) {layer!r}" for i, layer in enumerate(self.layers))
        return f"Sequential(\n{inner}\n)"


def mlp(sizes, activation="relu", init="he", rng=None, dropout=0.0):
    """[입력, 은닉..., 출력] 크기로 다층 퍼셉트론을 만든다. 마지막 층 뒤에는 활성화를 붙이지 않는다."""
    acts = {"relu": ReLU, "sigmoid": Sigmoid, "tanh": Tanh, "leaky_relu": LeakyReLU, "elu": ELU}
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Linear(a, b, init=init, rng=rng))
        if i < len(sizes) - 2:
            layers.append(acts[activation]())
            if dropout > 0:
                layers.append(Dropout(dropout, rng=rng))
    return Sequential(*layers)
