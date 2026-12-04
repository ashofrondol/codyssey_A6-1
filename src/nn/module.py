"""Module: 레이어와 모델의 공통 뼈대. 학습할 파라미터를 모으고, 학습/평가 모드를 바꾼다."""

from core.tensor import Tensor


class Parameter(Tensor):
    """학습할 값. requires_grad=True인 Tensor다. 옵티마이저는 이것만 갱신한다."""

    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    """모든 레이어의 부모 클래스.

    - __call__(x)는 forward(x)를 부른다.
    - parameters()는 자기와 하위 모듈의 Parameter를 모두 모은다.
    - train()/eval()은 Dropout처럼 학습과 평가에서 다르게 동작하는 레이어에 모드를 알린다.
    """

    def __init__(self):
        self.training = True

    def forward(self, x):
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)

    def children(self):
        for v in vars(self).values():
            if isinstance(v, Module):
                yield v
            elif isinstance(v, (list, tuple)):
                yield from (m for m in v if isinstance(m, Module))

    def named_parameters(self, prefix=""):
        for name, v in vars(self).items():
            if isinstance(v, Parameter):
                yield prefix + name, v
        for i, child in enumerate(self.children()):
            yield from child.named_parameters(f"{prefix}{i}.{type(child).__name__}.")

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode=True):
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self):
        return self.train(False)
