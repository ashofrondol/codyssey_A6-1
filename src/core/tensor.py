"""Tensor: 값(data), 기울기(grad), 기울기 계산법(_backward)을 함께 들고 다니는 상자.

연산을 할 때마다 결과 Tensor가 "누구로부터(_prev) 어떻게(_backward) 만들어졌는지" 기억한다.
이렇게 계산하면서 그래프가 저절로 만들어지는 방식을 **동적 계산 그래프**(define-by-run)라 한다.
PyTorch와 같은 방식이다.

각 연산의 _backward는 "출력의 기울기 out.grad × 그 연산의 국소 미분"을 입력의 grad에 더한다.
"""

import numpy as np

from core.autograd import backward as _run_backward
from core.autograd import is_grad_enabled, unbroadcast

DEFAULT_DTYPE = np.float64  # 수치 미분과 비교할 때 반올림 오차를 줄이려고 64비트를 기본으로 쓴다


def _to_array(x, dtype=None):
    if isinstance(x, Tensor):
        return x.data
    arr = np.asarray(x)
    if dtype is not None:
        return arr.astype(dtype, copy=False)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(DEFAULT_DTYPE)
    return arr


class Tensor:
    """자동 미분을 지원하는 다차원 배열.

    Attributes:
        data: 실제 값 (NumPy 배열).
        grad: 최종 출력(보통 손실)에 대한 이 값의 기울기. data와 모양이 같고, 처음에는 0이다.
        requires_grad: 학습할 파라미터인지 표시. 옵티마이저와 zero_grad가 이 표시를 본다.
        _prev: 이 Tensor를 만든 입력 Tensor들.
        _backward: out.grad를 받아 입력들의 grad에 국소 미분을 곱해 더하는 함수.
        _op: 이 Tensor를 만든 연산 이름 (디버깅, 그래프 출력용).
    """

    __array_priority__ = 100  # np.ndarray + Tensor 일 때 Tensor.__radd__가 불리도록

    def __init__(self, data, requires_grad=False, dtype=None, _prev=(), _op=""):
        self.data = _to_array(data, dtype)
        self.grad = np.zeros_like(self.data)
        self.requires_grad = requires_grad
        self._prev = tuple(_prev)
        self._backward = lambda: None
        self._op = _op

    # ------------------------------------------------------------------ 기본 정보
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def item(self):
        return self.data.item()

    def numpy(self):
        return self.data

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        op = f", op='{self._op}'" if self._op else ""
        return f"Tensor({np.array2string(self.data, precision=4)}{op})"

    def zero_grad(self):
        """기울기를 0으로 되돌린다."""
        self.grad = np.zeros_like(self.data)

    def detach(self):
        """같은 값을 가지되 그래프와 끊긴 Tensor를 돌려준다."""
        return Tensor(self.data.copy())

    def backward(self, grad=None):
        """이 Tensor에서 시작해 연결된 모든 노드에 기울기를 전파한다 (core.autograd.backward)."""
        _run_backward(self, grad)

    # ------------------------------------------------------------------ 그래프 만들기
    def _make(self, data, prev, op, backward_fn):
        """연산 결과 Tensor를 만들고, 그래프 기록이 켜져 있으면 _prev와 _backward를 단다."""
        if not is_grad_enabled():
            return Tensor(data)
        out = Tensor(data, _prev=prev, _op=op)
        out._backward = lambda: backward_fn(out)
        return out

    @staticmethod
    def _wrap(x, like):
        return x if isinstance(x, Tensor) else Tensor(np.asarray(x, dtype=like.data.dtype))

    # ------------------------------------------------------------------ 사칙연산
    def __add__(self, other):
        other = self._wrap(other, self)

        def _bw(out):
            # d(a + b)/da = 1, d(a + b)/db = 1 → 받은 기울기를 그대로 넘긴다.
            # 브로드캐스팅으로 늘어난 축은 unbroadcast로 합쳐 원래 모양으로 되돌린다.
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)

        return self._make(self.data + other.data, (self, other), "+", _bw)

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        def _bw(out):
            self.grad += -out.grad

        return self._make(-self.data, (self,), "neg", _bw)

    def __sub__(self, other):
        other = self._wrap(other, self)

        def _bw(out):
            # d(a - b)/da = 1, d(a - b)/db = -1
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(-out.grad, other.shape)

        return self._make(self.data - other.data, (self, other), "-", _bw)

    def __rsub__(self, other):
        return self._wrap(other, self) - self

    def __mul__(self, other):
        other = self._wrap(other, self)

        def _bw(out):
            # d(a * b)/da = b, d(a * b)/db = a
            self.grad += unbroadcast(out.grad * other.data, self.shape)
            other.grad += unbroadcast(out.grad * self.data, other.shape)

        return self._make(self.data * other.data, (self, other), "*", _bw)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = self._wrap(other, self)

        def _bw(out):
            # d(a / b)/da = 1/b, d(a / b)/db = -a/b²
            self.grad += unbroadcast(out.grad / other.data, self.shape)
            other.grad += unbroadcast(-out.grad * self.data / other.data**2, other.shape)

        return self._make(self.data / other.data, (self, other), "/", _bw)

    def __rtruediv__(self, other):
        return self._wrap(other, self) / self

    def __pow__(self, p):
        if isinstance(p, Tensor):
            raise TypeError("거듭제곱의 지수는 숫자만 지원한다.")

        def _bw(out):
            # d(a^p)/da = p · a^(p-1)
            self.grad += out.grad * p * self.data ** (p - 1)

        return self._make(self.data**p, (self,), f"**{p}", _bw)

    # ------------------------------------------------------------------ 행렬 곱
    def __matmul__(self, other):
        other = self._wrap(other, self)
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError("matmul은 2차원 행렬끼리만 지원한다 (배치, 특성) @ (특성, 출력).")

        def _bw(out):
            # Y = A @ B 에서  dL/dA = dL/dY @ Bᵀ,  dL/dB = Aᵀ @ dL/dY
            # 모양으로 확인: A (n, k), B (k, m), Y (n, m)
            #   dL/dA (n, k) = (n, m) @ (m, k),  dL/dB (k, m) = (k, n) @ (n, m)
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        return self._make(self.data @ other.data, (self, other), "@", _bw)

    def __rmatmul__(self, other):
        return self._wrap(other, self) @ self

    @property
    def T(self):
        def _bw(out):
            self.grad += out.grad.T

        return self._make(self.data.T, (self,), "T", _bw)

    def reshape(self, *shape):
        def _bw(out):
            self.grad += out.grad.reshape(self.shape)

        return self._make(self.data.reshape(*shape), (self,), "reshape", _bw)

    # ------------------------------------------------------------------ 줄이기
    def sum(self, axis=None, keepdims=False):
        def _bw(out):
            # 합은 각 원소에 대해 미분이 1이다. 줄어든 축을 다시 늘려(브로드캐스팅) 모든 원소에 나눠 준다.
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.shape)

        return self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum", _bw)

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod([self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis=axis, keepdims=keepdims) / n

    # ------------------------------------------------------------------ 원소별 함수
    def exp(self):
        e = np.exp(self.data)

        def _bw(out):
            self.grad += out.grad * e  # (eˣ)' = eˣ

        return self._make(e, (self,), "exp", _bw)

    def log(self):
        def _bw(out):
            self.grad += out.grad / self.data  # (ln x)' = 1/x

        return self._make(np.log(self.data), (self,), "log", _bw)

    def relu(self):
        mask = self.data > 0

        def _bw(out):
            self.grad += out.grad * mask  # 양수면 1, 음수면 0

        return self._make(self.data * mask, (self,), "relu", _bw)

    def sigmoid(self):
        # 큰 음수에서 exp가 넘치지 않도록 부호에 따라 두 식을 나눠 쓴다.
        x = self.data
        s = np.empty_like(x)
        pos = x >= 0
        s[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        s[~pos] = ex / (1.0 + ex)

        def _bw(out):
            self.grad += out.grad * s * (1.0 - s)  # σ' = σ(1 - σ)

        return self._make(s, (self,), "sigmoid", _bw)

    def softplus(self):
        """softplus(x) = log(1 + eˣ) = max(x, 0) + log(1 + e^{−|x|}). 큰 |x|에서도 넘치지 않는다.

        relu를 조립해 만들지 않고 한 연산으로 둔다. relu는 x = 0에서 기울기를 0으로 정하므로,
        조립하면 매끄러운 함수인데도 x = 0에서 기울기가 σ(0) = 0.5가 아니라 0이 되어 버린다.
        """
        x = self.data
        e = np.exp(-np.abs(x))
        s = np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))  # σ(x)

        def _bw(out):
            self.grad += out.grad * s  # softplus' = σ

        return self._make(np.maximum(x, 0) + np.log1p(e), (self,), "softplus", _bw)

    def tanh(self):
        t = np.tanh(self.data)

        def _bw(out):
            self.grad += out.grad * (1.0 - t**2)  # tanh' = 1 - tanh²

        return self._make(t, (self,), "tanh", _bw)

    def leaky_relu(self, slope=0.01):
        d = np.where(self.data > 0, 1.0, slope)

        def _bw(out):
            self.grad += out.grad * d  # 양수면 1, 음수면 slope

        return self._make(self.data * d, (self,), "leaky_relu", _bw)

    def elu(self, alpha=1.0):
        x = self.data
        neg = alpha * (np.exp(np.minimum(x, 0)) - 1.0)
        y = np.where(x > 0, x, neg)

        def _bw(out):
            # 양수면 1, 음수면 α·eˣ = y + α
            self.grad += out.grad * np.where(x > 0, 1.0, neg + alpha)

        return self._make(y, (self,), "elu", _bw)

    def softmax(self, axis=-1):
        z = self.data - self.data.max(axis=axis, keepdims=True)  # 넘침 방지 (결과는 그대로)
        e = np.exp(z)
        s = e / e.sum(axis=axis, keepdims=True)

        def _bw(out):
            # 야코비안 ∂sᵢ/∂zⱼ = sᵢ(δᵢⱼ - sⱼ) 을 행렬로 만들지 않고 곱만 계산한다:
            # dL/dz = s ⊙ (g - Σⱼ gⱼ sⱼ)
            g = out.grad
            self.grad += s * (g - (g * s).sum(axis=axis, keepdims=True))

        return self._make(s, (self,), "softmax", _bw)

    def log_softmax(self, axis=-1):
        z = self.data - self.data.max(axis=axis, keepdims=True)
        logsum = np.log(np.exp(z).sum(axis=axis, keepdims=True))
        y = z - logsum
        s = np.exp(y)

        def _bw(out):
            # y = z - log Σ eᶻ  →  dL/dz = g - s · Σ g
            g = out.grad
            self.grad += g - s * g.sum(axis=axis, keepdims=True)

        return self._make(y, (self,), "log_softmax", _bw)

    def clip(self, lo, hi):
        """값을 [lo, hi]로 자른다. 잘린 곳은 기울기가 0이다 (BCE에서 log(0)을 막는 용도)."""
        inside = (self.data >= lo) & (self.data <= hi)

        def _bw(out):
            self.grad += out.grad * inside

        return self._make(np.clip(self.data, lo, hi), (self,), "clip", _bw)

    def __getitem__(self, idx):
        def _bw(out):
            np.add.at(self.grad, idx, out.grad)  # 같은 칸을 여러 번 골랐으면 기울기도 여러 번 더한다

        return self._make(self.data[idx], (self,), "getitem", _bw)


def tensor(data, requires_grad=False, dtype=None):
    """Tensor를 만드는 짧은 함수."""
    return Tensor(data, requires_grad=requires_grad, dtype=dtype)
