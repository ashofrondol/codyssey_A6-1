"""활성화 함수의 모양과 미분을 그린다. 값과 미분은 모두 이 프레임워크(core.Tensor)로 계산한다.

    uv run python src/experiments/draw_activations.py      # 몇 초. figures/activations.png

- 실선 = 함수 f(x), 점선 = 미분 f'(x). 미분은 손으로 쓴 식이 아니라 backward()로 구한 기울기다.
- Softmax는 숫자 하나가 아니라 벡터 전체를 받으므로 예시 입력 하나로 막대그래프를 그린다.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from core import Tensor
from steps.experiment_init import plain_log_axis  # noqa: F401  (한글 글꼴 설정도 함께 불러온다)
from utils import FIG_DIR

X = np.linspace(-5, 5, 1001)
F_COLOR, D_COLOR = "#378ADD", "#E24B4A"


def value_and_grad(fn):
    """fn(Tensor) → Tensor. 각 x에서의 값과 미분(backward로 구한 기울기)을 돌려준다."""
    x = Tensor(X.copy(), requires_grad=True)
    y = fn(x)
    y.sum().backward()  # 각 원소가 따로 계산되므로 합의 기울기 = 원소별 미분
    return y.data, x.grad


ACTS = [
    ("Sigmoid", lambda t: t.sigmoid(), "출력 0 ~ 1, 미분 최대 0.25 (x = 0)", (-0.15, 1.15)),
    ("Tanh", lambda t: t.tanh(), "출력 -1 ~ 1, 0 중심, 미분 최대 1 (x = 0)", (-1.2, 1.2)),
    ("ReLU", lambda t: t.relu(), "max(0, x). 양수 미분 1, 음수 미분 0", (-1.0, 5.2)),
    ("LeakyReLU", lambda t: t.leaky_relu(0.01), "음수 쪽 기울기 0.01 (x = -5에서 -0.05)", (-1.0, 5.2)),
    ("ELU", lambda t: t.elu(1.0), "음수 쪽 $\\alpha(e^x - 1)$ → -1에 가까워짐 (α = 1)", (-1.3, 5.2)),
]


def main():
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    for ax, (name, fn, note, ylim) in zip(axes.flat, ACTS):
        y, d = value_and_grad(fn)
        ax.axhline(0, color="#B4B2A9", lw=0.8)
        ax.axvline(0, color="#B4B2A9", lw=0.8)
        ax.plot(X, y, color=F_COLOR, lw=2.2, label="f(x)")
        ax.plot(X, d, color=D_COLOR, lw=1.8, ls="--", label="f'(x) (backward로 계산)")
        ax.set(title=name, xlim=(-5, 5), ylim=ylim, xlabel="x")
        ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#D3D1C7"))
        ax.legend(loc="lower right", fontsize=8.5)

    # Softmax: 벡터 → 확률. 예시 입력(logits) 하나로 보인다.
    ax = axes.flat[5]
    z = np.array([2.0, 1.0, 0.1, -1.0])
    s = Tensor(z).softmax().data
    idx = np.arange(len(z))
    ax.bar(idx - 0.2, z, width=0.4, color="#B4B2A9", label="입력 z (logits)")
    ax.bar(idx + 0.2, s, width=0.4, color=F_COLOR, label="Softmax 출력 (확률)")
    for i in idx:
        ax.text(i + 0.2, s[i] + 0.05, f"{s[i]:.2f}", ha="center", fontsize=9)
        ax.text(i - 0.2, z[i] + (0.05 if z[i] >= 0 else -0.25), f"{z[i]:g}", ha="center", fontsize=9,
                color="#5F5E5A")
    ax.axhline(0, color="#B4B2A9", lw=0.8)
    ax.set(title="Softmax (벡터 입력 → 확률)", xticks=idx, xticklabels=[f"클래스 {i}" for i in idx],
           ylim=(-1.4, 3.4))
    ax.text(0.03, 0.97, f"$e^{{z_i}} / \\sum_j e^{{z_j}}$, 합 = {s.sum():.2f}\n큰 값이 더 크게 강조된다", transform=ax.transAxes,
            va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#D3D1C7"))
    ax.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("활성화 함수의 모양(실선)과 미분(점선): 값과 미분 모두 이 프레임워크로 계산", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/activations.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("→ figures/activations.png")


if __name__ == "__main__":
    main()
