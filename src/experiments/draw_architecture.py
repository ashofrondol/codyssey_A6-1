"""모델 아키텍처 그림: AlexNet 논문(Krizhevsky et al., 2012) Figure 2처럼 층마다 출력을 3D 상자로 그린다.

    uv run python src/experiments/draw_architecture.py      # 몇 초. figures/arch_*.png 세 장

- 상자 하나 = 한 층의 출력. 높이는 뉴런 수의 제곱근에 비례한다(784개가 10개보다 약 9배 높다).
- 상자 사이의 부채꼴 선 = 완전연결(앞 층의 모든 뉴런이 다음 층의 모든 뉴런과 연결).
- 상자 아래 칸 글자 = 그 연결의 가중치 행렬 W 크기와 활성화 함수. 괄호 안은 파라미터 수(W + b).
- 층 이름은 구조 그림의 관례를 따른다: Input, Flatten, FC(Fully Connected, 완전연결층)에 번호를 붙이고
  출력층은 역할대로 Output이라고 쓴다. FC는 PyTorch의 nn.Linear, Keras의 Dense와 같은 층이고,
  출력층도 계산은 FC와 같다(가중합 + 편향, 뒤에 Softmax/Sigmoid).
- 층 크기는 각 스크립트의 nn.mlp([...]) 호출과 같다(train_mnist.py, train_xor.py, experiment_*.py).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from data_utils import load_mnist
from steps.experiment_init import plain_log_axis  # noqa: F401  (한글 글꼴 설정도 함께 불러온다)
from utils import FIG_DIR

DEPTH = (0.35, 0.25)  # 상자의 깊이 방향(오른쪽 위로 비스듬히)
COLORS = {"input": "#B5D4F4", "flat": "#C0DD97", "hidden": "#FAC775", "out": "#F4C0D1", "drop": "#D3D1C7"}


def shade(hex_color, k):
    """색을 k배 어둡게(k<1) 만든다. 윗면·옆면 음영용."""
    rgb = np.array(matplotlib.colors.to_rgb(hex_color))
    return tuple(np.clip(rgb * k, 0, 1))


def cuboid(ax, x, y, w, h, color, depth=DEPTH, alpha=1.0, z=1):
    """앞면 왼쪽 아래가 (x, y)인 상자. 앞면, 윗면, 옆면을 다른 밝기로 칠한다."""
    dx, dy = depth
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    top = [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)]
    side = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    for pts, k in [(side, 0.75), (top, 0.9), (front, 1.0)]:
        ax.add_patch(Polygon(pts, closed=True, facecolor=shade(color, k), edgecolor="#444441",
                             lw=0.8, alpha=alpha, zorder=z))


def fan(ax, a, b, n=7, color="#888780"):
    """완전연결 표시: 앞 상자 오른쪽 면의 점 n개에서 다음 상자 왼쪽 면의 점 n개로 선을 긋는다."""
    (x1, y1, h1), (x2, y2, h2) = a, b
    ys1 = np.linspace(y1 + 0.08 * h1, y1 + 0.92 * h1, n)
    ys2 = np.linspace(y2 + 0.08 * h2, y2 + 0.92 * h2, n)
    for s in ys1:
        for t in ys2:
            ax.plot([x1, x2], [s, t], color=color, lw=0.35, alpha=0.35, zorder=0)


def label_arrow(ax, x1, x2, y, text):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=12, color="#2C2C2A",
                                 lw=1.1, zorder=3))
    ax.text((x1 + x2) / 2, y + 0.12, text, ha="center", va="bottom", fontsize=8.5, zorder=4)


def label_below(ax, x1, x2, y, text):
    """완전연결 부채꼴 아래에 W 크기, 활성화, 파라미터 수를 적는다."""
    ax.text((x1 + x2) / 2, y, text, ha="center", va="top", fontsize=8.5, zorder=4,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#B4B2A9", lw=0.6))


def height(n, scale):
    return scale * np.sqrt(n)


def draw_mlp(ax, sizes, names, kinds, acts, scale, gap, title=None, dropout=None, image=None, w=0.28):
    """sizes 순서대로 상자를 놓는다. 모든 상자의 세로 중심을 맞춘다(AlexNet 그림처럼 한 줄로)."""
    x = 0.0
    boxes = []
    for i, (n, name, kind) in enumerate(zip(sizes, names, kinds)):
        h = height(n, scale)
        y = -h / 2
        if kind == "input" and image is not None:
            # 입력 이미지: 정사각형 상자 앞면에 실제 MNIST 숫자를 그린다(28 × 28 × 1).
            side = height(784, scale) * 0.62
            y = -side / 2
            cuboid(ax, x, y, side, side, COLORS["input"], depth=(0.12, 0.09))
            ax.imshow(image, cmap="gray_r", extent=(x, x + side, y, y + side), zorder=2, interpolation="nearest")
            ax.text(x + side / 2, y - 0.25, "28", ha="center", va="top", fontsize=8.5)
            ax.text(x - 0.12, y + side / 2, "28", ha="right", va="center", fontsize=8.5)
            ax.text(x + side / 2, y + side + 0.35, name, ha="center", va="bottom", fontsize=9.5)
            boxes.append((x + side, y, side, x))
            x += side + gap * 0.75
            continue
        cuboid(ax, x, y, w, h, COLORS[kind])
        ax.text(x + w / 2 + DEPTH[0] / 2, y + h + DEPTH[1] + 0.12, name, ha="center", va="bottom",
                fontsize=9.5)
        ax.text(x + w / 2, y - 0.15, f"{n:,}", ha="center", va="top", fontsize=9)
        if dropout and kind == "hidden":
            ax.text(x + w / 2, y - 0.5, f"Dropout p={dropout}", ha="center", va="top", fontsize=7.5,
                    color="#5F5E5A")
        boxes.append((x + w + DEPTH[0], y, h, x))
        x += w + gap

    top = max(b[1] + b[2] for b in boxes)
    bottom = min(b[1] for b in boxes)
    label_y = bottom - (0.75 if dropout else 0.45)  # 모든 W 라벨을 한 줄에 둔다
    for i in range(len(boxes) - 1):
        right, y1, h1, _ = boxes[i]
        _, y2, h2, left = boxes[i + 1]
        if kinds[i] == "input":
            # 이미지 → 펼치기: 연결이 아니라 모양만 바꾼다(가중치 없음).
            label_arrow(ax, right + 0.15, left - 0.08, 0, "28×28 → 784\n(가중치 없음)")
            continue
        fan(ax, (right, y1, h1), (left, y2, h2))
        n_in, n_out = sizes[i], sizes[i + 1]
        params = n_in * n_out + n_out
        label_below(ax, right, left, label_y,
                    f"W {n_in}×{n_out}\n{acts[i]}\n({params:,})")
    total = sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1) if kinds[i] != "input")
    if title:
        ax.set_title(f"{title}   ·   파라미터 {total:,}개", fontsize=11, loc="left", pad=4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()
    ax.set_ylim(label_y - 1.25, top + DEPTH[1] + 0.75)
    return total


def legend(fig, y=0.02, image=False):
    items = ([("Input", COLORS["input"]), ("Flatten", COLORS["flat"])] if image else [("Input", COLORS["flat"])]) + \
        [("FC (hidden)", COLORS["hidden"]), ("Output", COLORS["out"])]
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#444441") for _, c in items]
    fig.legend(handles, [t for t, _ in items], loc="lower center", ncol=len(items), fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, y))


def main():
    Xtr, ytr, _, _ = load_mnist(flatten=False)
    digit = Xtr[0]  # 학습 데이터 첫 장(숫자 5)

    # 1. MNIST 분류 모델 (train_mnist.py)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    draw_mlp(ax, [784, 784, 256, 128, 10],
             ["Input", "Flatten", "FC1", "FC2", "Output"],
             ["input", "flat", "hidden", "hidden", "out"],
             ["", "ReLU", "ReLU", "Softmax"], scale=0.16, gap=2.6,
             title="MNIST 분류 모델 (src/steps/train_mnist.py): 784 → 256 → 128 → 10, He 초기화, Adam", image=digit)
    legend(fig, image=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{FIG_DIR}/arch_mnist.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    # 2. XOR 모델 (train_xor.py)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    draw_mlp(ax, [2, 8, 1], ["Input (x₁, x₂)", "FC1", "Output"], ["flat", "hidden", "out"],
             ["ReLU", "Sigmoid"], scale=0.55, gap=2.4,
             title="XOR 모델 (src/steps/train_xor.py): 2 → 8 → 1, BCE 손실")
    legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{FIG_DIR}/arch_xor.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    # 3. 실험에 쓴 모델들 (experiment_init.py, experiment_bonus.py)
    rows = [
        ("초기화 비교 MNIST · 활성화 비교 (experiment_init.py, experiment_bonus.py 2)", [784, 256, 256, 10],
         ["ReLU 등", "ReLU 등", "Softmax"], None),
        ("Dropout·L2 비교 (experiment_bonus.py 1): 학습 데이터 1,000장", [784, 512, 512, 10],
         ["ReLU", "ReLU", "Softmax"], 0.5),
    ]
    fig, axes = plt.subplots(len(rows) + 1, 1, figsize=(11, 10.5), gridspec_kw={"height_ratios": [1, 1, 1.1]})
    for ax, (title, sizes, acts, p) in zip(axes, rows):
        names = ["Input"] + [f"FC{i + 1}" for i in range(len(sizes) - 2)] + ["Output"]
        kinds = ["flat"] + ["hidden"] * (len(sizes) - 2) + ["out"]
        draw_mlp(ax, sizes, names, kinds, acts, scale=0.12, gap=2.6, title=title, dropout=p)
    # 깊은 신호 실험: 은닉층 10개 (같은 모양이 반복되므로 상자만 그리고 연결은 생략)
    ax = axes[-1]
    sizes = [784] + [256] * 10 + [10]
    x = 0.0
    for i, n in enumerate(sizes):
        kind = "flat" if i == 0 else ("out" if i == len(sizes) - 1 else "hidden")
        h = height(n, 0.12)
        cuboid(ax, x, -h / 2, 0.22, h, COLORS[kind])
        ax.text(x + 0.11, -h / 2 - 0.15, f"{n}", ha="center", va="top", fontsize=8)
        if 0 < i < len(sizes) - 1:
            ax.text(x + 0.11, h / 2 + 0.4, f"FC{i}", ha="center", va="bottom", fontsize=8, color="#5F5E5A")
        elif i == 0:
            ax.text(x + 0.11, -h / 2 - 0.6, "Input", ha="center", va="top", fontsize=8, color="#5F5E5A")
        else:
            ax.text(x + 0.11, h / 2 + 0.4, "Output", ha="center", va="bottom", fontsize=8,
                    color="#5F5E5A")
        if i < len(sizes) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.6, 0), (x + 1.05, 0), arrowstyle="-|>", mutation_scale=9,
                                         color="#2C2C2A", lw=0.9))
        x += 1.15
    ax.set_title("깊은 신호 실험 (experiment_init.py 4): 784 → 256 × 10층 (ReLU) → 10",
                 fontsize=11, loc="left", pad=4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()
    legend(fig, y=0.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{FIG_DIR}/arch_experiments.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("→ figures/arch_mnist.png, figures/arch_xor.png, figures/arch_experiments.png")


if __name__ == "__main__":
    main()
