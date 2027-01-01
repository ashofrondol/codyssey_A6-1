"""규제(regularization) 비교 실험: L2, L1, AdamW, Max-norm, Dropout, 조기 종료.

    uv run python src/experiments/experiment_regularization.py      # 약 30분. 로그 logs/experiment_regularization.log
                                                         # 그림 figures/reg_*.png

조건은 보너스 실험(experiment_bonus.py 1)과 같다: MNIST 학습 데이터 1,000장, 784 → 512 → 512 → 10 (ReLU, He),
Adam lr 0.001, batch 64, 100 epoch, seed 0. 과적합이 잘 일어나도록 일부러 데이터는 적고 모델은 크게 했다.

규제 세기(λ, c)는 테스트 데이터로 고르면 안 되므로, 학습에 쓰지 않은 MNIST 학습 이미지 10,000장을
검증 데이터로 따로 떼어 100 epoch 뒤 검증 정확도가 가장 높은 값을 골랐다. 테스트 10,000장은 마지막 보고에만 쓴다.
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
import nn
import optim
from core import Tensor, no_grad
from data_utils import DataLoader, load_mnist
from steps.experiment_init import plain_log_axis  # noqa: F401  (한글 글꼴 설정도 함께 불러온다)
from utils import FIG_DIR, Logger

EPOCHS = 100
EVAL_EVERY = 5

# (이름, 그룹, 옵티마이저 종류, 옵티마이저 인자, dropout)
CONFIGS = [("규제 없음", "없음", "adam", {}, 0.0)]
CONFIGS += [(f"L2 λ={v:g}", "L2", "adam", {"weight_decay": v}, 0.0) for v in (1e-4, 1e-3, 1e-2)]
CONFIGS += [(f"L1 λ={v:g}", "L1", "adam", {"l1": v}, 0.0) for v in (1e-5, 1e-4, 1e-3)]
CONFIGS += [(f"AdamW λ={v:g}", "AdamW", "adamw", {"weight_decay": v}, 0.0) for v in (0.01, 0.1, 1.0)]
CONFIGS += [(f"Max-norm c={v:g}", "Max-norm", "adam", {"max_norm": v}, 0.0) for v in (1.0, 1.5, 2.0, 3.0)]
CONFIGS += [("Dropout 0.5", "Dropout", "adam", {}, 0.5),
            ] + [(f"Dropout 0.5 + Max-norm c={v:g}", "Dropout + Max-norm", "adam", {"max_norm": v}, 0.5)
                 for v in (1.0, 1.5)]
COLORS = {"없음": "#5F5E5A", "L2": "#378ADD", "L1": "#1D9E75", "AdamW": "#7F77DD", "Max-norm": "#BA7517",
          "Dropout": "#E24B4A", "Dropout + Max-norm": "#D4537E"}


def accuracy(model, X, y, batch=2500):
    model.eval()
    correct = 0
    with no_grad():
        for i in range(0, len(X), batch):
            correct += int((model(Tensor(X[i:i + batch])).data.argmax(1) == y[i:i + batch]).sum())
    model.train()
    return correct / len(X)


def weight_stats(model, dead):
    """dead: 학습 이미지 1,000장 모두에서 0인 픽셀(가장자리 등). 그 픽셀에서 나가는 가중치는 데이터 기울기가 0이다."""
    W1 = [m for m in model.layers if isinstance(m, nn.Linear)][0].W.data
    col = np.sqrt((W1**2).sum(axis=0))
    small = np.abs(W1) < 1e-3
    return {"W1": W1.copy(), "near0": float(small.mean()), "near0_dead": float(small[dead].mean()),
            "near0_live": float(small[~dead].mean()), "abs_mean": float(np.abs(W1).mean()),
            "col_max": float(col.max()), "col_mean": float(col.mean())}


def run(cfg, Xs, ys, Xv, yv, Xte, yte, dead):
    name, group, kind, kw, p = cfg
    rng = np.random.default_rng(0)  # 보너스 실험과 같은 순서로 난수를 쓴다 (같은 시작 가중치, 같은 배치 순서)
    model = nn.mlp([784, 512, 512, 10], activation="relu", init="he", rng=rng, dropout=p)
    Opt = optim.AdamW if kind == "adamw" else optim.Adam
    opt = Opt(model.parameters(), lr=1e-3, **kw)
    rows = []
    for ep in range(1, EPOCHS + 1):
        for xb, yb in DataLoader(Xs, ys, 64, rng=rng):
            opt.zero_grad()
            nn.cross_entropy(model(Tensor(xb)), yb).backward()
            opt.step()
        if ep % EVAL_EVERY == 0 or ep == 1:
            rows.append((ep, accuracy(model, Xs, ys), accuracy(model, Xv, yv), accuracy(model, Xte, yte)))
    return np.array(rows), weight_stats(model, dead)


def draw_penalties():
    """L1과 L2 벌점의 모양과 미분: 가중치를 0 쪽으로 끄는 힘이 어떻게 다른가."""
    w = np.linspace(-2, 2, 401)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    ax.plot(w, 0.5 * w**2, color=COLORS["L2"], lw=2.2, label="L2: ½w²")
    ax.plot(w, np.abs(w), color=COLORS["L1"], lw=2.2, label="L1: |w|")
    ax.set(title="벌점의 크기", xlabel="가중치 w", ylabel="벌점")
    ax.legend()
    ax = axes[1]
    ax.plot(w, w, color=COLORS["L2"], lw=2.2, label="L2 미분: w (작아지면 힘도 작아짐)")
    ax.plot(w, np.sign(w), color=COLORS["L1"], lw=2.2, label="L1 미분: sign(w) (늘 1)")
    ax.axhline(0, color="#B4B2A9", lw=0.8)
    ax.set(title="0 쪽으로 끄는 힘 (벌점의 미분)", xlabel="가중치 w", ylabel="미분")
    ax.legend(fontsize=9)
    # 같은 λ로 원래 손실 없이 벌점만 있을 때 w = 1이 줄어드는 모습 (SGD, lr 0.1)
    ax = axes[2]
    steps = np.arange(0, 31)
    w2, w1 = [1.0], [1.0]
    for _ in steps[1:]:
        w2.append(w2[-1] - 0.1 * w2[-1])
        nxt = w1[-1] - 0.1 * np.sign(w1[-1])
        w1.append(0.0 if np.sign(nxt) != np.sign(w1[-1]) else nxt)  # 0을 지나치면 0에서 멈춤
    ax.plot(steps, w2, "o-", color=COLORS["L2"], ms=3, label="L2: 매번 10%씩 줄어듦 → 0에 닿지 않음")
    ax.plot(steps, w1, "o-", color=COLORS["L1"], ms=3, label="L1: 매번 0.1씩 줄어듦 → 10걸음에 정확히 0")
    ax.set(title="벌점만 있을 때 w = 1이 줄어드는 모습 (λ = 1, 학습률 0.1)", xlabel="걸음", ylabel="w")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/reg_penalty_shapes.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    log = Logger("experiment_regularization.log")
    Xtr, ytr, Xte, yte = load_mnist()
    idx = np.random.default_rng(0).choice(len(Xtr), 1000, replace=False)  # 보너스 실험과 같은 1,000장
    rest = np.setdiff1d(np.arange(len(Xtr)), idx)
    vidx = np.random.default_rng(1).choice(rest, 10000, replace=False)  # 학습에 안 쓴 10,000장 = 검증
    Xs, ys, Xv, yv = Xtr[idx], ytr[idx], Xtr[vidx], ytr[vidx]
    log(f"학습 {len(Xs):,}장, 검증 {len(Xv):,}장 (학습 이미지 중 학습에 안 쓴 것), 테스트 {len(Xte):,}장")
    dead = (Xs == 0).all(axis=0)
    log(f"모델 784 → 512 → 512 → 10 (ReLU, He), Adam/AdamW lr 0.001, batch 64, {EPOCHS} epoch, seed 0")
    log(f"학습 1,000장 모두에서 0인 픽셀: {dead.sum()}개 / 784개 ({dead.mean() * 100:.1f}%)"
        f" → FC1 가중치 중 {dead.mean() * 100:.1f}%는 데이터에서 오는 기울기가 항상 0\n")
    log(f"{'설정':<28}{'학습':>7}{'검증':>8}{'테스트':>8}{'차이':>8}{'|w|<1e-3':>10}{'평균|w|':>9}"
        f"{'열 길이 최대':>11}{'시간':>7}")

    results = {}
    for cfg in CONFIGS:
        t0 = time.time()
        hist, st = run(cfg, Xs, ys, Xv, yv, Xte, yte, dead)
        results[cfg[0]] = (cfg, hist, st)
        tr, va, te = hist[-1, 1], hist[-1, 2], hist[-1, 3]
        log(f"{cfg[0]:<28}{tr * 100:6.1f}%{va * 100:7.2f}%{te * 100:7.2f}%{(tr - te) * 100:6.1f}%p"
            f"{st['near0'] * 100:9.1f}%{st['abs_mean']:9.4f}{st['col_max']:11.2f}{time.time() - t0:6.0f}초")

    # 그룹마다 검증 정확도(100 epoch)가 가장 높은 설정을 고른다
    log("\n=== 그룹별로 검증 정확도가 가장 높은 설정 (테스트는 고른 뒤에만 본다) ===")
    best = {}
    for name, (cfg, hist, st) in results.items():
        g = cfg[1]
        if g not in best or hist[-1, 2] > results[best[g]][1][-1, 2]:
            best[g] = name
    base_te = results["규제 없음"][1][-1, 3]
    for g, name in best.items():
        _, hist, st = results[name]
        log(f"{g:<20}{name:<28} 검증 {hist[-1, 2] * 100:6.2f}%  테스트 {hist[-1, 3] * 100:6.2f}% "
            f"({(hist[-1, 3] - base_te) * 100:+.2f}%p)  학습-테스트 차이 {(hist[-1, 1] - hist[-1, 3]) * 100:.1f}%p")

    log("\n=== |w| < 0.001인 FC1 가중치 비율: 항상 0인 픽셀에서 나가는 것 / 나머지 픽셀에서 나가는 것 ===")
    for name, (cfg, hist, st) in results.items():
        log(f"{name:<28} {st['near0_dead'] * 100:5.1f}% / {st['near0_live'] * 100:5.1f}%")

    log("\n=== 조기 종료 (규제 없음): 검증 정확도가 가장 높았던 시점에서 멈췄다면 ===")
    _, hist, _ = results["규제 없음"]
    k = int(np.argmax(hist[:, 2]))
    log(f"검증 최고 epoch {int(hist[k, 0])}: 검증 {hist[k, 2] * 100:.2f}%, 테스트 {hist[k, 3] * 100:.2f}% "
        f"(100 epoch까지 갔을 때 테스트 {hist[-1, 3] * 100:.2f}%)")
    for g, name in best.items():
        _, h, _ = results[name]
        k = int(np.argmax(h[:, 2]))
        log(f"  {name:<28} 검증 최고 epoch {int(h[k, 0]):>3}  그때 테스트 {h[k, 3] * 100:.2f}%")

    # 그림 1: 그룹별 최고 설정의 학습 곡선
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for g, name in best.items():
        _, h, _ = results[name]
        axes[0].plot(h[:, 0], h[:, 3] * 100, color=COLORS[g], lw=2, label=name)
        axes[1].plot(h[:, 0], (h[:, 1] - h[:, 3]) * 100, color=COLORS[g], lw=2, label=name)
    axes[0].set(title="테스트 정확도 (그룹마다 검증으로 고른 설정)", xlabel="Epoch", ylabel="정확도 (%)", ylim=(85, 94))
    axes[1].set(title="학습 정확도 - 테스트 정확도 (작을수록 덜 외움)", xlabel="Epoch", ylabel="차이 (%p)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/reg_curves.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    # 그림 2: 첫 층 가중치 분포와 뉴런별 가중치 길이
    shown = [best[g] for g in best]
    fig, axes = plt.subplots(2, len(shown), figsize=(3.0 * len(shown), 6.2))
    for j, name in enumerate(shown):
        cfg, _, st = results[name]
        W1 = st["W1"]
        ax = axes[0, j]
        ax.hist(W1.ravel(), bins=121, range=(-0.3, 0.3), color=COLORS[cfg[1]])
        ax.set_yscale("log")
        ax.set_title(f"{name}\n|w|<0.001: {st['near0'] * 100:.1f}%", fontsize=9)
        ax.set_xlabel("FC1 가중치 값", fontsize=8)
        ax = axes[1, j]
        ax.hist(np.sqrt((W1**2).sum(axis=0)), bins=40, color=COLORS[cfg[1]])
        ax.set_title(f"뉴런별 가중치 길이 (최대 {st['col_max']:.2f})", fontsize=9)
        ax.set_xlabel("‖W1의 열‖", fontsize=8)
    fig.suptitle("100 epoch 뒤 FC1(784 → 512) 가중치: 위 = 값의 분포(세로 로그), 아래 = 뉴런 512개의 가중치 길이",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/reg_weights.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    draw_penalties()
    log("\n→ figures/reg_curves.png, figures/reg_weights.png, figures/reg_penalty_shapes.png")
    log.close()


if __name__ == "__main__":
    main()
