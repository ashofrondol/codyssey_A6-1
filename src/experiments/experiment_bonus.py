"""보너스 실험: (1) Dropout과 L2 정규화의 과적합 억제, (2) 활성화 함수 비교.

    uv run python src/experiments/experiment_bonus.py      # 약 7~8분. 그래프는 figures/, 로그는 logs/experiment_bonus.log

(1) 정규화: 과적합이 잘 일어나도록 MNIST 학습 데이터 1,000장만 쓰고, 큰 모델(784 → 512 → 512 → 10)을
    100 epoch 학습한다. 정규화 없음 / Dropout 0.5 / L2 1e-3 / 둘 다 를 비교한다.
    평가는 테스트 10,000장 전체로 한다.
(2) 활성화: 같은 구조(784 → 256 → 256 → 10, 초기화는 각 함수에 맞게)로 MNIST 1 epoch를 학습해
    Sigmoid, Tanh, ReLU, LeakyReLU, ELU를 비교한다.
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
from steps.experiment_init import plain_log_axis  # noqa: F401  (글꼴 설정도 함께 불러온다)
from utils import FIG_DIR, Logger


def accuracy(model, X, y, batch=2500):
    model.eval()
    correct = 0
    with no_grad():
        for i in range(0, len(X), batch):
            correct += int((model(Tensor(X[i:i + batch])).data.argmax(1) == y[i:i + batch]).sum())
    model.train()
    return correct / len(X)


def part_regularization(log, Xtr, ytr, Xte, yte):
    log("=== 1. Dropout과 L2: MNIST 1,000장, 784 → 512 → 512 → 10 (ReLU, He), Adam lr 0.001, 100 epoch ===")
    rng0 = np.random.default_rng(0)
    idx = rng0.choice(len(Xtr), 1000, replace=False)
    Xs, ys = Xtr[idx], ytr[idx]
    configs = [("정규화 없음", 0.0, 0.0, "#E24B4A"), ("Dropout 0.5", 0.5, 0.0, "#378ADD"),
               ("L2 1e-3", 0.0, 1e-3, "#1D9E75"), ("Dropout 0.5 + L2 1e-3", 0.5, 1e-3, "#7F77DD")]
    hist = {}
    log(f"{'설정':<22}{'학습 정확도':>10}{'테스트 정확도':>12}{'차이(과적합)':>12}{'최고 테스트':>12}{'시간':>8}")
    for name, p, wd, _ in configs:
        t0 = time.time()
        rng = np.random.default_rng(0)
        model = nn.mlp([784, 512, 512, 10], activation="relu", init="he", rng=rng, dropout=p)
        opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=wd)
        rows = []
        for ep in range(1, 101):
            losses = []
            for xb, yb in DataLoader(Xs, ys, 64, rng=rng):
                opt.zero_grad()
                loss = nn.cross_entropy(model(Tensor(xb)), yb)
                loss.backward()
                opt.step()
                losses.append(loss.item())
            if ep % 5 == 0 or ep == 1:
                rows.append((ep, np.mean(losses), accuracy(model, Xs, ys), accuracy(model, Xte, yte)))
        hist[name] = np.array(rows)
        tr, te = rows[-1][2], rows[-1][3]
        best = max(r[3] for r in rows)
        log(f"{name:<22}{tr * 100:9.1f}%{te * 100:11.2f}%{(tr - te) * 100:10.1f}%p{best * 100:11.2f}%"
            f"{time.time() - t0:7.0f}초")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for name, _, _, c in configs:
        h = hist[name]
        axes[0].plot(h[:, 0], h[:, 3] * 100, color=c, lw=2, label=name)
        axes[1].plot(h[:, 0], (h[:, 2] - h[:, 3]) * 100, color=c, lw=2, label=name)
    axes[0].set(title="테스트 정확도 (10,000장)", xlabel="Epoch", ylabel="정확도 (%)", ylim=(85, 93))
    axes[1].set(title="학습 정확도 - 테스트 정확도 (작을수록 덜 외움)", xlabel="Epoch", ylabel="차이 (%p)")
    for ax in axes:
        ax.legend(fontsize=9)
    fig.suptitle("학습 데이터 1,000장으로 큰 모델을 학습할 때: 정규화가 과적합을 얼마나 줄이나", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/bonus_regularization.png", bbox_inches="tight")
    plt.close(fig)
    log("→ figures/bonus_regularization.png")


def part_activations(log, Xtr, ytr, Xte, yte):
    log("\n=== 2. 활성화 함수 비교: MNIST 784 → 256 → 256 → 10, SGD lr 0.05, batch 64, 1 epoch, seed 0 ===")
    configs = [("sigmoid", "xavier", "#BA7517"), ("tanh", "xavier", "#7F77DD"), ("relu", "he", "#378ADD"),
               ("leaky_relu", "he", "#1D9E75"), ("elu", "he", "#E24B4A")]
    curves = {}
    log(f"{'활성화':<12}{'초기화':<8}{'100번째 loss':>12}{'마지막 loss':>12}{'테스트 정확도':>13}")
    for act, init, _ in configs:
        rng = np.random.default_rng(0)
        model = nn.mlp([784, 256, 256, 10], activation=act, init=init, rng=rng)
        opt = optim.SGD(model.parameters(), lr=0.05)
        losses = []
        for xb, yb in DataLoader(Xtr, ytr, 64, rng=rng):
            opt.zero_grad()
            loss = nn.cross_entropy(model(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        losses = np.array(losses)
        acc = accuracy(model, Xte, yte)
        curves[act] = (losses, acc)
        log(f"{act:<12}{init:<8}{np.mean(losses[95:105]):12.3f}{np.mean(losses[-50:]):12.3f}{acc * 100:12.2f}%")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for act, init, c in configs:
        losses, acc = curves[act]
        k = 20
        sm = np.convolve(losses, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(sm)) + k - 1, sm, color=c, lw=2, label=f"{act} ({init}) — 테스트 {acc * 100:.1f}%")
    ax.set(title="활성화 함수별 MNIST 1 epoch 학습 곡선 (SGD lr 0.05, 20배치 이동 평균)",
           xlabel="반복 (배치 64개씩)", ylabel="Loss (교차 엔트로피)", ylim=(0, 2.4))
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/bonus_activations.png", bbox_inches="tight")
    plt.close(fig)
    log("→ figures/bonus_activations.png")


def main():
    log = Logger("experiment_bonus.log")
    Xtr, ytr, Xte, yte = load_mnist()
    part_regularization(log, Xtr, ytr, Xte, yte)
    part_activations(log, Xtr, ytr, Xte, yte)
    log.close()


if __name__ == "__main__":
    main()
