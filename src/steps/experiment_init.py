"""초기화 비교 실험: Zero / Random / He (+ Xavier)가 학습에 주는 영향을 재현하고 그래프로 남긴다.

    uv run python src/steps/experiment_init.py        # 약 1분. 그래프는 figures/, 로그는 logs/experiment_init.log

실험 구성
  A. XOR (명세 필수): 2 → 8 (ReLU) → 1, 100 epoch, seed 20개. 명세 예시처럼 Loss 곡선을 한 그래프에 겹친다.
  B. 대칭성: Zero Init은 아무것도 움직이지 않고, 0이 아닌 같은 값(0.5)으로 시작하면 움직이지만 뉴런 8개가 끝까지 똑같다.
  C. MNIST (넓은 층): 784 → 256 → 256 → 10, SGD 1 epoch. 입력이 784개라 초기화 크기 차이가 크게 드러난다.
  D. 깊은 신경망의 신호 크기: 10층 ReLU에서 층마다 활성값과 기울기의 크기를 잰다 (소실·폭주).
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
import nn
import optim
from core import Tensor, no_grad
from data_utils import DataLoader, load_mnist, make_xor
from steps.train_xor import train as train_xor
from utils import FIG_DIR, Logger

from matplotlib import font_manager

_available = {f.name for f in font_manager.fontManager.ttflist}
_korean = next((f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"] if f in _available),
               "DejaVu Sans")  # 한글 글꼴이 없으면 기본 글꼴 (한글이 네모로 보일 수 있다)
plt.rcParams.update({"font.family": _korean,
                     "axes.unicode_minus": False, "mathtext.fontset": "dejavusans", "figure.dpi": 120,
                     "axes.spines.top": False, "axes.spines.right": False})
def plain_log_axis(ax):
    """로그 축 눈금을 10^-3 같은 수식 대신 0.001처럼 쓴다 (한글 글꼴에 수식용 마이너스 기호가 없어서)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    def fmt(v, _):
        if v <= 0:
            return ""
        e = int(round(np.log10(v)))
        return f"{v:g}" if -3 <= e <= 4 else f"1e{e}"

    ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    ax.yaxis.set_minor_formatter(NullFormatter())


COLORS = {"zero": "#E24B4A", "random": "#BA7517", "xavier": "#1D9E75", "he": "#378ADD"}
LABELS = {"zero": "Zero Init", "random": "Random Init (N(0, 1))", "xavier": "Xavier Init", "he": "He Init"}
N_SEEDS = 20


def part_a_xor(log):
    """A. XOR: 초기화별 Loss 곡선 (seed 20개의 중앙값과 25~75% 범위)."""
    log("\n=== A. XOR: 2 → 8 (ReLU) → 1, 100 epoch, seed 0~19 ===")
    log("He의 첫 층 표준편차는 √(2/n_in) = √(2/2) = 1로 Random과 같다. 둘째 층(n_in = 8)만 0.5로 다르다.")
    curves = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (opt, lr) in zip(axes, [("adam", 0.05), ("sgd", 0.5)]):
        log(f"\n[{opt.upper()} lr={lr}]")
        log(f"{'Initialization':<24}{'Epoch 5':>9}{'Epoch 50':>10}{'Epoch 100':>11}"
            f"{'Loss<0.1':>10}{'명세 통과':>10}{'Loss<0.1 첫 epoch(중앙값)':>26}")
        for init in ["zero", "random", "xavier", "he"]:
            runs = [train_xor(init, opt, lr, 100, s, verbose=False) for s in range(N_SEEDS)]
            L = np.array([r["losses"] for r in runs])
            final_acc = np.array([r["accs"][-1] for r in runs])
            curves[(opt, init)] = L
            med, q1, q3 = np.median(L, 0), np.percentile(L, 25, 0), np.percentile(L, 75, 0)
            ep = np.arange(L.shape[1])
            ls = "--" if init == "xavier" else "-"
            ax.plot(ep, med, color=COLORS[init], lw=2.2, ls=ls, label=LABELS[init])
            ax.fill_between(ep, q1, q3, color=COLORS[init], alpha=0.15)
            conv = int((L[:, -1] < 0.1).sum())
            passed = int(((L[:, -1] < 0.1) | (final_acc >= 0.95)).sum())  # 명세: Loss < 0.1 또는 정확도 95% 이상
            first = [next((i for i, v in enumerate(row) if v < 0.1), np.nan) for row in L]
            first_med = np.nanmedian(first) if conv else float("nan")
            log(f"{LABELS[init]:<24}{med[5]:9.4f}{med[50]:10.4f}{med[100]:11.4f}"
                f"{conv:>7}/{N_SEEDS}{passed:>7}/{N_SEEDS}{first_med:>20.0f}")
        ax.axhline(0.1, color="gray", lw=0.8, ls=":")
        ax.text(101, 0.1, " 0.1", va="center", color="gray", fontsize=8)
        ax.set(title=f"XOR, {opt.upper()} (lr {lr}) — seed {N_SEEDS}개의 중앙값, 띠는 25~75%",
               xlabel="Epoch", xlim=(0, 100), ylim=(0, 1.0))
    axes[0].set_ylabel("Loss (BCE)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/init_xor_loss.png", bbox_inches="tight")
    plt.close(fig)
    log("→ figures/init_xor_loss.png")
    return curves


def part_b_symmetry(log):
    """B. Zero Init의 대칭성: 은닉 뉴런이 끝까지 같은 값을 갖는다."""
    log("\n=== B. Zero Init의 대칭성 (XOR, 은닉층 8개, SGD lr 0.5, 300 epoch) ===")
    X, y = make_xor()
    xt = Tensor(X)
    results = {}
    # same: 모든 가중치를 0.5로 시작한다. Zero Init은 기울기까지 0이라 "움직여도 계속 똑같은가"를 볼 수 없어서 넣었다
    for hidden_act, init in [("relu", "zero"), ("sigmoid", "zero"), ("sigmoid", "same"), ("sigmoid", "he")]:
        rng = np.random.default_rng(0)
        act = nn.ReLU() if hidden_act == "relu" else nn.Sigmoid()
        base = "zero" if init == "same" else init
        model = nn.Sequential(nn.Linear(2, 8, init=base, rng=rng), act, nn.Linear(8, 1, init=base, rng=rng))
        if init == "same":
            for layer in (model.layers[0], model.layers[2]):
                layer.W.data[:] = 0.5
        opt = optim.SGD(model.parameters(), lr=0.5)
        losses = []
        for _ in range(300):
            opt.zero_grad()
            loss = nn.binary_cross_entropy_with_logits(model(xt), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        W1 = model.layers[0].W.data
        spread = float(W1.std(axis=1).max())  # 같은 입력에서 나가는 가중치 8개가 얼마나 다른가
        results[(hidden_act, init)] = (losses, W1.copy())
        log(f"{hidden_act:>8} + {init:<5}: loss {losses[0]:.4f} → {losses[-1]:.4f}, "
            f"첫 층 W의 |값| 최대 {np.abs(W1).max():.4f}, 뉴런 사이 차이(표준편차) {spread:.2e}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    styles = {("relu", "zero"): ("#E24B4A", "-", "ReLU + Zero: 아무것도 안 바뀜"),
              ("sigmoid", "zero"): ("#7A3E9D", "--", "Sigmoid + Zero: 아무것도 안 바뀜 (빨간 선과 겹침)"),
              ("sigmoid", "same"): ("#BA7517", "-", "Sigmoid + 모두 0.5: 바뀌지만 뉴런 8개가 같음"),
              ("sigmoid", "he"): ("#378ADD", "-", "Sigmoid + He: 대칭이 깨져 학습됨")}
    for key, (losses, _) in results.items():
        c, ls, lab = styles[key]
        axes[0].plot(losses, color=c, ls=ls, lw=2, label=lab)
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss (BCE)", ylim=(0, 0.95))
    axes[0].legend(fontsize=8.5, loc="lower left")
    for ax, key, title in [(axes[1], ("sigmoid", "same"), "Sigmoid + 모두 0.5: 첫 층 W (300 epoch 후)"),
                           (axes[2], ("sigmoid", "he"), "Sigmoid + He: 첫 층 W (300 epoch 후)")]:
        W = results[key][1]
        lim = max(np.abs(W).max(), 1e-9)
        im = ax.imshow(W, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
        for (i, j), v in np.ndenumerate(W):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7)
        ax.set(title=title, xlabel="은닉 뉴런 1~8", ylabel="입력", xticks=range(8), xticklabels=range(1, 9),
               yticks=[0, 1], yticklabels=["x1", "x2"])
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/init_zero_symmetry.png", bbox_inches="tight")
    plt.close(fig)
    log("→ figures/init_zero_symmetry.png")
    return results


def part_c_mnist(log):
    """C. MNIST 784 → 256 → 256 → 10, SGD lr 0.05, batch 64, 1 epoch."""
    log("\n=== C. MNIST: 784 → 256 → 256 → 10 (ReLU), SGD lr 0.05, batch 64, 1 epoch, seed 0 ===")
    Xtr, ytr, Xte, yte = load_mnist()
    out = {}
    log(f"{'Initialization':<24}{'첫 배치 loss':>12}{'100번째':>10}{'300번째':>10}{'마지막':>10}{'테스트 정확도':>14}")
    for init in ["zero", "random", "xavier", "he"]:
        rng = np.random.default_rng(0)
        model = nn.mlp([784, 256, 256, 10], activation="relu", init=init, rng=rng)
        opt = optim.SGD(model.parameters(), lr=0.05)
        losses = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for xb, yb in DataLoader(Xtr, ytr, 64, rng=rng):
                opt.zero_grad()
                loss = nn.cross_entropy(model(Tensor(xb)), yb)
                loss.backward()
                opt.step()
                losses.append(loss.item())
            with no_grad():
                acc = float((model(Tensor(Xte)).data.argmax(1) == yte).mean())
        losses = np.array(losses)
        out[init] = (losses, acc)
        sm = lambda i: np.mean(losses[max(0, i - 5):i + 5])  # 앞뒤 10배치 평균
        log(f"{LABELS[init]:<24}{losses[0]:12.2f}{sm(100):10.3f}{sm(300):10.3f}{np.mean(losses[-50:]):10.3f}"
            f"{acc * 100:13.1f}%")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for init, (losses, acc) in out.items():
        k = 20
        smooth = np.convolve(losses, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(smooth)) + k - 1, smooth, color=COLORS[init], lw=2,
                ls="--" if init == "xavier" else "-", label=f"{LABELS[init]} (테스트 {acc * 100:.1f}%)")
    ax.set_yscale("log")
    plain_log_axis(ax)
    ax.axhline(np.log(10), color="gray", lw=0.8, ls=":")
    ax.text(450, np.log(10) * 1.15, "ln 10 = 2.30 (10개 중 찍기 수준)", color="gray", fontsize=8)
    ax.set(title="MNIST 1 epoch, SGD lr 0.05 — 20배치 이동 평균 (y축 로그)", xlabel="반복 (배치 64개씩, 1 epoch = 938번)",
           ylabel="Loss (교차 엔트로피)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/init_mnist_loss.png", bbox_inches="tight")
    plt.close(fig)
    log("→ figures/init_mnist_loss.png")
    return out


def part_d_deep(log):
    """D. 10층 ReLU 신경망(폭 256)에서 층마다 활성값·기울기의 표준편차."""
    log("\n=== D. 깊은 신경망의 신호 크기: 784 → 256 × 10층 (ReLU) → 10, MNIST 512장, 학습 전 ===")
    Xtr, ytr, _, _ = load_mnist()
    xb, yb = Xtr[:512], ytr[:512]
    stats = {}
    for init in ["random", "xavier", "he"]:
        rng = np.random.default_rng(0)
        layers = [nn.Linear(784, 256, init=init, rng=rng)] + [nn.Linear(256, 256, init=init, rng=rng) for _ in range(9)]
        head = nn.Linear(256, 10, init=init, rng=rng)
        h = Tensor(xb)
        acts = []
        for lin in layers:
            h = lin(h).relu()
            acts.append(h)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loss = nn.cross_entropy(head(h), yb)
            loss.backward()
        a_std = [float(a.data.std()) for a in acts]
        g_std = [float(lin.W.grad.std()) for lin in layers]
        stats[init] = (a_std, g_std)
        log(f"{LABELS[init]:<24} 활성값 표준편차  1층 {a_std[0]:.3g}, 5층 {a_std[4]:.3g}, 10층 {a_std[9]:.3g}"
            f" | W 기울기 표준편차  1층 {g_std[0]:.3g}, 10층 {g_std[9]:.3g}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for init, (a_std, g_std) in stats.items():
        ls = "--" if init == "xavier" else "-"
        axes[0].plot(range(1, 11), a_std, "o" + ls, color=COLORS[init], lw=2, label=LABELS[init])
        axes[1].plot(range(1, 11), g_std, "o" + ls, color=COLORS[init], lw=2, label=LABELS[init])
    for ax, t, yl in [(axes[0], "순전파: 층별 활성값의 표준편차", "활성값 표준편차 (로그)"),
                      (axes[1], "역전파: 층별 가중치 기울기의 표준편차", "기울기 표준편차 (로그)")]:
        ax.set_yscale("log")
        plain_log_axis(ax)
        ax.set(title=t, xlabel="층 번호 (1 = 입력 쪽)", ylabel=yl, xticks=range(1, 11))
        ax.legend(fontsize=9)
    fig.suptitle("10층 ReLU 신경망, 학습 전 — Random은 층마다 약 12배씩 커지고(폭주), Xavier는 약 0.75배씩 줄고(소실), He는 거의 일정하다",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/init_deep_signal.png", bbox_inches="tight")
    plt.close(fig)
    log("→ figures/init_deep_signal.png")
    return stats


def main():
    log = Logger("experiment_init.log")
    log("초기화 비교 실험 (seed 고정: XOR은 seed 0~19, 나머지는 seed 0)")
    part_a_xor(log)
    part_b_symmetry(log)
    part_c_mnist(log)
    part_d_deep(log)
    log.close()


if __name__ == "__main__":
    main()
