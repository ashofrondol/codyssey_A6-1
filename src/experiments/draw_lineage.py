"""계보 그림 두 장: (1) 자동 미분과 딥러닝 프레임워크, (2) 가중치 초기화.

    uv run python src/experiments/draw_lineage.py      # 몇 초. figures/lineage_autodiff.png, figures/lineage_init.png

- 가로축은 발표 연도. 2005년 이후는 방법이 몰려 있어 1년을 3배 너비로 그린다.
- 한 줄(가로 띠)이 한 갈래다. 글상자 안 연도가 정확한 값이고, 겹치지 않게 가로 위치를 조금 옮긴 상자도 있다.
- 빨간 테두리 + 굵은 글씨 = 이 과제가 쓰는 기술. 실선 화살표 = 앞 방법을 직접 고치거나 넓힘,
  점선 = 아이디어를 물려받음. 대표적인 연결만 골랐다.
- 연도와 이름은 docs/07_papers.md "관련 논문"에서 원문(또는 Baydin 외 2018 서베이)으로 확인한 것만 넣었다.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from steps.experiment_init import plain_log_axis  # noqa: F401  (한글 글꼴 설정도 함께 불러온다)
from utils import FIG_DIR

OURS = "#D62728"
LANE_COLORS = ["#EAF2FB", "#F4F4F0"]


def year_x(y):
    """연도 → 가로 위치. 2005년까지는 1년 = 1, 그 뒤는 1년 = 3."""
    return y - 1960 if y <= 2005 else 45 + (y - 2005) * 3


def draw(nodes, edges, lanes, title, path, years, width=17, height=8.5, start=1960):
    fig, ax = plt.subplots(figsize=(width, height))
    n = len(lanes)
    for i, name in enumerate(lanes):  # 위에서 아래로 갈래
        y = n - 1 - i
        ax.axhspan(y - 0.5, y + 0.5, color=LANE_COLORS[i % 2], zorder=0)
        ax.text(year_x(start) - 1.5, y, name, ha="right", va="center", fontsize=11, fontweight="bold")
    pos = {}
    for key, node in nodes.items():
        lane, x_year, label, ours = node[:4]
        dy = node[4] if len(node) > 4 else 0.0  # 같은 갈래 안에서 위(+)·아래(-)로 비켜 놓기
        x, y = year_x(x_year), n - 1 - lane + dy
        pos[key] = (x, y)
        ax.text(x, y, label, ha="center", va="center", fontsize=9.5, zorder=3,
                fontweight="bold" if ours else "normal", color=OURS if ours else "black",
                bbox=dict(boxstyle="round,pad=0.35", fc="white",
                          ec=OURS if ours else "#555555", lw=2.4 if ours else 0.9))
    for a, b, solid in edges:
        ax.annotate("", xy=pos[b], xytext=pos[a], zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.1, ls="-" if solid else "--",
                                    shrinkA=26, shrinkB=26, connectionstyle="arc3,rad=0.08"))
    ax.set_xticks([year_x(y) for y in years], [str(y) for y in years])
    ax.axvline(year_x(2005), color="#999999", lw=0.8, ls=":")
    ax.text(year_x(2005) + 0.3, n - 0.45, "← 1년 = 1칸 | 1년 = 3칸 →", fontsize=8, color="#777777", va="top")
    ax.set_xlim(year_x(start) - 1, year_x(2028))
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_yticks([])
    for s in ["left", "top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=14, pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("→", path.replace(FIG_DIR, "figures"))


def autodiff_lineage():
    lanes = ["컴퓨터로\n미분 구하기", "자동 미분\n이론", "신경망\n학습", "정적 그래프\n(define-and-run)",
             "층 모듈\n(Lua)", "동적 그래프\n(define-by-run)", "이 과제"]
    up, dn = 0.2, -0.2
    nodes = {
        # 갈래, 그릴 위치(연도), 글자, 이 과제 기술인가, (위아래 비킴)
        "num": (0, 1969, "수치 미분 (유한 차분)\n(f(x+h) - f(x-h)) / 2h", True),
        "sym": (0, 1990, "기호 미분\n식을 식으로 미분", False),
        "wengert": (1, 1964, "Wengert 1964\n전진 모드", False, up),
        "linn": (1, 1969, "Linnainmaa 1970\n역방향 모드", False, dn),
        "werbos": (1, 1978, "Werbos 1974", False, dn),
        "speel": (1, 1982, "Speelpenning 1980\n첫 자동 역방향 구현", False, up),
        "griewank": (1, 1994, "Griewank 1989\n연구 부활", False, up),
        "rum": (2, 1986, "Rumelhart·Hinton·Williams 1986\n역전파 (back-propagation)", True),
        "theano": (3, 2008.5, "Theano 2008~\n기호 그래프 + 컴파일", False),
        "tf": (3, 2016, "TensorFlow 2016\n데이터 흐름 그래프", False),
        "torch7": (4, 2011, "Torch7 2011", False),
        "chainer": (5, 2013.5, "Chainer 2015\nDefine-by-Run", False, up),
        "autograd": (5, 2016.5, "autograd 2016\nNumPy용", False, dn),
        "pytorch": (5, 2019.5, "PyTorch 2017\n연산자 오버로딩", True, up),
        "jax": (5, 2022.5, "JAX 2018\n추적 + XLA 컴파일", False, dn),
        "ours": (6, 2021, "A6-1 (이 과제): NumPy 동적 그래프 + 역방향 자동 미분\n학습은 역전파, 수치 미분은 기울기 검증에만", True),
    }
    edges = [
        ("wengert", "linn", False), ("linn", "speel", True), ("werbos", "rum", False),
        ("speel", "griewank", True), ("rum", "theano", False), ("sym", "theano", False),
        ("theano", "tf", True), ("chainer", "pytorch", True), ("torch7", "pytorch", True),
        ("autograd", "jax", True), ("pytorch", "ours", True),
    ]
    years = [1960, 1970, 1980, 1990, 2000, 2005, 2010, 2015, 2020, 2025]
    draw(nodes, edges, lanes, "자동 미분과 딥러닝 프레임워크의 계보 (빨간 굵은 글씨 = 이 과제가 쓰는 기술)",
         f"{FIG_DIR}/lineage_autodiff.png", years)


def init_lineage():
    lanes = ["대칭 깨기", "입력 개수로\n크기 맞추기", "층별\n사전 학습", "다른 길\n(직교·정규화)", "이 과제 4종\n(가로 위치는\n연도와 무관)"]
    up, dn = 0.2, -0.2
    nodes = {
        "rum": (0, 1986, "Rumelhart 외 1986\n작은 무작위 값으로 대칭 깨기", False),
        "lecun": (1, 1998, "LeCun 외 1998\n표준편차 1/√n_in", False),
        "glorot": (1, 2009, "Glorot & Bengio 2010 (Xavier)\nVar = 2/(n_in + n_out)", True),
        "he": (1, 2015.5, "He 외 2015\nVar = 2/n_in (ReLU용)", True),
        "fixup": (1, 2021.5, "Fixup 2019\n잔차망 1만 층", False),
        "pre": (2, 2006, "2006~ 비지도\n층별 사전 학습", False),
        "saxe": (3, 2011.6, "Saxe 외 2014\n직교 행렬 초기화", False, up),
        "bn": (3, 2013.4, "Batch Norm 2015\n초기화에 덜 민감", False, dn),
        "lsuv": (3, 2019.5, "LSUV 2016\n직교 + 층마다 분산 1", False, up),
        "zero": (4, 1990, "Zero: 대칭이 안 깨짐\nXOR loss 0.6931 그대로", True),
        "random": (4, 2000, "Random N(0, 1)\nMNIST 첫 loss 1600", True),
        "xavier": (4, 2009.5, "Xavier\nMNIST 93.3%", True),
        "heours": (4, 2016.5, "He (기본값)\nMNIST 93.9%", True),
    }
    edges = [
        ("rum", "lecun", False), ("lecun", "glorot", True), ("pre", "glorot", False), ("glorot", "he", True),
        ("he", "fixup", False), ("pre", "saxe", False), ("saxe", "lsuv", True),
        ("rum", "zero", False), ("glorot", "xavier", True), ("he", "heours", True),
    ]
    years = [1980, 1990, 2000, 2005, 2010, 2015, 2020, 2025]
    draw(nodes, edges, lanes, "가중치 초기화 기법의 계보 (빨간 굵은 글씨 = 이 과제가 쓰거나 비교한 기법)",
         f"{FIG_DIR}/lineage_init.png", years, width=16, height=7, start=1980)


if __name__ == "__main__":
    autodiff_lineage()
    init_lineage()
