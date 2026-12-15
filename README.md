# A6-1 : AI의 속 엔진(두뇌)을 내 손으로 직접 만들어보기

> 분야: 딥러닝 · 학습시간: 80시간 · 필수
>
> 과제 명세 원문: [docs/A6-1.pdf](docs/A6-1.pdf) · 공부 순서와 개념 정리: [STUDY.md](STUDY.md)

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [실험 결과 요약](#실험-결과-요약)
- [모델 아키텍처](#모델-아키텍처)
- [설치 방법](#설치-방법)
- [실행 방법](#실행-방법)
- [모듈 구조](#모듈-구조)
- [사용 예시](#사용-예시)
- [핵심 동작 설명](#핵심-동작-설명) (각 절 끝에 원 논문 발췌)
  - [자동 미분과 딥러닝 프레임워크 계보](#자동-미분과-딥러닝-프레임워크-계보-이-과제의-방법은-어디쯤인가)
  - [초기화 기법 계보](#초기화-기법-계보-이-과제의-방법은-어디쯤인가)
- [실제 프레임워크(PyTorch)와 비교](#실제-프레임워크pytorch와-비교)
- [요구 사항별 위치](#요구-사항별-위치)
- [할 일](#할-일)
- [보너스 과제](#보너스-과제) (Dropout·L2·활성화 함수의 원 논문 발췌 포함)
- [데이터셋](#데이터셋)
- [명세에서 확인할 점](#명세에서-확인할-점)
- [관련 논문](#관련-논문) (원 논문 목록과 발췌 위치, 원문을 확인하지 못한 문헌)
- [참고 자료](#참고-자료)

## 프로젝트 개요

PyTorch 같은 프레임워크 없이 **NumPy만으로 작은 딥러닝 프레임워크**를 만들었다. 핵심은 **자동 미분(AutoGrad)** 엔진이다.
- 계산을 하면서 "누가 누구로부터 어떻게 만들어졌는지"를 그래프로 기억해 둔다.
- `backward()`를 부르면 그 그래프를 거꾸로 따라가며 연쇄 법칙으로 모든 값의 기울기를 구한다.

명세의 학습 흐름 「구현 → 검증 → 실험」을 그대로 따랐다.

| 단계 | 한 일 | 결과물 |
|---|---|---|
| **구현** | Tensor와 AutoGrad 엔진, 레이어 8종, 초기화 4종, 손실 4종, 옵티마이저 2종, MNIST 로더 | [`core/`](src/core/), [`nn/`](src/nn/), [`optim/`](src/optim/), [`data_utils/`](src/data_utils/) |
| **검증** | 모든 연산과 레이어의 역전파 기울기를 수치 미분과 비교 | [`gradient_check.py`](src/gradient_check.py), [검증 리포트](verification_report.md) |
| **실험** | XOR, MNIST로 정상 동작 확인. Zero / Random / He (+ Xavier) 초기화 비교 | [`train_xor.py`](src/train_xor.py), [`train_mnist.py`](src/train_mnist.py), [`experiment_init.py`](src/experiment_init.py), [실험 리포트](experiment_report.md) |

딥러닝 학습이 실패하는 원인은 대부분 눈에 보이지 않는 수식 오류나 초기 설정의 작은 차이에서 온다. 그래서 세 가지를 직접 확인했다.
1. 만든 엔진이 맞는지 기울기 검증으로 **증명**한다.
2. 잘못된 초기화가 학습을 어떻게 망가뜨리는지 **재현**한다.
3. 그 이유를 수식과 측정값으로 **설명**한다.

## 실험 결과 요약

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| Gradient Check (모든 레이어) | 상대 오차 1e-7 이하 | 43개 항목 모두 통과, 최대 **7.7e-11** ([로그](logs/gradient_check.log)) | ✅ |
| 수치 미분 ε | 1e-5 | `src/core/gradcheck.py`의 `EPS = 1e-5`, 중심차분 | ✅ |
| XOR (He Init) | 100 Epoch 내 Loss < 0.1 또는 정확도 95% 이상 | 100 epoch 뒤 loss **0.0298**, 정확도 **100%** (63 epoch에 0.1 아래, seed 0)<br>seed 20개 모두 통과 | ✅ |
| MNIST 분류 | 1 Epoch 정확도 80% 이상 | 테스트 정확도 **96.64%** (784 → 256 → 128 → 10, He, Adam, 17초) | ✅ |
| Zero Init 실패 재현 | 50 Epoch 후 Loss 감소 없음 | 50 epoch 0.6932, 100 epoch **0.6931** (ln 2 그대로, seed 20개 모두)<br>MNIST도 2.30 그대로 | ✅ |
| 초기화 비교 실험 | Zero/Random/He 3종, 그래프 `figures/` | Xavier까지 4종, 실험 4가지, 그래프 4장 ([실험 리포트](experiment_report.md)) | ✅ |
| (보너스) Dropout·L2 | 과적합 억제 확인 | Dropout이 테스트 정확도 +0.8%p, 과적합 차이 9.4 → 8.6%p | ✅ |
| (보너스) 추가 활성화 | Tanh, LeakyReLU, ELU와 역전파 | 구현과 기울기 검증 완료, MNIST에서 5종 비교 | ✅ |

**Gradient Check 통과 여부**: 모든 항목이 통과했다.
- 필수 레이어: Linear, ReLU, Sigmoid, Softmax
- 보너스 레이어: Tanh, LeakyReLU, ELU, Dropout
- 그 밖에: 사칙연산·행렬 곱·브로드캐스팅, 손실 함수 4종, 전체 MLP

일부러 틀린 미분을 넣으면 상대 오차가 0.45 수준으로 FAIL이 나서, 검사기가 실제로 버그를 잡는다는 것도 확인했다.

**초기화 실험 결론** ([실험 리포트](experiment_report.md))
- **Zero Init**: 은닉 뉴런이 모두 같은 값을 계산하고 같은 기울기를 받아 영원히 같은 뉴런으로 남는다(대칭성 문제). ReLU에서는 기울기 자체가 0이라 아무 가중치도 움직이지 않는다. XOR, MNIST 모두 loss가 처음 값(ln 2, ln 10)에 머물렀다.
- **Random Init (N(0, 1))**: 입력이 많은 층에서 출력이 폭주한다. MNIST(입력 784개)에서 첫 loss가 **1600**이었고, 1 epoch 뒤 정확도는 60.0%였다. 10층 신경망에서는 신호가 층마다 약 12배씩 커졌다.
- **He Init**: 분산 2/n_in이 "ReLU가 신호의 절반을 지우는 것"을 정확히 보충해, 10층을 지나도 신호 크기가 거의 일정했다(층마다 1.06배). MNIST에서 가장 빨리 수렴했다(SGD 1 epoch 93.9%).
- **XOR에서는 Random과 He가 비슷했다.** 입력이 2개라 He의 표준편차 √(2/2) = 1이 Random과 같기 때문이다. 초기화 크기의 효과는 층이 넓고 깊을수록 커진다.

![XOR 초기화 비교](figures/init_xor_loss.png)

## 모델 아키텍처

AlexNet 논문(Krizhevsky et al., 2012)의 구조 그림처럼, 층마다 출력을 상자로 그렸다. 상자 높이는 뉴런 수의 제곱근에 비례하고, 상자 사이의 선 묶음은 완전연결(앞 층의 모든 뉴런이 다음 층의 모든 뉴런과 연결)을 뜻한다. 아래 칸의 W는 가중치 행렬 크기, 괄호는 그 층의 파라미터 수(W + b)다. 층 이름은 Input, Flatten, 은닉층은 FC(Fully Connected, 완전연결층)에 번호를 붙여 FC1, FC2로, 출력층은 역할대로 Output으로 썼다. FC는 이 프레임워크의 `nn.Linear`, PyTorch의 `nn.Linear`, Keras의 `Dense`와 같은 층이고, 출력층도 계산은 FC와 같다(가중합 + 편향 뒤에 Softmax 또는 Sigmoid). 그림은 `uv run python src/draw_architecture.py`로 다시 만든다.

**MNIST 분류 모델** (`src/train_mnist.py`): 28 × 28 이미지를 784칸 한 줄로 편 뒤 256 → 128 → 10으로 줄인다. 마지막 10개는 Softmax를 거쳐 숫자 0\~9일 확률이 되고, 교차 엔트로피로 손실을 잰다. 파라미터는 235,146개이고, 그중 85%(200,960개)가 첫 층에 있다.

![MNIST 분류 모델 아키텍처](figures/arch_mnist.png)

**XOR 모델** (`src/train_xor.py`): 입력 2개 → 은닉 8개(ReLU) → 출력 1개(Sigmoid). 파라미터는 33개다.

![XOR 모델 아키텍처](figures/arch_xor.png)

**실험에 쓴 모델** (`src/experiment_init.py`, `src/experiment_bonus.py`): 초기화·활성화 비교는 784 → 256 → 256 → 10, Dropout·L2 비교는 과적합이 잘 나도록 더 넓은 784 → 512 → 512 → 10, 깊은 신호 실험은 은닉층 256개짜리 10층이다.

![실험에 쓴 모델 아키텍처](figures/arch_experiments.png)

## 설치 방법

Python 3.10 이상에서 동작한다. 의존성은 NumPy(구현)와 Matplotlib(그래프)뿐이다.

```bash
pip install -r requirements.txt
```

[uv](https://docs.astral.sh/uv/)를 쓰면 가상 환경 생성과 설치를 한 번에 한다.

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgl1`·`libglib2.0-0t64`는 OpenCV, `libgomp1`은 병렬 계산용이다. 선택 비교 `uv run --with torch ...`에는 `--index https://download.pytorch.org/whl/cpu`를 붙여야 GPU용 패키지를 받지 않는다.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgl1 libglib2.0-0t64 libgomp1
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env && uv sync --locked
```

**OrbStack으로 자동 시연 (Mac)**: [OrbStack](https://orbstack.dev/download)을 설치하고 앱을 한 번 실행해 두면, 이 폴더에서 아래 한 줄로 Ubuntu 24.04 LTS 머신 `codyssey`를 만들고(처음 한 번), 이 저장소를 머신 안 `~/codyssey/` 아래로 복사해 위의 설치와 시연을 차례로 한다. Mac 쪽 파일은 바꾸지 않고, 끝나면 머신 안 결과 폴더를 Finder로 연다(`~/OrbStack/codyssey/home/<사용자>/codyssey/codyssey_A6-1`). 이 저장소를 만든 Mac에서 설치를 뺀 시연 시간은 약 20초였다. `--full`은 나머지 실험까지 전체를 다시 만든다.

```bash
bash scripts/orbstack_demo.sh
```

시연 단계 ([scripts/orbstack_demo.sh](scripts/orbstack_demo.sh)):

1. 모든 레이어의 기울기 검증
2. XOR 학습 (He 초기화)
3. XOR 학습 실패 재현 (Zero 초기화)
4. MNIST 1 epoch 학습 (데이터 약 11.6MB 자동)

아래 명령은 uv 기준(`uv run python ...`)이다. pip으로 설치했다면 가상 환경을 켠 뒤 `uv run`을 빼고 `python ...`으로 실행한다.

## 실행 방법

명세의 흐름(구현 → 검증 → 실험) 순서대로 실행한다. 모든 스크립트는 저장소 맨 위 폴더에서 실행한다.

| 순서 | 명령 | 하는 일 | 시간 | 결과 |
|---|---|---|---|---|
| 1 | `uv run python src/gradient_check.py` | 모든 연산·레이어의 기울기 검증. 실패하면 종료 코드 1 | 1초 | `logs/gradient_check.log` |
| 2 | `uv run python src/train_xor.py` | He Init으로 XOR 학습 (100 epoch) | 1초 | `logs/train_xor_he.log` |
| 3 | `uv run python src/train_xor.py --init zero` | Zero Init 실패 재현 | 1초 | `logs/train_xor_zero.log` |
| 4 | `uv run python src/train_mnist.py` | MNIST 1 epoch 학습. 처음 실행하면 데이터(약 11.6MB)를 `data/mnist/`에 받는다 | 20초 | `logs/train_mnist.log` |
| 5 | `uv run python src/experiment_init.py` | 초기화 비교 실험 4가지 | 1분 | `logs/experiment_init.log`, `figures/init_*.png` |
| 6 | `uv run python src/experiment_bonus.py` | (보너스) Dropout·L2, 활성화 함수 비교 | 7\~8분 | `logs/experiment_bonus.log`, `figures/bonus_*.png` |
| 7 | `uv run python src/draw_architecture.py` | 모델 아키텍처 그림 3장 | 몇 초 | `figures/arch_*.png` |
| 8 | `uv run --with torch python src/compare_pytorch.py` | (선택) PyTorch와 같은 가중치로 값·속도 비교. PyTorch는 이때만 설치 | 1분 | `logs/compare_pytorch.log` |
| 9 | `uv run python src/draw_activations.py` | 활성화 함수 모양과 미분 그림 | 몇 초 | `figures/activations.png` |
| 10 | `uv run python src/experiment_regularization.py` | (보너스) 규제 7종 비교, 세기는 검증 데이터로 선택 | 15분 | `logs/experiment_regularization.log`, `figures/reg_*.png` |
| 11 | `uv run python src/draw_lineage.py` | 자동 미분·프레임워크 계보, 초기화 계보 그림 | 몇 초 | `figures/lineage_*.png` |

시간은 이 저장소의 로그를 만든 컴퓨터 기준이다(예: MNIST 1 epoch는 `logs/train_mnist.log`에 17.2초, 보너스의 정규화 실험 네 개만 합해 370초).

스크립트는 실행할 때마다 `logs/`의 해당 파일을 새로 쓴다. `train_mnist.py`를 기본값(He, Adam)이 아닌 옵션으로 돌리면 `logs/train_mnist_zero_adam.log`처럼 옵션 이름이 붙은 파일에 따로 쓰고, `train_xor.py`는 `--init`마다 파일이 나뉜다. 시연한 뒤 커밋된 로그로 되돌리려면 `git checkout logs/`를 실행한다.

**옵션 예시**

```bash
uv run python src/train_xor.py --init random --optimizer sgd --lr 0.5 --seed 3
```

```bash
uv run python src/train_mnist.py --epochs 3 --init xavier --optimizer sgd
```

`--help`로 모든 옵션을 볼 수 있다.

**재현 방법 (Seed)**
- 모든 난수는 `np.random.default_rng(seed)`로 만든 생성기 하나에서 나온다.
  - 가중치 초기화(`Linear(..., rng=rng)`)
  - 미니배치 섞기(`DataLoader(..., rng=rng)`)
  - Dropout 마스크
- 기본 seed는 0이고, `train_xor.py`, `train_mnist.py`는 `--seed`로 바꿀 수 있다.
- `experiment_init.py`의 XOR 실험은 seed 0\~19, 나머지 실험은 seed 0으로 고정되어 있다.
- 같은 명령을 다시 실행하면 로그의 숫자가 그대로 나온다. 실행 시간(초)만 컴퓨터에 따라 다르다.

## 모듈 구조

```
codyssey_A6-1/
├── src/                        # 코드는 모두 여기
│   ├── core/                   # 1층: Tensor와 자동 미분 (NumPy만 사용)
│   │   ├── tensor.py           #   Tensor(data, grad, _backward), 사칙연산·행렬 곱·활성화 연산의 순전파/역전파
│   │   ├── autograd.py         #   backward(위상 정렬 + 연쇄 법칙), unbroadcast(브로드캐스팅 기울기 합치기), no_grad
│   │   └── gradcheck.py        #   수치 미분, 상대 오차, check_gradients
│   ├── nn/                     # 2층: 신경망 부품 (core 위에서 동작)
│   │   ├── module.py           #   Module(parameters, zero_grad, train/eval), Parameter
│   │   ├── layers.py           #   Linear, ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU, Dropout, Sequential, mlp()
│   │   ├── init.py             #   zero, random(N(0,1)), xavier, he 초기화
│   │   └── losses.py           #   MSE, BCE, BCE with logits, 교차 엔트로피
│   ├── optim/                  # 2층: 파라미터 갱신 (core만 사용)
│   │   └── optimizers.py       #   SGD(+momentum), Adam, AdamW, L2·L1·Max-norm 옵션
│   ├── data_utils/             # 데이터 준비 (NumPy + 표준 라이브러리)
│   │   ├── mnist.py            #   MNIST 내려받기(urllib) + IDX(UBYTE) 직접 파싱(gzip, np.frombuffer)
│   │   ├── loader.py           #   미니배치 DataLoader (섞기, 자르기)
│   │   └── toy.py              #   XOR, 반달(make_moons)
│   ├── gradient_check.py       # 3층: 검증 스크립트
│   ├── train_xor.py            # 3층: XOR 학습 검증
│   ├── train_mnist.py          # 3층: MNIST 학습 검증
│   ├── experiment_init.py      # 3층: 초기화 비교 실험
│   ├── experiment_bonus.py     # 3층: 보너스 실험 (정규화, 활성화)
│   ├── experiment_regularization.py  # 3층: 규제 종류별 비교 (L2, L1, AdamW, Max-norm, Dropout)
│   ├── draw_architecture.py    # 모델 아키텍처 그림 (figures/arch_*.png)
│   ├── draw_activations.py     # 활성화 함수 모양·미분 그림 (figures/activations.png)
│   ├── draw_lineage.py         # 계보 그림 2장 (figures/lineage_*.png)
│   ├── compare_pytorch.py      # PyTorch와 같은 가중치로 비교 (PyTorch는 비교 때만 설치)
│   └── utils.py                # 로그 저장 도우미
├── verification_report.md      # 검증 리포트
├── experiment_report.md        # 실험 리포트
├── figures/                    # 모델 구조 그림, 초기화·보너스 실험 그래프, 계보 그림
├── logs/                       # 각 스크립트의 실행 로그
├── data/                       # 내려받은 MNIST (git에서 제외)
├── docs/                       # 과제 명세, 데이터셋 조사
├── STUDY.md                    # 공부 순서와 개념·공식 정리
├── requirements.txt, pyproject.toml, uv.lock
└── README.md
```

**의존 관계**: 화살표는 "가져다 쓴다"는 뜻이다. 아래층은 위층을 모른다.

```
   gradient_check.py   train_xor.py   train_mnist.py   experiment_*.py      (3층: 스크립트)
          │                 │               │                 │
          └────────┬────────┴───────┬───────┴────────┬────────┘
                   ▼                ▼                ▼
                  nn              optim          data_utils               (2층: 부품)
          (레이어, 초기화, 손실)  (SGD, Adam)    (MNIST, XOR, DataLoader)
                   │                │                │
                   └───────┬────────┘                │
                           ▼                         ▼
                          core                     NumPy                 (1층: 엔진)
               (Tensor, backward, gradcheck)
```

- **core**는 NumPy만 쓴다. 신경망이 무엇인지 모르고, "값과 기울기를 가진 배열"과 "그래프를 거꾸로 따라가는 법"만 안다.
- **nn**은 core의 Tensor 연산을 조합해 레이어를 만든다. 레이어 자체에는 역전파 코드가 없다. 순전파를 Tensor 연산으로 쓰면 역전파는 core가 자동으로 해 준다.
- **optim**은 core의 Tensor만 안다. 각 파라미터의 `grad`를 읽어 `data`를 고친다. nn과는 서로 모른다. 그래서 어떤 모델에든 같은 옵티마이저를 쓸 수 있다.
- **data_utils**는 Tensor와 상관없이 NumPy 배열만 만든다. 학습 스크립트가 배열을 `Tensor(...)`로 감싸 모델에 넣는다.

## 사용 예시

아래 코드는 `src/` 폴더 안에서 실행한다(`cd src` 후 `uv run python`). 실행 스크립트들도 `src/`에 있어서 같은 방식으로 `core`, `nn`, `optim`을 불러온다.

**1. Tensor 생성 → 연산 → backward**

```python
from core import Tensor

x = Tensor([[1.0, 2.0]], requires_grad=True)       # 입력 (1, 2)
W = Tensor([[0.5], [-1.0]], requires_grad=True)    # 가중치 (2, 1)
b = Tensor([0.1], requires_grad=True)              # 편향 (1,)

z = x @ W + b               # 1×0.5 + 2×(−1) + 0.1 = −1.4   ← 계산하면서 그래프가 만들어진다
y = z.sigmoid()             # σ(−1.4) = 0.1978
loss = ((y - 1.0) ** 2).mean()   # (0.1978 − 1)² = 0.6435
loss.backward()             # 연쇄 법칙으로 모든 기울기 계산

print(W.grad)   # [[-0.2546], [-0.5092]]   = xᵀ × ∂L/∂z
print(b.grad)   # [-0.2546]                 = ∂L/∂z
print(x.grad)   # [[-0.1273, 0.2546]]       = ∂L/∂z × Wᵀ
```

손으로 확인하면 다음과 같다.
- ∂L/∂y = 2(y − 1) = −1.6044
- ∂y/∂z = y(1 − y) = 0.1587
- 따라서 ∂L/∂z = −1.6044 × 0.1587 = −0.2546
- W의 기울기는 이 값에 x = (1, 2)를 곱한 (−0.2546, −0.5092)다.

**2. 레이어와 옵티마이저로 학습하기 (XOR)**

```python
import numpy as np
import nn, optim
from core import Tensor
from data_utils import make_xor

rng = np.random.default_rng(0)                      # 재현성: 모든 난수를 이 생성기에서
X, y = make_xor()
model = nn.Sequential(nn.Linear(2, 8, init="he", rng=rng), nn.ReLU(),
                      nn.Linear(8, 1, init="he", rng=rng))
opt = optim.Adam(model.parameters(), lr=0.05)

for epoch in range(100):
    opt.zero_grad()                                  # ① 지난 기울기 지우기
    loss = nn.binary_cross_entropy_with_logits(model(Tensor(X)), y)   # ② 순전파
    loss.backward()                                  # ③ 역전파
    opt.step()                                       # ④ 갱신

print(model(Tensor(X)).sigmoid().data.ravel())       # [0.02  0.909 0.998 0.002] ≈ 정답 [0 1 1 0]
```

**3. 기울기 직접 검증하기**

```python
from core import check_gradients

rng = np.random.default_rng(0)
layer = nn.Linear(5, 4, rng=rng)
x = Tensor(rng.normal(size=(6, 5)))
result = check_gradients(lambda: (layer(x) ** 2).sum(), {"W": layer.W, "b": layer.b})
print({k: f"{v[0]:.1e}" for k, v in result.items()})   # {'W': '9.7e-12', 'b': '2.0e-11'}  ← 상대 오차
```

## 핵심 동작 설명

과제 목표에 나온 개념과 구현의 핵심을 코드 위치와 함께 정리했다. 더 자세한 공부 순서와 공식은 [STUDY.md](STUDY.md)에 있다. 각 절 끝의 "원 논문에서" 단락은 그 방법이 처음 나온 논문의 문장을 그대로 옮기고, 이 과제 코드·결과와 연결한 것이다. 인용을 어떻게 확인했는지는 [관련 논문](#관련-논문)에 있다.

### Tensor의 구조와 backward

`src/core/tensor.py`의 Tensor는 다음을 들고 다닌다.

| 속성 | 뜻 | 예 (`z = x @ W + b`의 z) |
|---|---|---|
| `data` | 실제 값 (NumPy 배열) | `[[-1.4]]` |
| `grad` | 최종 손실에 대한 이 값의 기울기. 처음에는 0 | backward 후 `[[-0.2546]]` |
| `_backward` | "내 기울기를 받아 나를 만든 입력들의 기울기에 더하는" 함수 | `+`가 만든 함수: 받은 기울기를 두 입력에 그대로 더한다 |
| `_prev` | 나를 만든 입력 Tensor들 (그래프의 화살표) | `(x @ W의 결과, b)` |

**그래프는 계산하면서 만들어진다(동적 계산 그래프).**
- `a + b`를 계산하면 `__add__`가 결과 Tensor를 만들면서 `_prev = (a, b)`와 덧셈의 미분 규칙을 담은 `_backward`를 달아 둔다.
- 그래서 if문이나 반복문으로 계산 순서가 바뀌어도 그때그때 맞는 그래프가 생긴다.

**`backward()`가 하는 일** (`src/core/autograd.py`)
1. 손실에서 시작해 연결된 모든 노드를 **위상 정렬**한다. 한 노드는 그 노드를 쓰는 노드보다 앞에 온다. 재귀 대신 스택을 써서 깊은 그래프에서도 재귀 한도에 걸리지 않는다.
2. 손실의 기울기를 1(∂L/∂L)로 둔다.
3. 출력에 가까운 노드부터 차례로 `_backward()`를 부른다. 각 노드는 자기 `grad`가 다 모인 뒤에 불리므로, 입력들에 넘기는 기울기가 완성된 값이다.

#### 원 논문에서: 계산 그래프와 자동 미분

**이 방법은 어디서 왔나** (원 논문에서: Baydin 외 2018, Paszke 외 2019)

**A. G. Baydin, B. A. Pearlmutter, A. A. Radul, J. M. Siskind, "Automatic Differentiation in Machine Learning: a Survey," JMLR 18(153), 2018.** (확인한 사본: [arXiv 1502.05767 v4](https://arxiv.org/abs/1502.05767))

> "numerical differentiation is simple to implement but can be highly inaccurate due to round-off and truncation errors" (p.2, 1절)

> "the backpropagation algorithm is only a special case of AD" (p.17, 4.2절)

→ 미분을 컴퓨터로 구하는 방법은 세 가지다. 수치 미분은 쉽지만 부정확하고 느리며, 기호 미분은 식이 부풀어 오른다. 자동 미분(AD)은 연산 하나하나의 국소 미분을 연쇄 법칙으로 이어 붙여 정확한 값을 얻는다. 신경망의 역전파는 그중 "역방향 모드"를 손실 함수에 쓴 것이다. 이 과제의 `backward()`가 바로 역방향 모드 자동 미분이고, 수치 미분은 정답지(기울기 검증)로만 쓴다([수치 미분을 검증에만 쓰는 이유](#수치-미분을-검증에만-쓰는-이유)).

> "the terms define-by-run and dynamic computational graph refer to the general-purpose AD capability available in newer PyTorch-like systems where a model is a regular program in the host programming language" (p.18, 4.2절)

→ 이 과제의 엔진은 이 뜻의 **동적 그래프(define-by-run)**다. 그래프를 미리 정의하지 않고, `x * y + x`를 계산하는 순간 노드가 생긴다.

**A. Paszke 외, "PyTorch: An Imperative Style, High-Performance Deep Learning Library," NeurIPS 2019.** (확인한 사본: [arXiv 1912.01703](https://arxiv.org/abs/1912.01703))

> "PyTorch uses the operator overloading approach, which builds up a representation of the computed function every time it is executed." (p.5, 4.3절)

→ 이 과제의 `Tensor`도 `__add__`, `__mul__`, `__matmul__`을 다시 정의(연산자 오버로딩)해서, 계산할 때마다 부모 노드와 `_backward`를 기록한다. 그래서 같은 가중치와 입력이면 PyTorch와 기울기가 1e-17 수준까지 같았다([실제 프레임워크와 비교](#실제-프레임워크pytorch와-비교)).

Chainer(Tokui 외 2015)의 같은 생각과, 이 방식이 수치 미분·기호 미분·정적 그래프와 어떻게 다른지는 아래 [자동 미분과 딥러닝 프레임워크 계보](#자동-미분과-딥러닝-프레임워크-계보-이-과제의-방법은-어디쯤인가)에 정리했다.

### 연쇄 법칙이 코드에서 구현되는 방식

연쇄 법칙 ∂L/∂x = ∂L/∂y × ∂y/∂x를 코드로 쓰면, 각 연산의 `_backward`가 **"받은 기울기 × 자기 국소 미분"을 입력의 grad에 더하는 것**이다.

```python
def sigmoid(self):
    s = 1 / (1 + np.exp(-self.data))
    def _bw(out):                               # out.grad = ∂L/∂y (위에서 받은 기울기)
        self.grad += out.grad * s * (1 - s)     # ∂L/∂x = ∂L/∂y × σ(1 − σ)
    return self._make(s, (self,), "sigmoid", _bw)
```

(실제 코드는 큰 음수에서 exp가 넘치지 않도록 부호에 따라 두 식으로 나눠 계산한다.)

`backward`가 노드를 하나 지날 때마다 국소 미분이 하나씩 곱해진다. 따라서 손실에서 x까지 가는 경로의 국소 미분이 모두 곱해진 값이 x.grad에 쌓인다.

한 값이 여러 곳에 쓰이면(예: `A * A + A`) 경로마다의 기울기를 **더해야** 한다(다변수 연쇄 법칙). 그래서 `=`가 아니라 `+=`를 쓴다.

#### 원 논문에서: 역전파

**이 방법은 어디서 왔나** (원 논문에서: Rumelhart, Hinton, Williams 1986)

**D. E. Rumelhart, G. E. Hinton, R. J. Williams, "Learning representations by back-propagating errors," Nature 323, pp. 533–536, 1986.** (확인한 사본: [Hinton 교수 홈페이지의 스캔본](https://www.cs.utoronto.ca/~hinton/absps/naturebp.pdf). 텍스트 층이 없어 쪽 그림을 읽었다)

> "We describe a new learning procedure, back-propagation, for networks of neurone-like units." (p.533, 초록)

> "We can then apply the chain rule to compute ∂E/∂x_j" (p.534)

→ 출력의 오차에서 시작해 연쇄 법칙으로 한 층씩 거꾸로 기울기를 구한다. 이 과제의 `_backward` 함수들이 하는 일이 정확히 이것이다. 같은 쪽의 식 (6) ∂E/∂w = ∂E/∂x · y가 `Linear` 층에서 "가중치 기울기 = 입력ᵀ × 출력 기울기"가 되는 이유다.

**숫자로 확인**: [사용 예시 1](#사용-예시)에서 ∂L/∂z = −0.2546이었고, 이 값이 식 (6)의 ∂E/∂x에 해당한다. 입력 x = (1, 2)가 식 (6)의 y(앞 층의 출력)에 해당한다. 둘을 곱하면 −0.2546 × 1 = −0.2546, −0.2546 × 2 = −0.5092로, 코드가 출력한 `W.grad` = [[-0.2546], [-0.5092]]와 같다.

**역전파는 1986년에 처음 나온 생각이 아니다.** Baydin 외 2018(서지는 [위 계산 그래프 절](#원-논문에서-계산-그래프와-자동-미분))의 역사 절은 이렇게 정리한다.

> "Prior to Werbos, the work by Linnainmaa (1970, 1976) is often cited as the first published description of the reverse mode." (p.14, 3.3절)

> "Speelpenning (1980) subsequently introduced reverse mode AD as we know it, in the sense that he gave the first implementation that was actually automatic" (p.14, 3.3절)

→ 역방향 모드는 신경망보다 먼저, 계산 오차 분석과 제어 이론에서 나왔다. 같은 절은 신경망 쪽에서 이 방법이 여러 번 다시 발견되다가 Rumelhart 외 1986으로 널리 알려졌다고 정리한다. Linnainmaa(핀란드어 석사 논문), Werbos(박사 논문), Speelpenning, Wengert 1964의 원문은 구하지 못해 연도와 내용은 이 서베이로만 확인했다.

### 자동 미분과 딥러닝 프레임워크 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: "컴퓨터가 미분을 대신 구하게 하는 문제"를 예전에는 어떻게 풀었고, 이 과제가 만든 엔진(NumPy 동적 그래프 + 역방향 자동 미분)이 60년 흐름의 어디에 있는지.

![자동 미분과 딥러닝 프레임워크 계보](figures/lineage_autodiff.png)

*그림: 가로축은 발표 연도(2005년 이후는 1년을 3배 너비로 그림). 상자가 겹치지 않게 가로 위치를 몇 년씩 옮긴 것이 있으니, 정확한 연도는 상자 안 숫자를 본다. 수치 미분·기호 미분은 한 사람의 발명이 아니라서 연도를 적지 않았다. 빨간 테두리 + 굵은 글씨가 이 과제가 쓰는 기술이다. 실선 화살표는 앞 방법을 직접 고치거나 넓힌 관계, 점선은 아이디어를 물려받은 관계다. 대표 연결만 골랐다. 연도는 이 문서에 옮긴 원 논문 발췌와 Baydin 외 2018 서베이 3.3절로 확인했다. 그림은 `uv run python src/draw_lineage.py`로 다시 만든다.*

**갈래별로 무엇이 바뀌었나**

| 갈래 | 방법 | 미분을 어떻게 얻나 | 한계 | 이 과제와의 관계 |
|---|---|---|---|---|
| 수치 미분 | 정의 그대로 (f(x + h) − f(x − h)) / 2h | 함수를 두 번 계산해 기울기를 근사 | 파라미터 하나마다 순전파 2번. MNIST 모델(235,146개)이면 한 걸음에 47만 번. h가 크면 근사 오차, 작으면 반올림 오차 | **정답지로만 사용** (`gradcheck.py`, ε = 1e-5) |
| 기호 미분 | 수식 자체를 미분 규칙으로 바꿔 쓴다 | 정확한 식 | 식이 계속 부풀어 오르고(expression swell), if·for 같은 프로그램 흐름을 다루기 어렵다 | 쓰지 않음. Theano가 그래프 수준에서 이 방식을 썼다 |
| 자동 미분 (역방향 모드) | 연산마다 국소 미분만 알고, 계산 순서를 거꾸로 따라가며 연쇄 법칙으로 곱한다 | 정확한 값, 순전파 1번 + 역전파 1번 | 중간값을 모두 기억해야 해서 메모리를 쓴다 | **엔진의 핵심** (`backward()`, 위상 정렬) |
| 신경망 역전파 (1986) | 역방향 모드를 "손실 → 가중치"에 적용 | 층마다 ∂E/∂w = ∂E/∂x · y | 층별 공식을 손으로 유도해야 했다 | **학습에 사용** |
| 정적 그래프 (Theano, TensorFlow 1) | 그래프를 먼저 정의하고 컴파일한 뒤 데이터를 흘린다(define-and-run) | 그래프 전체를 보고 최적화 | 디버깅이 어렵고, 입력마다 구조가 바뀌는 모델을 쓰기 어렵다 | 쓰지 않음 |
| 동적 그래프 (Chainer, autograd, PyTorch) | 보통 Python 코드를 실행하면 그 순간 그래프가 생긴다(define-by-run) | 연산자 오버로딩으로 노드를 기록 | Python 오버헤드. PyTorch는 C++ 엔진과 GPU로 해결 | **이 과제와 같은 방식** |
| 추적 + 컴파일 (JAX, torch.compile) | 함수를 한 번 실행해 연산 목록을 뽑고(추적) XLA 같은 컴파일러로 합친다 | 동적 그래프의 편의 + 정적 그래프의 속도 | 순수 함수 제약, 컴파일 시간 | 쓰지 않음 (후속 방향) |

Chainer 논문(Tokui 외 2015, p.4)은 이 차이를 이렇게 정리했다.

> "the computational graph is implicitly memorized when the forward computation for the training data set takes place ... This new approach is called Define-by-Run." (Tokui 외 2015, p.4, 3절)

이 과제의 `Tensor._make`가 하는 일이 정확히 "순전파를 하면서 그래프를 기억하는" 것이다. 정적 그래프 쪽은 TensorFlow 백서(Abadi 외 2016, p.2, 2절)가 "A TensorFlow computation is described by a directed graph"라고 설명하듯, 그래프를 먼저 만든 뒤 실행한다.

**이 과제 결과와 연결** (숫자는 [`logs/compare_pytorch.log`](logs/compare_pytorch.log), [`logs/gradient_check.log`](logs/gradient_check.log)):

| 확인한 것 | 이 과제 숫자 | 뜻 |
|---|---|---|
| 역방향 자동 미분이 맞는가 | 수치 미분과 43개 항목 비교, 최대 상대 오차 7.7e-11 | 1970\~1986년에 나온 방법을 정확히 구현했다 |
| 동적 그래프 방식이 PyTorch와 같은가 | 같은 가중치·입력에서 기울기 차이 1.0e-17 \~ 4.9e-17 | 2015\~2017년의 define-by-run과 같은 계산 |
| 어디가 다른가 | MNIST 1 epoch 3.1초 vs PyTorch 2.1초(스레드 1개) | 원리는 같고, 차이는 C++·GPU·메모리 관리 같은 공학 |

이 과제는 계보에서 **동적 그래프(2015\~2017) 갈래의 가장 단순한 형태**에 있다. PyTorch 논문이 말한 "연산자 오버로딩으로 실행할 때마다 그래프를 만든다"를 NumPy 위에 그대로 만든 것이다. 정적 그래프의 컴파일 최적화, JAX의 추적 + 컴파일, GPU 실행은 하지 않는다.

**후속·현대 방법과 정직한 한계**

| 이 과제 엔진의 한계 | 이를 푸는 현대 방법 | 대표 도구 |
|---|---|---|
| 연산마다 새 NumPy 배열을 만들고 Python에서 하나씩 실행 | 연산을 합쳐 한 번에 실행하는 컴파일 | `torch.compile`, JAX `jit` (XLA) |
| CPU만 | GPU·TPU 실행 | PyTorch CUDA/MPS, JAX |
| 중간 노드까지 모든 `.grad`를 저장, 그래프를 지우지 않음 | 잎 노드만 기울기 저장, backward 뒤 그래프 해제, 필요한 곳만 다시 계산(체크포인팅) | PyTorch 기본 동작, `torch.utils.checkpoint` |
| 2차 미분(기울기의 기울기) 없음 | backward 자체를 다시 그래프로 기록 | PyTorch `create_graph=True`, JAX `grad(grad(f))` |

한계도 있다. 위 표의 현대 도구는 이 과제에서 직접 돌려 비교하지 않았다(PyTorch만 CPU에서 비교). 계보 그림의 연결선은 논문이 서로 인용하거나 같은 저자가 이어서 만든 관계 가운데 대표적인 것만 골랐고, 모든 영향 관계를 그린 것은 아니다.

### 브로드캐스팅된 차원의 기울기 처리

`x @ W + b`에서 x @ W는 (N, 4), b는 (4,)이다. 순전파에서 b는 N개 행에 **복사되어** 더해진다. 복사된 N개가 모두 손실에 영향을 주었으므로, 역전파에서는 N개 행의 기울기를 **합쳐야** b의 기울기가 된다.

`src/core/autograd.py`의 `unbroadcast(grad, shape)`가 이 일을 한다.

| 경우 | 순전파 | 역전파에서 할 일 | 예 |
|---|---|---|---|
| 앞에 축이 새로 붙음 | (4,) → (N, 4) | 새 축(0번)으로 합친다 | `grad.sum(axis=0)` → (4,) |
| 크기 1인 축이 늘어남 | (N, 1) → (N, 4) | 그 축으로 합치되 크기 1은 유지 | `grad.sum(axis=1, keepdims=True)` → (N, 1) |

모든 이항 연산(+, −, ×, ÷)이 입력에 기울기를 넘기기 전에 `unbroadcast`를 거친다.

이 처리를 빠뜨리면 기울기 모양이 (N, 4)가 되어 (4,)짜리 b에 더할 수 없거나, 첫 행만 더하는 버그가 생긴다. 검증 리포트의 대조 실험에서 이 버그를 일부러 넣었더니 상대 오차 0.47로 잡혔다.

### zero_grad가 왜 필요하고 언제 하나

`backward`는 기울기를 덮어쓰지 않고 **더한다**(`+=`). 한 값이 여러 경로로 쓰일 때 경로별 기울기를 합해야 하기 때문이다. 그래서 다음 걸음에서 지우지 않으면 지난 걸음의 기울기가 그대로 남아 섞인다. 예를 들어 같은 배치로 두 번 backward하면 기울기가 2배가 된다.

학습 루프의 순서는 다음과 같다.

```
opt.zero_grad()  →  loss = 손실(model(x), y)  →  loss.backward()  →  opt.step()
```

**새 backward를 하기 전에** 지우는 것이 핵심이다. 걸음 맨 앞(위 순서)이나 `step()` 바로 뒤에 해도 된다.

일부러 지우지 않고 몇 번 쌓은 뒤 한 번에 `step()`하면 큰 배치를 흉내 낼 수도 있다(gradient accumulation). 기울기를 더하는 설계라서 가능한 기법이다.

### 수치 미분을 검증에만 쓰는 이유

- 수치 미분은 파라미터 하나마다 순전파 2번이 필요하다. MNIST 모델(235,146개)이면 한 걸음에 47만 번이다.
- 역전파는 순전파 1번 + 역전파 1번이다.
- 그래서 학습에는 역전파를 쓰고, 수치 미분은 공식이 맞는지 **작은 입력으로 한 번** 확인하는 정답지로만 쓴다.
- 검증 코드(`gradient_check.py`)를 학습 루프와 분리해 두면, 새 연산을 추가할 때마다 독립적으로 돌려 볼 수 있다. 학습이 이상할 때는 "엔진 문제인지, 학습 설정 문제인지"를 먼저 가를 수 있다.

자세한 내용은 [검증 리포트](verification_report.md)에 있다.

**숫자로 보는 중심 차분**: f(x) = x³, x = 2에서 진짜 기울기는 3 × 2² = 12다. ε = 1e-5로 한쪽만 보는 앞쪽 차분 (f(2 + ε) − f(2)) / ε를 계산하면 12.00006(오차 6.0e-5)이고, 양쪽을 보는 중심 차분 (f(2 + ε) − f(2 − ε)) / 2ε는 12.0000000002(오차 2.1e-10)다. 같은 ε인데 중심 차분의 오차가 약 28만 배 작다. 그래서 검증에는 중심 차분을 쓴다(값은 `uv run python`으로 직접 계산했다).

#### 원 논문에서: 기울기 검증

**이 방법은 어디서 왔나** (원 논문에서: CS231n 강의 노트, Baydin 외 2018)

**CS231n, "Neural Networks Part 3: Gradient checks."** ([강의 노트](https://cs231n.github.io/neural-networks-3/#gradcheck))

> "it is much better to use the centered difference formula" (Gradient checks 절)

> "1e-7 and less you should be happy." (Gradient checks 절)

→ 이 과제의 `EPS = 1e-5`, 중심 차분, 상대 오차 기준 1e-7이 이 관례와 같다. 결과는 43개 항목 최대 7.7e-11로 기준보다 1,000배 이상 작았다([검증 리포트](verification_report.md)). Baydin 외 2018(p.6, 2.1절)은 중심 차분이 오차를 h의 1차에서 2차로 줄이지만, h를 너무 작게 하면 반올림 오차가 커진다고 설명한다. 그래서 ε를 무작정 작게 하지 않고 1e-5 근처를 쓴다.

수치 미분이 반올림·절단 오차 때문에 부정확할 수 있다는 Baydin 외 2018의 문장은 [계산 그래프 절](#원-논문에서-계산-그래프와-자동-미분)에 옮겼다.

### SGD와 Momentum

`src/optim/optimizers.py`의 `SGD.step()`은 가장 단순한 갱신이다.

숫자로 먼저 보자. 가중치 w = 1.0, 기울기 g = 0.5, 학습률 η = 0.1이면 새 w는 1.0 − 0.1 × 0.5 = 0.95다. 기울기는 "손실이 커지는 쪽"을 가리키므로, 그 반대쪽으로 "기울기 × η"만큼 걷는다. 식으로는 θ ← θ − η·g다.

**Momentum**은 지금 기울기 하나 대신, 지난 기울기들을 모아 둔 v(속도)로 걷는다. 식은 v ← β·v + g, θ ← θ − η·v이고 β = 0.9를 흔히 쓴다(이 과제와 PyTorch가 같은 식이다. [비교 결과](#같은-입력으로-실제로-비교한-결과)).
- 기울기가 매번 1로 같으면 v는 1 → 1.9 → 2.71 → 3.439 → 4.0951로 커지고, 계속하면 1 / (1 − 0.9) = 10에 가까워진다. 꾸준한 방향으로는 보폭이 최대 10배까지 커진다.
- 기울기가 +1, −1로 번갈아 바뀌면 v는 1 → −0.1 → 0.91 → −0.181 → 0.8371 → −0.2466으로, 1보다 크게 흔들리지 않는다. 지그재그가 서로 상쇄된다.

(위 v 값은 v ← 0.9v + g를 `uv run python`으로 직접 계산한 것이다.)

#### 원 논문에서: Momentum

**이 방법은 어디서 왔나** (원 논문에서: Rumelhart, Hinton, Williams 1986. 원전으로 꼽히는 Polyak 1964는 원문 확인 못 함)

Rumelhart 외 1986의 식 (9) Δw(t) = −ε∂E/∂w(t) + αΔw(t−1)(p.535. 서지는 [역전파 절](#원-논문에서-역전파), 같은 쪽의 다른 문장은 [대칭 깨기 절](#원-논문에서-대칭-깨기))는 위 v 식과 같은 모양이다. ε가 학습률 η, α가 β이고, Δw = −η·v로 놓으면 v ← α·v + g가 된다. Momentum의 원전으로 꼽히는 Polyak 1964는 원문을 구하지 못해 Sutskever 외 2013의 설명으로만 확인했다([원문을 확인하지 못한 문헌](#원문을-확인하지-못한-문헌)).

### Adam = Momentum + RMSProp

`src/optim/optimizers.py`의 `Adam.step()`이 하는 계산이다.

```
m  = β₁·m + (1 − β₁)·g          # Momentum 부분: 기울기의 이동 평균 → "평균적으로 어느 쪽인가"(방향)
v  = β₂·v + (1 − β₂)·g²         # RMSProp 부분: 기울기 제곱의 이동 평균 → "이 방향의 기울기가 평소 얼마나 큰가"(크기)
m̂  = m / (1 − β₁ᵗ)              # 0에서 시작한 m, v가 처음 몇 걸음 작게 치우친 것을 보정
v̂  = v / (1 − β₂ᵗ)
θ  = θ − η · m̂ / (√v̂ + ε)       # 방향(m̂)을 크기(√v̂)로 나눠, 파라미터마다 보폭을 맞춘다
```

- **Momentum의 m**: 지그재그로 바뀌는 기울기는 서로 상쇄하고, 꾸준한 방향은 쌓는다.
- **RMSProp의 v**: 기울기가 큰 파라미터는 큰 수로 나눠 보폭을 줄이고, 작은 파라미터는 키운다.
- 마지막 줄에서 둘이 만난다. 첫 걸음에서는 m̂/√v̂ = g/|g| = ±1이라, 모든 파라미터가 정확히 η만큼 움직인다.

**첫 걸음을 숫자로**: 기울기 g = 0.02, β₁ = 0.9, β₂ = 0.999라 하자. m = 0.1 × 0.02 = 0.002로 진짜 기울기의 10분의 1밖에 안 된다(0에서 시작했기 때문). 보정하면 m̂ = 0.002 / (1 − 0.9) = 0.02로 되돌아온다. 같은 방식으로 v = 0.001 × 0.0004 = 0.0000004, v̂ = 0.0004, √v̂ = 0.02다. 그래서 m̂ / √v̂ = 0.02 / 0.02 = 1이고, 파라미터는 정확히 학습률 η만큼 움직인다. 보정하지 않으면 √v = 0.00063이라 m / √v = 0.002 / 0.00063 ≈ 3.16이 되어, 첫 걸음이 의도보다 약 3배 커진다(두 이동 평균이 0에서 출발해 서로 다른 비율로 작게 치우쳤기 때문. 값은 `uv run python`으로 계산).

#### 원 논문에서: Adam

**이 방법은 어디서 왔나** (원 논문에서: Kingma & Ba 2015)

**D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," ICLR 2015.** (확인한 사본: [arXiv 1412.6980](https://arxiv.org/abs/1412.6980))

> "Our method is designed to combine the advantages of two recently popular methods: AdaGrad (Duchi et al., 2011), which works well with sparse gradients, and RMSProp (Tieleman & Hinton, 2012)" (p.1, 초록 뒤 1절)

> "Good default settings for the tested machine learning problems are α = 0.001, β1 = 0.9, β2 = 0.999 and ϵ = 10−8." (p.2, Algorithm 1)

→ 이 과제 `Adam`의 기본값(lr 0.001, betas (0.9, 0.999), eps 1e-8)이 이 문장과 같고, 갱신 다섯 줄도 Algorithm 1과 같은 순서다([Adam = Momentum + RMSProp](#adam--momentum--rmsprop)).

### He Initialization이 ReLU에 맞는 이유

숫자로 먼저 보자. 각 초기화가 고르는 가중치 표준편차는 다음과 같다(입력 n_in, 출력 n_out. 값은 `uv run python`으로 계산).

| 초기화 | 표준편차 식 | 256 → 256 층 | 784 → 256 층 |
|---|---|---|---|
| Random (이 과제) | 1 | 1 | 1 |
| LeCun 외 1998 | 1/√n_in | 0.0625 | 0.0357 |
| Xavier | √(2/(n_in + n_out)) | 0.0625 | 0.0439 |
| He | √(2/n_in) | 0.0884 | 0.0505 |

Random은 256 → 256 층에서 He보다 약 11배 크다. 입력 256개를 더할 때 하나하나가 이렇게 크면 합이 폭주한다. 그 이유를 식으로 보면 다음과 같다.

층 출력 z = Σ wᵢaᵢ의 분산은 n_in · Var(w) · E[a²]이다. ReLU는 절반을 0으로 만들어 E[a²]를 이전 분산의 절반으로 줄인다. 그래서 층마다 신호 크기가 **½ · n_in · Var(w)** 배가 된다.

He는 이 값이 1이 되도록 **Var(w) = 2/n_in**을 고른 것이다. 분자 2가 "ReLU가 지운 절반을 2배로 보충한다"는 뜻이다.

10층 실험에서 측정한 층마다 배율(표준편차 기준)은 이론과 거의 같았다.

| 초기화 | 이론 배율 | 측정 배율 | 결과 |
|---|---|---|---|
| Random (Var 1) | √128 = 11.3 | 약 12 | 폭주 |
| Xavier | √0.5 = 0.71 | 약 0.75 | 소실 |
| He | 1 | 1.06 | 유지 |

유도 과정과 그래프는 [실험 리포트 D](experiment_report.md#d-깊은-신경망-소실과-폭주)에 있다.

#### 원 논문에서: 가중치 초기화

**이 방법은 어디서 왔나** (원 논문에서: LeCun 외 1998, Glorot & Bengio 2010, He 외 2015)

**Y. LeCun, L. Bottou, G. B. Orr, K.-R. Müller, "Efficient BackProp," in *Neural Networks: Tricks of the Trade*, Springer, 1998.** (확인한 사본: [LeCun 홈페이지 PDF](http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf))

> "weights should be randomly drawn from a distribution (e.g. uniform) with mean zero and standard deviation σw = m^(−1/2) where m is the fan-in" (PDF p.13, 4.6절)

→ "입력이 m개면 가중치 표준편차를 1/√m로" 하라는 규칙이다. 입력 256개면 1/16 = 0.0625. 이 과제의 Random Init(표준편차 1)은 이 규칙보다 16배 크고, 그래서 MNIST 첫 배치 loss가 1600까지 튀었다([실험 리포트 C](experiment_report.md#c-mnist-층이-넓으면-초기화-크기가-중요해진다)).

**X. Glorot, Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," AISTATS 2010, pp. 249–256.** (확인한 사본: [PMLR](https://proceedings.mlr.press/v9/glorot10a.html))

> "As a compromise between these two constraints, we might want to have ∀i, Var[W^i] = 2/(n_i + n_(i+1))" (p.253, 식 12)

→ 순전파 신호를 지키려면 Var = 1/n_in, 역전파 기울기를 지키려면 Var = 1/n_out이 필요하다. 둘 다 맞출 수는 없어서 평균을 낸 것이 Xavier다. 논문은 이 분산을 균등분포 U[−√6/√(n_in + n_out), +√6/√(n_in + n_out)](식 16)로 구현했다. 이 과제의 `xavier_normal`은 같은 분산을 정규분포로 뽑는다.

> "The standard initialization that we have used (eq.1) gives rise to variance with the following property: nVar[W] = 1/3" (p.253)

→ 당시 "표준" 초기화 U[−1/√n, 1/√n]은 분산이 1/(3n)이라, 층을 지날 때마다 신호가 줄어든다. 지금 PyTorch `nn.Linear`의 기본 초기화가 바로 이 U(−1/√n_in, 1/√n_in)이다([비교 표](#무엇이-같고-무엇이-다른가)).

**K. He, X. Zhang, S. Ren, J. Sun, "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification," ICCV 2015.** (확인한 사본: [arXiv 1502.01852](https://arxiv.org/abs/1502.01852))

> "Its derivation is based on the assumption that the activations are linear. This assumption is invalid for ReLU and PReLU." (p.3, 2.2절)

> "This leads to a zero-mean Gaussian distribution whose standard deviation (std) is √(2/n_l). This is our way of initialization. We also initialize b = 0." (p.4, 식 10 아래)

→ Xavier는 활성화가 직선(선형)이라고 가정했는데 ReLU는 음수를 0으로 지우므로 맞지 않는다. 지워진 절반을 보충하려고 분산을 2배(2/n_in)로 한 것이 He다. 이 과제 `he_normal`은 이 식 그대로이고 편향도 0으로 둔다.

> "When there are L layers, the std will be 1/√(2^L) of our derived std." (p.5)

→ Xavier로 ReLU 층 L개를 쌓으면 신호가 (1/√2)^L배로 준다는 예측이다. 이 과제 실험 D(784 → 256 × 10층)에서 10층 활성값 표준편차가 He 0.454, Xavier 0.0174로 약 26배 차이 났다. 예측 √(2¹⁰) = 32배와 같은 크기다(첫 층은 784 → 256이라 식이 조금 다르다).

### Zero Init의 대칭성 문제

모든 가중치가 0이면 은닉 뉴런 8개가 모두 같은 입력(0)을 받아 같은 값을 낸다. 역전파에서도 같은 기울기를 받아 똑같이 바뀐다.
- 몇 걸음이 지나도 8개는 서로 복사본이고, 뉴런이 1개인 것과 같아서 XOR을 풀 수 없다.
- ReLU면 더 심하다. 출력이 0이라 모든 가중치의 기울기가 0이고, 아무것도 움직이지 않는다.

He 같은 무작위 초기화는 뉴런마다 다른 값에서 시작해 이 대칭을 깬다.

`uv run python src/train_xor.py --init zero`로 직접 확인할 수 있다. 실행하면 100 epoch 동안 loss가 0.6931에서 +3.2e-9만큼만 변하고, 첫 층 가중치가 끝까지 모두 0으로 남는다.

#### 원 논문에서: 대칭 깨기

**이 방법은 어디서 왔나** (원 논문에서: Rumelhart, Hinton, Williams 1986. 서지는 [역전파 절](#원-논문에서-역전파))

> "To break symmetry we start with small random weights." (p.535)

→ 이 과제 Zero Init 실험의 결론과 같다. 같은 쪽의 식 (9) Δw(t) = −ε∂E/∂w(t) + αΔw(t−1)는 지금의 Momentum이고, 그림 4 설명에는 가중치를 매번 0.2%씩 줄이는 "weight-decay"도 나온다. 1986년 논문 하나에 역전파, 무작위 초기화, Momentum, weight decay가 모두 들어 있다.

### 초기화 기법 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: "가중치를 처음에 어떤 값으로 둘까"라는 문제를 예전에는 어떻게 풀었고, 이 과제가 비교한 Zero / Random / Xavier / He가 그 흐름의 어디에 있는지.

![가중치 초기화 기법 계보](figures/lineage_init.png)

*그림: 위 네 줄은 발표 연도 순서(2005년 이후는 1년을 3배 너비로 그림), 맨 아래 줄은 이 과제가 비교한 4종이다(가로 위치는 연결선을 보이려고 둔 것이고 연도와 상관없다). 빨간 테두리 + 굵은 글씨가 이 과제가 쓰거나 비교한 기법이다. "2006\~ 비지도 층별 사전 학습"은 Glorot & Bengio 2010 초록과 Saxe 외 2014가 비교 대상으로 언급한 흐름이고, 그 원 논문은 확인하지 못했다. 그림은 `uv run python src/draw_lineage.py`로 다시 만든다.*

**갈래별로 무엇이 바뀌었나**

1. **대칭 깨기 (1986)**: Rumelhart 외 1986은 "작은 무작위 값"이면 충분하다고 했다(그림 1의 실험은 −0.3 \~ 0.3 균등분포). 얼마나 작아야 하는지는 정하지 않았다. 이 과제의 **Zero Init**은 이 조건을 어긴 경우라서, XOR loss가 0.6931에서 움직이지 않았다.
2. **입력 개수로 크기 맞추기 (1998)**: LeCun 외 1998은 표준편차를 1/√n_in으로 하라고 했다. 입력이 많으면 더해지는 값이 많으니 하나하나를 작게 하자는 생각이다. 이 과제의 **Random Init N(0, 1)**은 입력 수를 무시해서, 784 → 256 층에서 신호가 커지고 MNIST 첫 배치 loss가 1600까지 튀었다.
3. **층별 사전 학습 (2006\~)**: 깊은 신경망을 무작위 초기화로 학습하기 어려워서, 한 층씩 비지도로 먼저 학습한 값을 초깃값으로 썼다. Glorot & Bengio 2010의 동기가 "왜 그냥 무작위 초기화는 안 되나"였다.
4. **분산 유지 공식 (2010, 2015)**: Glorot & Bengio 2010은 순전파와 역전파 모두에서 분산이 1배로 유지되는 조건을 풀어 **Xavier**(Var = 2/(n_in + n_out))를 냈다. He 외 2015는 ReLU가 절반을 지운다는 점을 넣어 **He**(Var = 2/n_in)로 고쳤다. 이 과제의 기본값이다.
5. **다른 길 (2014\~2019)**: 크기만 맞추는 대신 직교 행렬로 시작하거나(Saxe 외 2014, LSUV 2016), 층마다 출력을 정규화해 초기화에 덜 민감하게 만들거나(Batch Normalization 2015), 잔차 연결 구조에 맞춰 크기를 다시 정했다(Fixup 2019).

**논문이 보고한 숫자** (원 논문의 표·본문에서 확인한 값)

| 논문 | 조건 | 결과 |
|---|---|---|
| Glorot & Bengio 2010, Table 1 (p.255) | MNIST, 은닉층 5개, Tanh | 표준 초기화 1.76% → Xavier 1.64% (테스트 오류). Sigmoid + 표준 초기화는 2.21% |
| He 외 2015, 2.2절 (p.5\~6) | ImageNet, ReLU 14층 모델 | Xavier 33.90 / 13.44, He 33.82 / 13.34 (top-1 / top-5 오류 %). "뚜렷한 우열 없음" |
| He 외 2015, 그림 3 (p.5) | ImageNet, ReLU 30층 모델 | He는 수렴, Xavier는 "completely stalls"(기울기가 사라져 학습이 멈춤) |
| Ioffe & Szegedy 2015 (BN), 초록 | ImageNet | "less careful about initialization": 정규화가 있으면 초기화에 덜 민감 |
| Zhang 외 2019 (Fixup), 초록 | 잔차 신경망 | 정규화 없이 10,000층까지 안정적으로 학습 |
| (참고) 이 과제 실험 C | MNIST 784 → 256 → 256 → 10, SGD 1 epoch | Zero 11.3%, Random 60.0%, Xavier 93.3%, He 93.9% (정확도) |
| (참고) 이 과제 실험 D | 784 → 256 × 10층, 학습 전 | 10층 활성값 표준편차 Random 2.73e+10, Xavier 0.0174, He 0.454 |

**이 과제 결과와 연결** ([`logs/experiment_init.log`](logs/experiment_init.log)):
- He 외 2015의 결론 "얕으면 Xavier와 He가 비슷하고, 깊으면 Xavier가 멈춘다"가 이 과제에서도 그대로 나왔다. 3층 MNIST에서는 Xavier 93.3%, He 93.9%로 비슷했고, 10층에서는 Xavier 신호가 층마다 약 0.75배로 줄어 10층에서 0.0174가 됐다(He는 0.454로 유지).
- Glorot & Bengio 2010의 Table 1에서 표준 초기화와 Xavier의 차이는 0.12%p(1.76 → 1.64%)로 작았다. 반면 이 과제의 Random N(0, 1)은 "표준" 초기화보다 훨씬 커서(분산 1 vs 1/(3n)) 차이가 33%p(60.0% vs 93.3%)로 컸다. 초기화 크기가 조금 틀리면 느려지고, 크게 틀리면 학습이 망가진다는 뜻이다.
- 이 과제는 계보에서 **2015년 He 초기화**까지를 직접 구현하고 그 앞 단계(Zero, Random, Xavier)와 비교한 위치다.

**후속·현대 방법과 정직한 한계**

| 이 과제 초기화의 한계 | 이를 푸는 현대 방법 | 대표 예 |
|---|---|---|
| He 공식은 학습 **시작** 때만 분산을 맞춘다. 학습 중 분포가 바뀌는 것은 막지 못한다 | 층마다 출력을 정규화 | Batch Normalization(2015), Transformer의 Layer Normalization |
| 공식이 "층이 일렬로 쌓인" 구조를 가정한다. 잔차 연결이 있으면 신호가 층마다 더해져 커진다 | 잔차 구조에 맞춘 크기 조정 | Fixup(2019) |
| 분포 가정(입력 독립, 평균 0)이 실제 데이터와 다를 수 있다 | 실제 데이터를 한 번 흘려 층마다 분산을 1로 맞춤 | LSUV(2016) |

한계도 있다. 이 과제에서 가장 깊은 모델은 실험 D의 선형 층 11개(784 → 256 × 10층 → 10)라, He 외 2015의 30층 "멈춤"이나 Fixup의 10,000층 같은 상황은 재현하지 않았다. Batch Normalization, LSUV, Fixup은 구현하거나 실험하지 않았고, 위 표의 효과는 논문이 보고한 것이다.

## 실제 프레임워크(PyTorch)와 비교

우리 프레임워크는 PyTorch와 **같은 방식**(연산할 때마다 그래프를 만들고, backward에서 연쇄 법칙으로 거꾸로 기울기를 더함)으로 동작한다. 그래서 같은 가중치와 같은 입력을 넣으면 숫자가 거의 똑같이 나온다. 다른 점은 "얼마나 많은 일을, 얼마나 빠르고 안전하게 하느냐"다.

### 같은 입력으로 실제로 비교한 결과

`src/compare_pytorch.py`가 우리 MNIST 모델(784 → 256 → 128 → 10)의 가중치를 그대로 PyTorch 모델에 복사한 뒤 같은 MNIST 64장을 넣어 비교한다. 결과: [logs/compare_pytorch.log](logs/compare_pytorch.log)

| 비교 | 결과 | 뜻 |
|---|---|---|
| 손실(loss) | 둘 다 2.272791848370, 차이 0 | 순전파 계산이 같다 |
| logits 최대 차이 | 1.0e-15 | 컴퓨터 반올림 수준 |
| 6개 파라미터 기울기 최대 차이 | 1.0e-17 \~ 4.9e-17 (기울기 크기는 1e-2 수준) | 역전파가 같다. 차이는 기울기 크기의 1조분의 1보다 작다 |
| SGD(momentum 0.9) 30걸음 뒤 파라미터 차이 | 2.5e-16 | 갱신 공식이 같다 (v ← 0.9v + g, θ ← θ − η·v) |
| Adam 30걸음 뒤 파라미터 차이 | 5.7e-15 | 갱신 공식이 같다 (치우침 보정, ε 위치까지) |
| AdamW(weight decay 0.1) 30걸음 뒤 파라미터 차이 | 5.6e-15 | 분리된 weight decay의 순서까지 같다 (편향은 둘 다 제외) |
| Adam + L2 1e-2, PyTorch 기본 설정 | 6.0e-03 | **다르다**: PyTorch는 편향에도 L2를 건다 |
| 같은 조건, PyTorch에서 편향만 L2 제외 | 5.8e-15 | 우리 방식(가중치 행렬에만 L2)과 같아진다 |
| MNIST 1 epoch 학습 시간 (CPU, float32) | 우리 3.1초, PyTorch 2.1초(스레드 1개) / 1.4초(8개) | 이 작은 MLP에서는 1.5\~2.3배 차이 |

속도 차이가 작은 이유: 이 모델은 시간의 대부분이 행렬 곱이고, 행렬 곱은 NumPy도 PyTorch도 같은 종류의 고속 라이브러리(BLAS)에 맡긴다. PyTorch가 크게 빨라지는 것은 GPU를 쓰거나, 합성곱처럼 연산이 많고 복잡한 모델일 때다. 실행 시간은 컴퓨터 상태에 따라 달라진다(`logs/train_mnist.log`의 17.2초는 평가와 기록을 포함하고 컴퓨터가 바쁠 때 잰 값이다).

실행 방법(비교에만 쓰므로 PyTorch는 의존성에 넣지 않았다):

```bash
uv run --with torch python src/compare_pytorch.py
```

Intel Mac은 최신 PyTorch 배포판이 없어서 Python 3.12 + PyTorch 2.2.2로 실행했다(명령은 `src/compare_pytorch.py` 맨 위에 있다).

### 무엇이 같고 무엇이 다른가

| 항목 | 우리 프레임워크 | PyTorch |
|---|---|---|
| 그래프 만들기 | 연산할 때마다 Python 객체(`Tensor`)로 노드를 만든다(동적 그래프) | 같은 방식(define-by-run). 노드는 C++ 객체(`grad_fn`) |
| backward 순서 | Python에서 스택으로 위상 정렬 후 거꾸로 `_backward` 호출 | C++ autograd 엔진이 같은 순서로 실행. 여러 장치(GPU 등)에서 병렬 |
| 기울기 저장 | 중간 노드까지 모든 Tensor에 `.grad`가 남는다 | 기본으로 잎 노드(파라미터)에만 남긴다. 중간값은 `retain_grad()`를 해야 남음 |
| backward 두 번 | 그래프가 남아 있어 다시 하면 기울기가 또 더해진다 | 기본으로 그래프를 지워 메모리를 아낀다. 두 번 하려면 `retain_graph=True` |
| 기울기 누적과 `zero_grad` | `+=`로 누적, `zero_grad()`가 0으로 채움 | 같은 누적. `zero_grad()`는 기본으로 `None`으로 지운다(메모리 절약) |
| 브로드캐스팅 역전파 | `unbroadcast`로 늘어난 축을 합친다 | 같은 원리(`sum_to_size`) |
| 기본 숫자 형식 | float64 (수치 미분 검증의 반올림 오차를 줄이려고) | float32 (빠르고 메모리가 반) |
| Linear 가중치 모양 | W (n_in, n_out), y = xW + b | weight (n_out, n_in), y = xWᵀ + b |
| Linear 기본 초기화 | He 정규분포 N(0, 2/n_in) | 균등분포 U(−1/√n_in, 1/√n_in) (`kaiming_uniform_(a=√5)`). He를 쓰려면 직접 지정 |
| 손실 함수 | `cross_entropy`가 log_softmax를 한 번에 계산 | 같은 방식(logits를 받아 log_softmax + NLL) |
| 옵티마이저 | SGD(momentum), Adam, AdamW | 같은 공식 + Nesterov, RMSprop, 학습률 스케줄러 등 |
| weight decay | 가중치 행렬(2차원)에만 | 기본은 모든 파라미터. 빼려면 param group을 나눈다 |
| 그 밖의 규제 | L1(`l1=`), Max-norm(`max_norm=`) 옵션 | L1·max-norm 옵션은 없다. 손실에 직접 더하거나 `torch.renorm`으로 직접 구현 |
| 기울기 검증 | `check_gradients`: 중심 차분, ε = 1e-5, 상대 오차 | `torch.autograd.gradcheck`: 같은 중심 차분(float64, eps 1e-6, atol 1e-5, rtol 1e-3) |
| 연산 수 | 사칙연산, 행렬 곱, 활성화, 합/평균, 인덱싱 등 수십 개 | 수천 개(합성곱, RNN, 어텐션 등), 2차 미분(`create_graph=True`) |
| 장치 | CPU(NumPy)만 | CPU, NVIDIA GPU(CUDA), Apple GPU(MPS) |
| 속도를 위한 장치 | 없음(연산마다 새 배열) | 연산 합치기(fusion), 제자리 연산, 컴파일(`torch.compile`), 메모리 재사용 |
| 저장·배포 | 없음 | `state_dict` 저장, TorchScript/ONNX 내보내기 |

정리하면, 이 과제의 프레임워크는 PyTorch의 **핵심 원리(동적 그래프 + 연쇄 법칙 + 기울기 누적)를 그대로** 갖고 있고, 실제로 숫자가 1e-15 수준까지 같다. PyTorch는 그 위에 **속도(C++, GPU), 메모리 관리(그래프 해제, 잎 노드만 기울기 저장), 많은 연산과 도구**를 더한 것이다.

## 요구 사항별 위치

과제 명세의 최종 결과물, 자가 체크리스트, 과제 목표를 기준으로 정리했다.

| 명세 요구 사항 | 확인할 곳 |
|---|---|
| 프레임워크 소스 코드 (tensor, autograd, layer, optimizer 모듈) | [`src/core/`](src/core/), [`src/nn/`](src/nn/), [`src/optim/`](src/optim/), [모듈 구조](#모듈-구조) |
| 검증 리포트: 수치 미분과 역전파 오차 검증 로그 | [verification_report.md](verification_report.md), [`logs/gradient_check.log`](logs/gradient_check.log) |
| 실험 리포트: 초기화(Zero, Random, He)별 Loss 비교 그래프와 분석 | [experiment_report.md](experiment_report.md), [`figures/init_xor_loss.png`](figures/init_xor_loss.png), [`figures/init_mnist_loss.png`](figures/init_mnist_loss.png) |
| README: 구조 설명, 설치·실행 방법, 모듈별 사용 예시 | [모듈 구조](#모듈-구조), [설치 방법](#설치-방법), [실행 방법](#실행-방법), [사용 예시](#사용-예시) |
| 학습 검증 스크립트 (XOR, MNIST) | [`src/train_xor.py`](src/train_xor.py), [`src/train_mnist.py`](src/train_mnist.py) |
| `gradient_check.py` 실행 시 모든 레이어 오차 1e-7 이하 | `uv run python src/gradient_check.py` (최대 7.7e-11) |
| Zero Init 학습 실패 재현 | `uv run python src/train_xor.py --init zero`, [실험 리포트 B](experiment_report.md#b-zero-init은-왜-실패하나-대칭성) |
| He Init으로 XOR 정상 동작 (Loss < 0.1 또는 정확도 95% 이상) | `uv run python src/train_xor.py` (loss 0.0298, 정확도 100%) |
| 초기화 비교 그래프가 `figures/`에 있음 | [`figures/`](figures/) |
| MNIST 1 Epoch 정확도 80% 이상 | `uv run python src/train_mnist.py` (96.64%) |
| 계산 그래프의 동적 생성과 순전파/역전파 | [Tensor의 구조와 backward](#tensor의-구조와-backward), `src/core/tensor.py`, `src/core/autograd.py` |
| 수치 미분으로 역전파를 검증하는 원리 | [수치 미분을 검증에만 쓰는 이유](#수치-미분을-검증에만-쓰는-이유), [verification_report.md](verification_report.md) |
| 초기화가 기울기 소실·폭주에 미치는 영향 | [He가 ReLU에 맞는 이유](#he-initialization이-relu에-맞는-이유), [Zero Init의 대칭성 문제](#zero-init의-대칭성-문제), [실험 리포트 D](experiment_report.md#d-깊은-신경망-소실과-폭주) |
| 연쇄 법칙의 코드 구현 | [연쇄 법칙이 코드에서 구현되는 방식](#연쇄-법칙이-코드에서-구현되는-방식) |
| 브로드캐스팅이 기울기 계산에 미치는 영향 | [브로드캐스팅된 차원의 기울기 처리](#브로드캐스팅된-차원의-기울기-처리), `src/core/autograd.py`의 `unbroadcast` |

## 할 일

명세의 기능 요구 사항이다.

### 1. 텐서 및 자동 미분 엔진

- [x] Tensor 클래스가 데이터(`data`), 기울기(`grad`), 생성 연산 정보(`_backward`)를 속성으로 가진다. → `src/core/tensor.py`
- [x] `backward` 메서드가 연결된 노드들에 연쇄 법칙(Chain Rule)으로 기울기를 전파한다. → `src/core/autograd.py`
- [x] 기본 사칙연산(+, -, *, /)의 순전파와 역전파 로직을 구현한다. 브로드캐스팅도 지원한다.
- [x] 행렬 곱(MatMul)의 순전파와 역전파 로직을 구현한다.

### 2. 무결성 검증 시스템 (Gradient Checking)

- [x] 해석적 기울기와 수치 기울기의 차이를 계산하는 함수를 구현한다. → `src/core/gradcheck.py`의 `check_gradients`, `relative_error`
- [x] 수치 미분 공식은 grad ≈ [f(x+ε) - f(x-ε)] / (2ε), ε = 1e-5를 사용한다.
- [x] 두 기울기의 상대 오차가 1e-7 이하임을 증명하는 테스트 코드를 포함한다(모든 레이어 대상). → 43개 항목, 최대 7.7e-11
- [x] 검증 스크립트(`gradient_check.py`) 실행 로그를 검증 리포트로 남긴다. → [verification_report.md](verification_report.md)

### 3. 레이어 및 초기화 전략

- [x] Linear, ReLU, Sigmoid, Softmax 레이어를 모듈화하여 구현한다. → `src/nn/layers.py`
- [x] Zero, Random(N(0, 1)), He(N(0, √(2/n_in))), Xavier(N(0, √(2/(n_in+n_out)))) 초기화를 옵션으로 제공한다. → `src/nn/init.py`, `Linear(..., init="he")`

### 4. 학습 및 최적화

- [x] SGD와 Adam 옵티마이저를 구현한다. → `src/optim/optimizers.py`
- [x] XOR 문제를 해결한다: He Init, 100 epoch, loss 0.0298, 정확도 100%.
- [x] MNIST 분류를 수행한다: 1 epoch 테스트 정확도 96.64%.
- [x] MNIST 데이터 로더를 자동 로더 없이 직접 구현한다. → `src/data_utils/mnist.py`, `src/data_utils/loader.py`
- [x] Zero/Random/He 3종(+ Xavier)으로 초기화 비교 실험을 수행한다. → `experiment_init.py`
- [x] Zero Init 실패를 재현한다: 50 epoch 뒤 loss 0.6932, 100 epoch 뒤 0.6931 (처음 0.6931).
- [x] 초기화 방식에 따른 Loss 감소 속도를 그래프로 시각화하고 `figures/`에 저장한다.
- [x] 초기화 실험 결과를 분석해 실험 리포트로 정리한다. → [experiment_report.md](experiment_report.md)

### 5. README 작성

- [x] 프로젝트 개요, 설치 방법, 실행 방법, 모듈 구조, 사용 예시, 실험 결과 요약 섹션을 작성한다.
- [x] `requirements.txt`를 만들고 설치 명령(`pip install -r requirements.txt`)을 적는다.

## 보너스 과제

### 보너스 1. Dropout 및 Regularization

- [x] 학습 시와 테스트 시의 동작이 다른 Dropout 레이어(Inverted Dropout)를 구현한다. → `src/nn/layers.py`의 `Dropout`, `model.train()` / `model.eval()`
- [x] L2 Regularization(Weight Decay)을 옵티마이저에 추가한다. → `SGD(..., weight_decay=)`, `Adam(..., weight_decay=)`
- [x] 과적합 억제 효과를 확인한다. → [실험 리포트 보너스 1](experiment_report.md#보너스-1-dropout과-l2-정규화)

![정규화 비교](figures/bonus_regularization.png)

MNIST 1,000장으로 큰 모델을 100 epoch 학습했다.
- **Dropout 0.5**: 테스트 정확도가 90.59%에서 **91.41%** 로 올랐고, 학습-테스트 차이가 9.4%p에서 8.6%p로 줄었다.
- **L2(1e-3)**: Adam과 함께 쓰니 효과가 작았다(+0.3%p). 실험 리포트에서 이유(AdamW가 나온 배경)를 설명했다.

Dropout과 L2가 처음 제안된 논문과 그 논문의 MNIST 결과는 아래 [원 논문에서: Dropout](#원-논문에서-dropout), [원 논문에서: L2 규제](#원-논문에서-l2-규제-weight-decay)에 정리했다.

#### 규제 종류별 설명과 비교 실험

**규제(regularization)란**: 모델이 학습 데이터를 "외우지" 못하게 일부러 제약을 거는 방법이다. 학습 데이터 1,000장으로 파라미터 67만 개짜리 모델을 학습하면 학습 정확도는 금방 100%가 되지만 테스트는 90% 근처에서 멈춘다. 이 10%p 차이가 외운 몫(과적합)이고, 규제는 이 차이를 줄여 처음 보는 데이터에서 더 잘 맞히게 하려는 것이다.

규제는 크게 세 가지 방식으로 나뉜다.
1. **가중치 크기에 벌점**: L2, L1, AdamW. 가중치가 크면 손실을 늘려(또는 직접 줄여) 작은 가중치를 선호하게 한다.
2. **가중치 크기에 상한**: Max-norm. 벌점 대신 넘으면 잘라 낸다.
3. **학습 과정에 잡음이나 제약**: Dropout(뉴런을 무작위로 끔), 조기 종료(외우기 전에 멈춤), 데이터 증강(같은 그림을 두 번 안 보게 함).

![L1과 L2 벌점의 모양](figures/reg_penalty_shapes.png)

| 규제 | 식 (이 프레임워크 옵션) | 하는 일 | 숫자 예시 |
|---|---|---|---|
| **L2** | 손실 + (λ/2)Σw² → 기울기에 λw 더함 (`weight_decay=λ`) | 큰 가중치일수록 세게 0 쪽으로 끈다. 0에는 닿지 않고 작아지기만 한다 | λ = 1, 학습률 0.1이면 w = 1이 매 걸음 10%씩 줄어 1 → 0.9 → 0.81 → … (위 그림 오른쪽) |
| **L1** | 손실 + λΣ\|w\| → 기울기에 λ·sign(w) 더함 (`l1=λ`) | 가중치 크기와 상관없이 **같은 힘**으로 끈다. 작은 가중치는 정확히 0이 된다(희소) | 같은 조건에서 w = 1이 매 걸음 0.1씩 줄어 10걸음 만에 정확히 0 |
| **AdamW** | 기울기에 섞지 않고 매 걸음 w ← (1 − ηλ)w (`AdamW(weight_decay=λ)`) | Adam이 기울기를 나누는 과정과 상관없이 **모든 가중치를 같은 비율**로 줄인다 | η = 0.001, λ = 1이면 매 걸음 0.1%씩. 1,600걸음 뒤 0.999¹⁶⁰⁰ ≈ 0.20배 |
| **Max-norm** | 갱신 뒤 뉴런 하나로 들어오는 가중치 길이 ‖w‖가 c를 넘으면 c로 줄임 (`max_norm=c`) | 평소에는 아무것도 안 하다가, 한 뉴런의 가중치가 너무 커질 때만 막는다 | c = 1.5, 길이 2.0인 뉴런은 모든 가중치에 0.75를 곱해 길이 1.5로 |
| **Dropout** | 학습 때 뉴런을 확률 p로 끄고 남은 것을 1/(1 − p)배 (`Dropout(p)`) | 어느 뉴런도 다른 뉴런에 기댈 수 없게 해 함께 외우는 것을 막는다 | p = 0.5면 매 걸음 뉴런 512개 중 약 256개만 일한다 |
| **조기 종료** | 검증 정확도가 가장 높았던 epoch의 모델을 쓴다 | 외우기 시작하기 전에 멈춘다 | 아래 실험의 "검증 최고 epoch" |

**비교 실험** (`src/experiment_regularization.py`, [로그](logs/experiment_regularization.log)): 위 보너스 실험과 같은 조건(MNIST 1,000장, 784 → 512 → 512 → 10, Adam lr 0.001, 100 epoch, seed 0)에서 규제마다 세기를 3\~4가지로 바꿔 학습했다. 세기는 테스트가 아니라, 학습에 쓰지 않은 MNIST 학습 이미지 10,000장(검증 데이터)의 정확도로 골랐다.

| 규제 | 시도한 세기 | 검증으로 고른 값 | 테스트 정확도 | 규제 없음 대비 | 학습-테스트 차이 | FC1 가중치 중 \|w\| < 0.001 |
|---|---|---|---|---|---|---|
| 없음 | - | - | 90.59% | - | 9.4%p | 1.5% |
| L2 (Adam) | 1e-4, 1e-3, 1e-2 | 1e-3 | 90.90% | +0.31%p | 9.1%p | 48.5% |
| L1 (Adam) | 1e-5, 1e-4, 1e-3 | 1e-5 | 91.20% | +0.61%p | 8.8%p | 56.4% |
| AdamW | 0.01, 0.1, 1 | 1 | 90.81% | +0.22%p | 9.2%p | 6.3% |
| Max-norm | 1, 1.5, 2, 3 | 1.5 | 90.72% | +0.13%p | 9.3%p | 1.5% |
| Dropout | 0.5 | 0.5 | **91.41%** | **+0.82%p** | 8.6%p | 1.4% |
| Dropout + Max-norm | c = 1, 1.5 | 1.5 | 91.24% | +0.65%p | 8.8%p | 1.5% |

![규제별 테스트 정확도와 과적합 차이](figures/reg_curves.png)

![규제별 첫 층 가중치 분포](figures/reg_weights.png)

**결과에서 배운 것**

- **모든 규제가 효과는 있지만 작다(+0.1 \~ +0.8%p).** 학습 데이터가 1,000장뿐이라 어떤 규제로도 학습 정확도 100%를 막지 못했다. 외우는 것을 근본적으로 줄이는 방법은 데이터를 늘리는 것이다(같은 모델을 60,000장으로 학습하면 1 epoch에 93\~97%).
- **0.2%p 안팎의 차이는 순위를 믿기 어렵다.** 테스트 10,000장으로 잰 정확도 91%는 우연에 따라 ±0.29%p쯤 흔들린다(표준오차 √(0.91 × 0.09 / 10,000)). 실제로 Dropout + Max-norm은 검증에서 Dropout보다 높았지만(91.21% vs 90.98%) 테스트에서는 낮았다(91.24% vs 91.41%). 확실히 말할 수 있는 것은 "Dropout과 L1이 가장 효과가 컸고, 너무 센 규제는 오히려 나빴다(L1 λ = 1e-3: 87.45%, L2 λ = 1e-2: 89.46%)" 정도다.
- **L1은 가중치를 정말로 0으로 만든다.** λ = 1e-4에서는 FC1 가중치의 96.5%가 0 근처가 됐는데도 정확도는 89.49%였다. 가중치 4%만으로도 꽤 맞힌다는 뜻이다. 가중치 분포 그림에서 L1은 0에 뾰족한 기둥이 서고 양옆이 넓게 퍼진 모양이다.
- **MNIST에는 "늘 0인 픽셀"이 있다.** 이 1,000장에서는 784개 픽셀 중 166개(21.2%, 주로 가장자리)가 모든 이미지에서 0이다. 이 픽셀에서 나가는 가중치는 데이터에서 오는 기울기가 늘 0이라, 규제만 받는다. L2와 L1은 가장 약한 세기에서도 이 가중치를 **100%** 0 근처로 만들었고, AdamW는 λ = 1에서도 7.6%만 그랬다.
- **이 차이가 Adam + L2와 AdamW의 차이를 그대로 보여 준다.** 늘 0인 픽셀의 가중치는 기울기가 λw뿐이다. Adam은 기울기를 평소 크기(√v̂)로 나누므로, λw가 아무리 작아도 매 걸음 거의 학습률(0.001)만큼 움직여 금방 0에 닿는다. 반면 AdamW는 매 걸음 0.1%씩만 줄여 1,600걸음 뒤에도 원래의 약 20%가 남는다(He 초기값 0.05 → 약 0.01). 그래서 Adam + L2는 "쓸모없는 가중치를 지우는" 쪽으로, AdamW는 "모든 가중치를 고르게 줄이는" 쪽으로 동작한다.
- **Max-norm은 상한에 닿을 때만 일한다.** 규제 없이 학습하면 뉴런별 가중치 길이가 최대 2.45였다. 그래서 c = 3은 한 번도 작동하지 않아 결과가 규제 없음과 완전히 같았고(90.59%), c = 1.5에서는 많은 뉴런이 정확히 1.5에 걸려 있다(가중치 그림 아래 줄의 뾰족한 기둥). Srivastava 외 2014는 max-norm을 큰 학습률·높은 모멘텀과 함께 썼는데, 이 실험은 Adam lr 0.001이라 효과가 작았다.
- **조기 종료는 이 설정에서 거의 이득이 없었다.** 규제 없음은 검증 최고가 95 epoch였고 그때 테스트는 90.60%(100 epoch: 90.59%)였다. 정확도가 20 epoch쯤부터 거의 평평해서 "더 학습하면 나빠지는" 구간이 없었기 때문이다. 다만 AdamW λ = 1은 40 epoch(91.05%), Dropout + Max-norm은 60 epoch(91.79%)에 검증 최고였다. 같은 결과를 더 일찍 얻는다는 점에서 학습 시간을 아낀다.
- **L2와 L1 곡선은 85 epoch 근처에서 테스트 정확도가 크게 떨어졌다가 회복했다.** 원인은 따로 확인하지 않았다. 위처럼 Adam이 작은 가중치도 학습률만큼 움직이게 만들어 0 근처에서 부호가 왔다 갔다 하는 것과 관련 있을 것으로 추정한다.

**언제 무엇을 쓰나** (실무 관례)
- 은닉층이 크고 데이터가 적다 → **Dropout**부터(p = 0.5, 입력층은 0.2 정도).
- Adam으로 학습하면서 가중치를 줄이고 싶다 → L2 대신 **AdamW**(PyTorch `torch.optim.AdamW`).
- 쓸모없는 입력(특성)을 골라내고 싶다 → **L1**(0이 된 가중치 = 안 쓰는 입력).
- 학습률을 크게 쓰고 싶다 → **Max-norm**으로 가중치 폭주를 막는다(Dropout과 함께).
- 어떤 경우든 → 검증 데이터로 **조기 종료**, 가능하면 **데이터 증강**.

#### 원 논문에서: Dropout

**이 방법은 어디서 왔나** (원 논문에서: Hinton 외 2012, Srivastava 외 2014)

**처음 제안한 논문**: G. E. Hinton 외 2012, *Improving neural networks by preventing co-adaptation of feature detectors*. 정리된 논문: N. Srivastava 외 2014, *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (JMLR).

(확인한 사본: [JMLR](https://jmlr.org/papers/v15/srivastava14a.html))

> "The key idea is to randomly drop units (along with their connections) from the neural network during training. This prevents units from co-adapting too much." (Srivastava 외 2014, p.1929, 초록)

> "If a unit is retained with probability p during training, the outgoing weights of that unit are multiplied by p at test time" (p.1931, 1절)

**아이디어**: 학습할 때 매번 은닉 뉴런의 절반쯤을 무작위로 꺼 버린다. 뉴런 100개짜리 층이라면 이번 걸음에는 50개만, 다음 걸음에는 다른 50개만 일한다.
- 그러면 어떤 뉴런도 "옆 뉴런이 이 실수를 고쳐 주겠지"라고 기댈 수 없다. 논문은 이것을 **공동 적응(co-adaptation)을 막는다**고 표현한다. 여러 뉴런이 짜고 학습 데이터만 외우는 일이 줄어든다.
- 꺼지는 조합마다 조금씩 다른 신경망이 되므로, 뉴런 n개면 2ⁿ개의 "얇은 신경망"을 동시에 학습하고, 테스트 때는 그 평균을 쓰는 것과 비슷하다(앙상블 효과).

**논문의 MNIST 결과**:
- Hinton 외 2012: 그때까지 일반 신경망의 최고 기록 160개 오답 → 은닉층 Dropout 50%로 약 130개 → 입력 픽셀도 20% 끄면 약 110개 (테스트 10,000장 중).
- Srivastava 외 2014: [아래 표](#합성곱-없이-mnist를-가장-잘-푼-모델)처럼 1.60% → 1.35%(Dropout) → 0.95%(Dropout + ReLU + max-norm + 큰 모델).

**논문과 이 과제 코드의 차이** (`src/nn/layers.py`의 `Dropout`):

| | 논문 (Srivastava 외 2014) | 이 과제 |
|---|---|---|
| p의 뜻 | **남길** 확률 (은닉층 p = 0.5, 입력층 p = 0.8) | **끌** 확률 (`Dropout(0.5)` = 절반을 끔). PyTorch `nn.Dropout(p)`도 끌 확률 |
| 테스트 때 크기 맞추기 | 학습은 그대로, 테스트 때 가중치에 p를 곱한다 | **Inverted Dropout**: 학습 때 남은 뉴런을 1/(1 − p)배 키우고, 테스트 때는 아무것도 안 한다 |
| 함께 쓴 기법 | max-norm 제약, 큰 학습률, 높은 모멘텀 | Adam, (선택) L2 |

함께 쓴 max-norm은 논문에서 이렇게 정의한다. 이 과제 `max_norm=c` 옵션이 같은 일을 한다.

> "This constraint was imposed during optimization by projecting w onto the surface of a ball of radius c, whenever w went out of it. This is also called max-norm regularization" (p.1934, 5.1절)

두 방식은 기댓값이 같다. 예: p(끌 확률) = 0.5에서 출력 4인 뉴런은 학습 때 절반 확률로 0, 절반 확률로 4 × 2 = 8이 되어 평균 4이고, 테스트 때는 그대로 4다. Inverted 방식은 테스트 코드를 건드리지 않아도 되어 지금은 대부분의 프레임워크가 이 방식을 쓴다.

**이 과제 결과와 연결**: 보너스 실험에서 Dropout 0.5는 테스트 정확도를 90.59% → 91.41%로 올리고, 학습-테스트 차이를 9.4%p → 8.6%p로 줄였다([실험 리포트](experiment_report.md#보너스-1-dropout과-l2-정규화)). 학습 데이터가 1,000장뿐이라 논문만큼 큰 효과는 아니었지만 방향은 같다.

#### 원 논문에서: L2 규제 (Weight Decay)

**이 방법은 어디서 왔나** (원 논문에서: Krogh & Hertz 1992, Loshchilov & Hutter 2019)

**대표 논문**: A. Krogh, J. A. Hertz 1992, *A Simple Weight Decay Can Improve Generalization* (NIPS 4). Adam과의 관계: I. Loshchilov, F. Hutter 2019, *Decoupled Weight Decay Regularization* (ICLR, AdamW).

(확인한 사본: [NeurIPS 논문집](https://papers.nips.cc/paper/1991/hash/8eefcfdf5990e441f0fb6f3fad709e21-Abstract.html), [arXiv 1711.05101](https://arxiv.org/abs/1711.05101))

> "First, it suppresses any irrelevant components of the weight vector by choosing the smallest vector that solves the learning problem. Second, if the size is chosen right, a weight decay can suppress some of the effects of static noise on the targets" (Krogh & Hertz 1992, p.950, 초록)

> "L2 regularization and weight decay are not identical." (Loshchilov & Hutter 2019, p.1, 1절)

**아이디어**: 손실에 "가중치 제곱의 합"을 벌점으로 더한다.

  손실 = 원래 손실 + (λ/2) × (w₁² + w₂² + …)

미분하면 기울기에 λw가 더해진다. 그래서 매 걸음 가중치가 원래 갈 방향으로 가면서, 동시에 자기 크기의 λ배만큼 0 쪽으로 끌려간다. 예: λ = 0.001, w = 2이면 매 걸음 기울기에 0.002가 더해져 조금씩 줄어든다. 꼭 필요한 가중치는 원래 손실의 기울기가 다시 키우므로 살아남고, 필요 없는 가중치만 0 근처로 줄어든다.

**Krogh & Hertz가 보인 두 가지 효과** (선형 신경망에서 분석하고, 은닉층이 있는 신경망과 NetTalk 데이터로 확인):
1. **필요 없는 가중치를 없앤다**: 문제를 푸는 데 쓰이지 않는 방향의 가중치가 0으로 줄어 모델이 단순해진다.
2. **정답에 섞인 잡음의 영향을 줄인다**: λ를 알맞게 고르면 잡음까지 외우는 것을 막아 처음 보는 데이터에서 더 잘 맞힌다.

**다른 규제와의 비교** (Srivastava 외 2014, Table 9, 같은 784-1024-1024-2048-10 ReLU 모델, MNIST):

| 규제 | 오류율 |
|---|---|
| L2 | 1.62% |
| L2 + 학습 끝 무렵 L1 | 1.60% |
| L2 + KL-sparsity | 1.55% |
| Max-norm | 1.35% |
| Dropout + L2 | 1.25% |
| Dropout + Max-norm | 1.05% |

L2만으로는 효과가 가장 작았고, Dropout과 함께 쓸 때 더 좋아졌다.

**Adam에서는 L2가 약해지는 이유** (Loshchilov & Hutter 2019): SGD에서는 "손실에 L2를 더하기"와 "매 걸음 가중치를 일정 비율 줄이기(weight decay)"가 같은 일이다. 그런데 Adam은 기울기를 √v̂(그 파라미터의 평소 기울기 크기)로 나눈다. L2 항 λw도 기울기에 섞여 같이 나눠지므로, 기울기가 컸던 파라미터일수록 벌점이 작아진다. AdamW는 λw를 Adam의 나눗셈 밖에서 따로 빼서 모든 가중치를 같은 비율로 줄인다. 논문은 CIFAR-10과 ImageNet32x32에서 AdamW가 Adam + L2보다 테스트 오류를 약 15% 줄였다고 보고했다.

**이 과제 결과와 연결**:
- 보너스 실험에서 Adam + L2(1e-3)은 90.59% → 90.90%로 효과가 작았다. 위 이유와 같은 현상이다.
- 이 과제는 L2를 **가중치 행렬에만** 걸고 편향에는 걸지 않는다(`src/optim/optimizers.py`의 `_grad`, 2차원 이상만). 편향은 모델의 복잡도(입력에 얼마나 민감한가)에 거의 영향을 주지 않기 때문에 흔히 이렇게 한다. PyTorch는 기본으로 편향에도 걸어서 결과가 달라진다([실제 프레임워크와 비교](#실제-프레임워크pytorch와-비교)).

L1 벌점의 원전인 Tibshirani 1996(Lasso)은 원문을 받지 못해 요약만 [원문을 확인하지 못한 문헌](#원문을-확인하지-못한-문헌)에 적었다.

#### 합성곱 없이 MNIST를 가장 잘 푼 모델

이 과제처럼 **합성곱(conv) 없이 완전연결층(FC)만 쌓은 모델**로 MNIST를 얼마나 잘 풀 수 있는지는 논문에서 두 가지 조건으로 나눠 비교한다.

1. **학습 이미지를 변형해서 늘리는 것(데이터 증강)을 허용할 때**: 손글씨를 조금씩 돌리고, 늘리고, 휘게 만든 이미지를 계속 새로 만들어 학습한다.
2. **"순서를 섞어도 같은(permutation-invariant)" 조건**: 픽셀 784개의 순서를 아무렇게나 섞어도 똑같이 학습할 수 있는 방법만 쓴다. 이미지라는 사실(옆 픽셀끼리 가깝다는 정보)을 전혀 쓰지 않는다는 뜻이고, 그래서 이미지를 돌리거나 휘게 하는 증강도 쓰지 않는다. 이 과제의 모델은 이 조건에 해당한다.

| 조건 | 논문 | 모델 | 테스트 오류율 |
|---|---|---|---|
| 증강 허용 | Cireşan 외 2010, *Deep Big Simple Neural Nets Excel on Handwritten Digit Recognition* | FC 6층 2500-2000-1500-1000-500-10, 파라미터 1,211만 개 | **0.35%** (10,000장 중 35장) |
| 순서 무관, 사전 학습 없음 | Srivastava 외 2014, *Dropout* (Table 2) | FC 2층 8192-8192 (ReLU) + Dropout + max-norm | 0.95% |
| 순서 무관, 사전 학습 사용 | Srivastava 외 2014 (Table 2) | DBM 사전 학습 500-500-2000 + Dropout 미세 조정 | 0.79% |
| 순서 무관, Ladder Network | Pezeshki 외 2016, *Deconstructing the Ladder Network Architecture* | FC 기반 Ladder Network (잡음을 넣고 되살리는 보조 목표를 함께 학습) | 0.57% |
| (참고) 이 과제 | `src/train_mnist.py` | FC 784-256-128-10, Adam, **1 epoch** | 3.36% (정확도 96.64%) |

**Cireşan 외 2010의 방법** (0.35%): 특별한 기법 없이 "크게, 깊게, 오래" 학습했다.
- 층마다 뉴런을 수천 개씩 넣은 FC 6층(활성화는 tanh), 합성곱도 사전 학습도 쓰지 않았다.
- 매 epoch마다 학습 이미지 60,000장 전체를 새로 변형했다. 회전(숫자 1과 7은 ±7.5°, 나머지는 ±15°), 크기 조절(±15\~20%), 가로 기울이기, 탄성 변형(종이를 살짝 구기듯 휘게 하기)을 섞었다. 모델은 같은 그림을 두 번 보지 않으니 외우기 어렵다.
- 일반 경사하강법(모멘텀 없음)으로 학습률을 10⁻³에서 10⁻⁶까지 줄여 가며, GPU(GTX 280)로 114시간 학습했다.
- 같은 논문의 더 작은 모델(1000-500-10, 파라미터 134만 개)도 0.49%였다. 층과 뉴런을 늘릴수록 0.49 → 0.46 → 0.41 → 0.35%로 내려갔다.

**순서 무관 조건의 기록** (0.95% → 0.57%): 이미지 정보를 못 쓰니 **과적합을 어떻게 막느냐**가 핵심이 된다. Srivastava 외 2014의 Table 2를 보면, 기법을 하나씩 더할 때마다 오류율이 내려간다.

| 단계 | 오류율 |
|---|---|
| 일반 신경망 (Simard 외 2003, 800개 2층) | 1.60% |
| + Dropout (logistic, 1024개 3층) | 1.35% |
| 활성화를 ReLU로 | 1.25% |
| + max-norm 제약 (뉴런마다 들어오는 가중치 길이를 c 이하로 제한) | 1.06% |
| 모델을 키움 (8192개 2층, 파라미터 6,500만 개 이상) | 0.95% |

> "Training a network of this size to give good generalization error is very hard with standard regularization methods and early stopping." (Srivastava 외 2014, p.1937, 6.1.1절)

→ 논문은 6,500만 개짜리 모델을 60,000장으로 학습하면 보통의 규제와 조기 종료로는 과적합을 막기 매우 어렵지만, Dropout을 쓰면 조기 종료 없이도 된다고 설명한다.

**이 과제와의 차이**: 우리 모델(오류율 3.36%)은 파라미터 23만 개로 1 epoch(약 17초)만 학습했다. Cireşan 외 2010의 모델은 파라미터가 약 51배(1,211만 개)이고 GPU로 114시간 학습했다. Srivastava 외 2014의 8192개 2층 모델은 약 280배(6,500만 개 이상)이고, Hinton 외 2012는 3,000 epoch를 학습했다. 이 과제의 프레임워크로 오류율을 더 낮추려면 위 표의 순서대로 하면 된다: 학습을 오래 하기 → Dropout 추가 → 모델 키우기 → (순서 무관 조건을 버린다면) 이미지 변형으로 데이터 늘리기.

### 보너스 2. 다양한 활성화 함수 구현

- [x] Tanh, LeakyReLU, ELU 활성화 함수와 역전파 로직을 구현한다. → `src/core/tensor.py`의 `tanh`, `leaky_relu`, `elu`, `src/nn/layers.py`의 레이어
- [x] 모든 활성화의 역전파를 수치 미분으로 검증한다. → `gradient_check.py`

![활성화 함수 비교](figures/bonus_activations.png)

MNIST 1 epoch(SGD)의 테스트 정확도는 다음과 같다.
- ReLU 93.94%, LeakyReLU 93.91%, ELU 92.48%, Tanh 92.10%
- Sigmoid는 75.97%로 크게 뒤졌다. 미분이 최대 0.25라 층을 지날 때마다 기울기가 줄기 때문이다(기울기 소실).

#### 활성화 함수의 모양과 쓰임

![활성화 함수의 모양과 미분](figures/activations.png)

실선이 함수, 점선이 미분이다. 미분은 손으로 쓴 식이 아니라 이 프레임워크의 `backward()`로 구한 값이다(`uv run python src/draw_activations.py`).

**왜 활성화 함수가 필요한가**: 활성화 없이 FC만 쌓으면 아무리 깊어도 결국 FC 하나와 같다. 예를 들어 y = 2x를 하고 다시 3배 하면 y = 6x로, 한 번 곱한 것과 같다. 활성화 함수가 중간중간 "꺾어" 줘야 XOR처럼 직선 하나로 나눌 수 없는 문제를 풀 수 있다.

**미분 모양이 학습 속도를 정한다**: 역전파에서 기울기는 층을 지날 때마다 활성화의 미분이 곱해진다. Sigmoid의 미분은 최대 0.25라서, 10층을 지나면 많아야 0.25¹⁰ ≈ 0.000001배(100만분의 1)로 줄어든다. 이것이 기울기 소실이고, 이 과제 MNIST 실험에서 Sigmoid만 75.97%로 크게 뒤진 이유다. ReLU 계열은 양수 쪽 미분이 정확히 1이라 몇 층을 지나도 줄지 않는다.

| 함수 | 식 | 출력 범위 | 장점 | 단점 | 주로 쓰는 곳 |
|---|---|---|---|---|---|
| **Sigmoid** | 1 / (1 + e⁻ˣ) | 0 \~ 1 | 출력을 바로 **확률**로 읽을 수 있다 | 미분 최대 0.25 → 깊으면 기울기 소실. 출력이 늘 양수라 다음 층 기울기 부호가 한쪽으로 쏠린다 | **이진 분류의 출력층**(이 과제 XOR), 여러 정답이 동시에 가능한 다중 레이블 출력, LSTM·GRU의 게이트(0 = 닫힘, 1 = 열림) |
| **Tanh** | (eˣ − e⁻ˣ) / (eˣ + e⁻ˣ) | −1 \~ 1 | **0을 중심**으로 양·음이 고르게 나와 Sigmoid보다 학습이 잘 된다. 미분 최대 1 | 양 끝(x > 3 또는 x < −3)에서는 여전히 미분이 0에 가까워 소실 | **RNN·LSTM의 은닉 상태**, −1 \~ 1 범위의 값을 내야 하는 출력(예: 생성 모델이 만든 이미지 픽셀) |
| **ReLU** | max(0, x) | 0 \~ ∞ | 계산이 가장 싸고, 양수 쪽 미분이 1이라 **깊은 신경망도 잘 학습**된다. 음수는 0이 되어 활성이 희소해진다 | 입력이 계속 음수인 뉴런은 미분도 0이라 영영 다시 안 켜질 수 있다(**죽은 ReLU**) | **은닉층의 기본값**: MLP, CNN 등 대부분의 심층 신경망. He 초기화와 짝 |
| **LeakyReLU** | x (x > 0), 0.01x (x ≤ 0) | −∞ \~ ∞ | 음수 쪽에도 작은 기울기(0.01)가 남아 **죽은 ReLU를 막는다** | 음수 쪽 기울기(0.01)를 정해야 한다. 대부분의 문제에서 ReLU와 차이가 작다 | 죽은 뉴런이 많이 생길 때, 학습이 불안정한 모델(예: GAN의 판별자) |
| **ELU** | x (x > 0), α(eˣ − 1) (x ≤ 0) | −α \~ ∞ | 음수 쪽이 매끄럽게 −α로 수렴해 출력 평균이 0에 가까워지고, 미분이 끊기지 않는다 | exp 계산이 있어 ReLU보다 느리다 | ReLU 대신 더 빠른 수렴을 노릴 때(Clevert 외 2016은 CIFAR 등에서 ReLU보다 빨리 수렴한다고 보고) |
| **Softmax** | eᶻⁱ / Σⱼ eᶻʲ | 각 0 \~ 1, 합 1 | 점수 여러 개를 **합이 1인 확률**로 바꾼다. 큰 점수를 더 크게 강조한다 | 은닉층에는 쓰지 않는다(출력끼리 서로 묶여 있음). 큰 값에서 넘치므로 최댓값을 빼고 계산해야 한다 | **다중 분류의 출력층**(이 과제 MNIST 10개 숫자), 어텐션 가중치 |

**이 과제 실험 결과와 연결** (MNIST 784 → 256 → 256 → 10, SGD 1 epoch, [로그](logs/experiment_bonus.log)):
- ReLU 93.94% ≈ LeakyReLU 93.91%: 1 epoch 동안 죽은 뉴런이 문제가 될 만큼 생기지 않아 차이가 거의 없었다.
- ELU 92.48%, Tanh 92.10%: 은닉층에서 잘 동작하지만 이 설정에서는 ReLU보다 조금 낮았다.
- Sigmoid 75.97%: 100번째 걸음의 loss가 2.245로, 처음(무작위 추측 ≈ ln 10 = 2.30)과 거의 같았다. 기울기 소실로 학습이 늦게 시작했다.

정리하면, **은닉층은 ReLU(문제가 있으면 LeakyReLU, ELU), 출력층은 문제 종류에 맞춰** 고른다: 이진 분류는 Sigmoid, 다중 분류는 Softmax, 값 예측(회귀)은 활성화 없이 그대로.

#### 원 논문에서: 활성화 함수

**이 함수들은 어디서 왔나** (원 논문에서: Nair & Hinton 2010, Glorot 외 2011, Maas 외 2013, Clevert 외 2016)

**V. Nair, G. E. Hinton, "Rectified Linear Units Improve Restricted Boltzmann Machines," ICML 2010.** (확인한 사본: [Hinton 교수 홈페이지](https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf))

> "Unlike binary units, rectified linear units preserve information about relative intensities as information travels through multiple layers of feature detectors." (p.1, 초록)

**X. Glorot, A. Bordes, Y. Bengio, "Deep Sparse Rectifier Neural Networks," AISTATS 2011.** (확인한 사본: [PMLR](https://proceedings.mlr.press/v15/glorot11a.html))

> "rectifying neurons ... yield equal or better performance than hyperbolic tangent networks in spite of the hard non-linearity and non-differentiability at zero, creating sparse representations with true zeros" (p.315, 초록)

→ ReLU는 0에서 꺾여 미분이 없는데도 Tanh보다 낫거나 같다는 보고다. 이 논문 Table 1(p.320, 3층, 사전 학습 없음)의 MNIST 테스트 오류는 ReLU 1.43%, Tanh 1.57%, Softplus 1.77%였다. 이 과제 1 epoch 실험도 순서가 같았다(ReLU 93.94% > Tanh 92.10%). 0에서 미분이 없는 문제는 이 과제에서 x = 0일 때 미분을 0으로 정해 처리하고, 기울기 검증에서는 0 근처 입력을 피한다([검증 리포트](verification_report.md)).

**A. L. Maas, A. Y. Hannun, A. Y. Ng, "Rectifier Nonlinearities Improve Neural Network Acoustic Models," ICML 2013 Workshop.** (확인한 사본: [Stanford 저자 사본](https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf))

> "The leaky rectified linear function (LReL) has a non-zero gradient over its entire domain, unlike the standard ReL function." (p.2)

→ 논문의 식 (3)이 음수 쪽에 0.01을 곱하는 형태다. 이 과제 `LeakyReLU(slope=0.01)`의 기본값이 여기서 왔다.

**D.-A. Clevert, T. Unterthiner, S. Hochreiter, "Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)," ICLR 2016.** (확인한 사본: [arXiv 1511.07289](https://arxiv.org/abs/1511.07289))

> "In contrast to ReLUs, ELUs have negative values which allows them to push mean unit activations closer to zero like batch normalization but with lower computational complexity." (p.1, 초록)

→ [활성화 함수 표](#활성화-함수의-모양과-쓰임)의 ELU 설명("출력 평균이 0에 가까워진다")의 출처다.

## 데이터셋

| 데이터 | 쓰는 곳 | 출처 | 라이선스 | 받는 방법 |
|---|---|---|---|---|
| XOR (4개) | `train_xor.py`, 초기화 실험 | 직접 작성 (`src/data_utils/toy.py`) | - | 코드에 들어 있다 |
| MNIST (학습 60,000 + 테스트 10,000, 28 × 28) | `train_mnist.py`, 초기화·보너스 실험 | Y. LeCun, C. Cortes, C. J. C. Burges, *The MNIST database of handwritten digits* | 원문 페이지에서 확인 불가 (불명확) | 첫 실행 때 `data/mnist/`에 자동으로 받는다 |

**MNIST를 받는 방법과 확인**
- 원래 주소(`yann.lecun.com/exdb/mnist/`)는 2026-11 기준 파일이 없다. 그래서 Torchvision이 쓰는 미러 두 곳을 차례로 시도한다.
  - `https://ossci-datasets.s3.amazonaws.com/mnist/` (실제로 받은 곳)
  - `https://storage.googleapis.com/cvdf-datasets/mnist/`
- 다운로드에는 명세가 허용한 `urllib`만 쓰고, 압축은 `gzip`으로 푼다.
- 파싱은 IDX 헤더(정수 4바이트, big-endian)를 `np.frombuffer(..., dtype=">i4")`로 읽는다. 매직 넘버(이미지 2051, 라벨 2049)와 개수(60,000, 10,000)가 맞는지 확인한 뒤 나머지 바이트를 `(개수, 28, 28)`로 바꾼다.
- 받은 파일 크기는 다음과 같다(gzip 압축).
  - 학습 이미지 9,912,422바이트
  - 학습 라벨 28,881바이트
  - 테스트 이미지 1,648,877바이트
  - 테스트 라벨 4,542바이트
- 라이선스가 불명확해서 데이터 파일은 저장소에 올리지 않는다(`data/`는 `.gitignore`로 제외).

구현 전에 조사한 다른 후보(Fashion-MNIST, UCI digits, `load_digits()` 등)와 라이선스 정리는 [docs/dataset_survey.md](docs/dataset_survey.md)에 있다. 명세가 권장한 Scikit-learn의 `load_digits()`, `make_moons()`는 쓰지 않았다. 반달 데이터는 같은 공식을 NumPy로 직접 구현했다(`src/data_utils/toy.py`).

## 명세에서 확인할 점

명세가 모호한 곳과 이 저장소의 선택이다.

| 모호한 점 | 이 저장소의 선택 |
|---|---|
| **MNIST가 필수인지 선택인지**: 성공 판정 표는 "MNIST 분류 (선택)"인데, 기능 요구 사항·최종 결과물·자가 체크리스트에는 들어 있다 | 필수로 보고 구현했다 (1 epoch 96.64%) |
| **오차 기준의 경계**: 자가 체크리스트는 "1e-7 이하", 성공 판정 표는 "오차 < 1e-7" | 최대 오차가 7.7e-11이라 어느 쪽이든 통과한다. 코드는 "이하(≤)"로 판정한다 |
| **NumPy만 사용과 다른 라이브러리**: 데이터셋 가이드는 Scikit-learn을 권장하고, 그래프 라이브러리 허용 여부는 적혀 있지 않다 | 프레임워크와 데이터 로더는 NumPy와 표준 라이브러리(urllib, gzip)만 쓴다. Scikit-learn은 쓰지 않았다. Matplotlib은 실험 그래프를 그리는 데만 쓴다(`experiment_*.py`) |
| **모듈 이름**: 최종 결과물은 "tensor, autograd, layer, optimizer 모듈", README 템플릿은 "core/nn/optim" | 폴더는 `core/nn/optim`으로 나누고, 그 안의 파일 이름을 `tensor.py`, `autograd.py`, `layers.py`, `optimizers.py`로 해서 두 표현을 모두 따랐다 |
| **초기화 수식 표기**: He "N(0, √(2/n_in))"에서 두 번째 값이 표준편차인지 분산인지 | 표준편차로 해석했다(분산 2/n_in). He(2015), Glorot(2010) 원 논문의 분산과 같다 |
| **Random Init의 크기**: "표준정규분포에서 샘플링"이라 표준편차 1 | 그대로 N(0, 1)을 썼다. 흔히 쓰는 0.01배 같은 축소는 하지 않았다. 그래서 MNIST에서 폭주가 드러난다 |
| **XOR의 "100 Epoch"**: 데이터가 4개뿐이라 epoch의 정의가 모호하다 | 1 epoch = 4개 전체로 한 번 갱신(full batch)으로 했다. 100 epoch = 갱신 100번 |
| **Zero Init "Loss 감소 없음"의 판정** | 처음 loss와 50·100 epoch 뒤 loss를 비교해 출력한다. 실제 변화는 +3.2e-9로, 사실상 그대로다 |
| **리포트 파일 이름**: 명세는 검증 리포트와 실험 리포트를 요구하지만 파일 이름은 정하지 않았다 | `verification_report.md`, `experiment_report.md`로 이름 붙여 맨 위 폴더에 두었다 |

## 관련 논문

각 원 논문의 발췌는 본문에서 그 방법을 처음 설명하는 곳("원 논문에서" 단락)에 있다. 아래 표는 그 목록과 위치다.

원문 PDF를 내려받아 텍스트를 뽑은 뒤 본문의 인용문이 원문에 그대로 있는지 확인했다(줄바꿈 하이픈과 띄어쓰기만 정리). Rumelhart 외 1986은 스캔본이라 쪽 그림을 직접 읽어 확인했다. 쪽 번호는 학술지 쪽 번호가 있으면 그것을, arXiv 사본이면 PDF 쪽을 적었다. 원문을 구하지 못한 문헌은 인용 없이 요약만 적고 "못 함"으로 표시했다.

| 방법 | 이 과제 코드 | 원 논문 | 원문 확인 | 발췌 위치 |
|---|---|---|---|---|
| 역방향 자동 미분 (계산 그래프 + 연쇄 법칙) | `src/core/tensor.py`, `src/core/autograd.py` | Linnainmaa 1970 (역방향 모드 첫 기술), Speelpenning 1980 (첫 자동 구현) | 못 함 (Baydin 외 2018 서베이로 확인) | [역전파](#원-논문에서-역전파) |
| 자동 미분 개념 정리, 수치·기호 미분과 비교 | 위 전체, `src/core/gradcheck.py` | Baydin 외 2018 서베이 | 확인 | [계산 그래프](#원-논문에서-계산-그래프와-자동-미분) |
| 역전파와 Momentum 갱신식 | `backward()`, `SGD(momentum=)` | Rumelhart, Hinton, Williams 1986 | 확인 (스캔본) | [역전파](#원-논문에서-역전파), [Momentum](#원-논문에서-momentum) |
| 연산자 오버로딩으로 그래프 만들기 | `Tensor.__add__`, `__mul__`, `__matmul__` | Paszke 외 2019 (PyTorch) | 확인 | [계산 그래프](#원-논문에서-계산-그래프와-자동-미분) |
| 수치 미분 기울기 검증 (중심 차분, 상대 오차) | `src/core/gradcheck.py`, `src/gradient_check.py` | Baydin 외 2018 (오차 분석), CS231n 강의 노트 | 확인 | [기울기 검증](#원-논문에서-기울기-검증) |
| Random 초기화의 원래 목적 (대칭 깨기) | `init.random_normal`, 비교용 `init.zeros` | Rumelhart 외 1986 | 확인 (스캔본) | [대칭 깨기](#원-논문에서-대칭-깨기) |
| 입력 개수로 크기 맞추기 (표준편차 1/√n_in) | (이 과제는 쓰지 않음. Xavier·He의 출발점) | LeCun 외 1998 | 확인 | [가중치 초기화](#원-논문에서-가중치-초기화) |
| Xavier 초기화 | `init.xavier_normal` | Glorot & Bengio 2010 | 확인 | [가중치 초기화](#원-논문에서-가중치-초기화) |
| He 초기화 (기본값) | `init.he_normal` | He 외 2015 | 확인 | [가중치 초기화](#원-논문에서-가중치-초기화) |
| Momentum | `SGD(momentum=)` | Polyak 1964 | 못 함 (Sutskever 외 2013의 설명으로 확인) | [Momentum](#원-논문에서-momentum) |
| Adam | `Adam` | Kingma & Ba 2015 | 확인 | [Adam](#원-논문에서-adam) |
| AdamW | `AdamW` | Loshchilov & Hutter 2019 | 확인 | [L2 규제](#원-논문에서-l2-규제-weight-decay) |
| L2 (weight decay) | `weight_decay=` | Krogh & Hertz 1992 | 확인 | [L2 규제](#원-논문에서-l2-규제-weight-decay) |
| L1 | `l1=` | Tibshirani 1996 (Lasso) | 못 함 | [아래 목록](#원문을-확인하지-못한-문헌) |
| Dropout, Max-norm | `nn.Dropout`, `max_norm=` | Hinton 외 2012, Srivastava 외 2014 | 확인 (Srivastava 외 2014) | [Dropout](#원-논문에서-dropout) |
| ReLU | `Tensor.relu`, `nn.ReLU` | Nair & Hinton 2010, Glorot 외 2011 | 확인 | [활성화 함수](#원-논문에서-활성화-함수) |
| LeakyReLU | `Tensor.leaky_relu`, `nn.LeakyReLU(0.01)` | Maas 외 2013 | 확인 | [활성화 함수](#원-논문에서-활성화-함수) |
| ELU | `Tensor.elu`, `nn.ELU(1.0)` | Clevert 외 2016 | 확인 | [활성화 함수](#원-논문에서-활성화-함수) |

### 원문을 확인하지 못한 문헌

인용 없이 요약만 적었다.

- S. Linnainmaa, 석사 논문(헬싱키 대학), 1970; B. Speelpenning, 박사 논문(일리노이 대학), 1980; R. E. Wengert, "A simple automatic derivative evaluation program," Communications of the ACM 7, 1964. — 역방향·전진 모드 자동 미분의 시작. 무료 원문을 찾지 못해 Baydin 외 2018의 3.3절로만 확인했다.
- A. Griewank, A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM, 2008. — 자동 미분 교과서. Baydin 외 2018이 표기법을 따른 책이다. 원문 확인 못 함.
- B. T. Polyak, "Some methods of speeding up the convergence of iteration methods," USSR Computational Mathematics and Mathematical Physics 4(5), 1964. — Momentum의 원전. Sutskever 외 2013(ICML, p.2, 2절)이 "The momentum method (Polyak, 1964) ... accumulates a velocity vector in directions of persistent reduction in the objective"라고 설명하는 것으로만 확인했다.
- R. Tibshirani, "Regression Shrinkage and Selection via the Lasso," JRSS-B 58(1), 1996. — L1 벌점(가중치 절댓값 합)을 붙여 일부 계수를 정확히 0으로 만드는 방법. 이 과제 L1 실험에서 가중치가 정확히 0으로 모이는 현상과 같은 원리다. 무료 원문을 받지 못했다.
- T. Tieleman, G. Hinton, RMSProp(Coursera 강의 6e, 2012). — 논문이 아니라 강의 슬라이드다. Adam 논문 1절이 RMSProp을 Adam의 두 뿌리 중 하나로 든다.

## 참고 자료

- 과제 명세: [docs/A6-1.pdf](docs/A6-1.pdf)
- K. He, X. Zhang, S. Ren, J. Sun, [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852), ICCV 2015 — He 초기화
- X. Glorot, Y. Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html), AISTATS 2010 — Xavier 초기화
- D. P. Kingma, J. Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980), arXiv 2014, ICLR 2015
- N. Srivastava 외, [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html), JMLR 15, 2014 — Dropout 정리, MNIST 비교(Table 2), 규제 비교(Table 9)
- D. C. Cireşan, U. Meier, L. M. Gambardella, J. Schmidhuber, [Deep Big Simple Neural Nets Excel on Handwritten Digit Recognition](https://arxiv.org/abs/1003.0358), Neural Computation 22(12), 2010 — 합성곱 없는 MLP로 MNIST 0.35%
- M. Pezeshki, L. Fan, P. Brakel, A. Courville, Y. Bengio, [Deconstructing the Ladder Network Architecture](https://arxiv.org/abs/1511.06430), ICML 2016 — 순서 무관 MNIST 0.57%
- G. E. Hinton, N. Srivastava, A. Krizhevsky, I. Sutskever, R. R. Salakhutdinov, [Improving neural networks by preventing co-adaptation of feature detectors](https://arxiv.org/abs/1207.0580), arXiv 2012 — Dropout 처음 제안
- A. Krogh, J. A. Hertz, [A Simple Weight Decay Can Improve Generalization](https://papers.nips.cc/paper/1991/hash/8eefcfdf5990e441f0fb6f3fad709e21-Abstract.html), NIPS 4, 1992 — L2 규제(weight decay)
- I. Loshchilov, F. Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), ICLR 2019 — AdamW
- D.-A. Clevert, T. Unterthiner, S. Hochreiter, [Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)](https://arxiv.org/abs/1511.07289), ICLR 2016
- [CS231n: Gradient checks](https://cs231n.github.io/neural-networks-3/#gradcheck) — 상대 오차와 꺾인 점(kink) 처리
- A. G. Baydin, B. A. Pearlmutter, A. A. Radul, J. M. Siskind, [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767), JMLR 18(153), 2018 — 자동 미분 개념, 수치·기호 미분과 비교, 역사(3.3절)
- D. E. Rumelhart, G. E. Hinton, R. J. Williams, [Learning representations by back-propagating errors](https://www.cs.utoronto.ca/~hinton/absps/naturebp.pdf), Nature 323, pp. 533–536, 1986 — 역전파, 대칭 깨기, Momentum
- A. Paszke 외, [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703), NeurIPS 2019 — 연산자 오버로딩 방식의 동적 그래프
- S. Tokui, K. Oono, S. Hido, J. Clayton, [Chainer: a Next-Generation Open Source Framework for Deep Learning](http://learningsys.org/papers/LearningSys_2015_paper_33.pdf), NIPS 2015 Workshop (LearningSys) — Define-by-Run
- M. Abadi 외, [TensorFlow: Large-Scale Machine Learning on Heterogeneous Distributed Systems](https://arxiv.org/abs/1603.04467), arXiv 2016 — 정적 데이터 흐름 그래프
- The Theano Development Team, [Theano: A Python framework for fast computation of mathematical expressions](https://arxiv.org/abs/1605.02688), arXiv 2016 — 2008년부터 개발된 기호 그래프 프레임워크
- R. Collobert, K. Kavukcuoglu, C. Farabet, [Torch7: A Matlab-like Environment for Machine Learning](https://ronan.collobert.com/pub/2011_torch7_nipsw.pdf), NIPS 2011 Workshop
- R. Frostig, M. J. Johnson, C. Leary, [Compiling machine learning programs via high-level tracing](https://mlsys.org/Conferences/doc/2018/146.pdf), SysML 2018 — JAX
- Y. LeCun, L. Bottou, G. B. Orr, K.-R. Müller, [Efficient BackProp](http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf), *Neural Networks: Tricks of the Trade*, Springer, 1998 — 표준편차 1/√n_in 초기화
- A. M. Saxe, J. L. McClelland, S. Ganguli, [Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120), ICLR 2014 — 직교 초기화
- S. Ioffe, C. Szegedy, [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167), ICML 2015
- D. Mishkin, J. Matas, [All you need is a good init](https://arxiv.org/abs/1511.06422), ICLR 2016 — LSUV
- H. Zhang, Y. N. Dauphin, T. Ma, [Fixup Initialization: Residual Learning Without Normalization](https://arxiv.org/abs/1901.09321), ICLR 2019
- I. Sutskever, J. Martens, G. Dahl, G. Hinton, [On the importance of initialization and momentum in deep learning](https://proceedings.mlr.press/v28/sutskever13.html), ICML 2013 — classical momentum 설명
- V. Nair, G. E. Hinton, [Rectified Linear Units Improve Restricted Boltzmann Machines](https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf), ICML 2010 — ReLU
- X. Glorot, A. Bordes, Y. Bengio, [Deep Sparse Rectifier Neural Networks](https://proceedings.mlr.press/v15/glorot11a.html), AISTATS 2011 — 깊은 신경망의 ReLU
- A. L. Maas, A. Y. Hannun, A. Y. Ng, [Rectifier Nonlinearities Improve Neural Network Acoustic Models](https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf), ICML 2013 Workshop — LeakyReLU
- MNIST: Y. LeCun, C. Cortes, C. J. C. Burges, *The MNIST database of handwritten digits*
