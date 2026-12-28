# 레이어, 손실, 학습 루프와 옵티마이저

순전파부터 파라미터 갱신까지 학습 한 걸음이 어떻게 이어지는지, SGD·Momentum·Adam이 무엇을 다르게 하는지 알 수 있다.

[← 이전: 기울기 검증](02_gradient_check.md) · [README](../README.md) · [다음: 가중치 초기화 →](04_initialization.md)

## 목차

- [사용 예시](#사용-예시)
- [레이어와 손실 함수](#레이어와-손실-함수)
- [학습 루프와 옵티마이저](#학습-루프와-옵티마이저)
- [zero_grad가 왜 필요하고 언제 하나](#zero_grad가-왜-필요하고-언제-하나)
- [SGD와 Momentum](#sgd와-momentum)
  - [원 논문에서: Momentum](#원-논문에서-momentum)
- [Adam = Momentum + RMSProp](#adam--momentum--rmsprop)
  - [원 논문에서: Adam](#원-논문에서-adam)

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

print(model(Tensor(X)).sigmoid().data.ravel())       # [0.007 0.995 0.998 0.002] ≈ 정답 [0 1 1 0]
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

## 레이어와 손실 함수

코드: `src/nn/layers.py`, `src/nn/losses.py`

| 레이어·손실 | 순전파 | 역전파의 핵심 | 숫자 예시 |
|---|---|---|---|
| Linear | y = xW + b | ∂L/∂W = xᵀ g, ∂L/∂b = Σ_행 g, ∂L/∂x = g Wᵀ | x = (1, 2), g = −0.2546 → ∂L/∂W = (−0.2546, −0.5092) |
| Softmax | sᵢ = e^{zᵢ} / Σ e^{zⱼ} | s ⊙ (g − Σ g s) | z = (2, 1, 0) → s = (0.665, 0.245, 0.090) |
| 교차 엔트로피 | −log s[정답] (배치 평균) | softmax와 합치면 **(s − one_hot) / N** | 정답 0, s = (0.665, …) → 기울기 (−0.335, 0.245, 0.090) |
| BCE with logits | softplus(z) − y z | σ(z) − y | z = 0, y = 1 → −0.5 |
| MSE | mean((p − y)²) | 2(p − y) / N | |

**Softmax 계산 확인**: z = (2, 1, 0)
- e² = 7.389, e¹ = 2.718, e⁰ = 1
- 합 = 11.107
- s = (7.389, 2.718, 1) ÷ 11.107 = (0.665, 0.245, 0.090)

**softmax 넘침 방지**: e¹⁰⁰⁰은 컴퓨터에서 무한대가 된다. 그래서 z에서 가장 큰 값을 빼고 계산한다. softmax(z − c) = softmax(z)라서 결과는 같다. (2, 1, 0)에서 2를 빼면 (0, −1, −2)이고, 확률은 똑같이 (0.665, 0.245, 0.090)이다.

**Module 구조**: `Module.parameters()`는 자기와 하위 레이어의 `Parameter`(requires_grad=True인 Tensor)를 모두 모은다. `train()` / `eval()`은 Dropout처럼 학습과 평가에서 다르게 동작하는 레이어에 모드를 알린다.

## 학습 루프와 옵티마이저

코드: `src/optim/optimizers.py`, `train_xor.py`, `train_mnist.py`

**학습 한 걸음**

```
opt.zero_grad()      ① 지난 걸음의 기울기 지우기  ← backward는 기울기를 더하므로
loss = 손실(model(x), y)   ② 순전파 (그래프가 만들어진다)
loss.backward()      ③ 역전파 (모든 파라미터의 grad가 채워진다)
opt.step()           ④ grad로 파라미터 고치기 (no_grad 안에서)
```

| 옵티마이저 | 공식 | 뜻 |
|---|---|---|
| SGD | θ ← θ − η g | 기울기 반대로 학습률만큼 곱해 이동 |
| SGD + Momentum | v ← βv + g, θ ← θ − η v | 지난 속도를 이어받는다. 같은 방향이면 빨라지고, 지그재그는 상쇄 |
| Adam | m ← β₁m + (1 − β₁)g, v ← β₂v + (1 − β₂)g², θ ← θ − η m̂ / (√v̂ + ε) | Momentum(m: 방향) + RMSProp(v: 크기) + 치우침 보정 |
| L2 (weight decay) | g ← g + λW | 손실에 (λ/2)‖W‖²를 더한 것과 같다. 가중치를 0 쪽으로 당긴다 |

**Adam 첫 걸음 숫자로 보기** (β₁ = 0.9, β₂ = 0.999, g = 10)
- m = 0.1 × 10 = 1, v = 0.001 × 100 = 0.1
- m̂ = 1 / (1 − 0.9) = 10, v̂ = 0.1 / (1 − 0.999) = 100
- m̂ / √v̂ = 10 / 10 = **1** → 정확히 η만큼 이동한다. g가 100이어도 1이다.
- 보정이 없으면 m / √v = 1 / 0.316 = 3.16이라 첫 걸음이 3배 이상 커진다.

**zero_grad를 빼먹으면**: 같은 배치로 두 번째 걸음을 하면 기울기가 2배가 된다. 걸음마다 지난 기울기가 모두 쌓여, 지금 위치의 기울기가 아니라 "지금까지 지나온 모든 위치의 기울기 합"으로 움직이게 된다. XOR(He, seed 0\~19)에서 `zero_grad()`를 빼고 100 epoch를 돌려 보면, Adam(lr 0.05)은 100 epoch 뒤 loss < 0.1인 seed가 20개에서 8개로 줄었다(중간에 한 번이라도 0.1 아래로 내려간 seed는 13개였지만, 그중 5개는 다시 올라갔다). SGD(lr 0.5)는 17개가 오히려 더 빨리 내려갔다. 쌓인 기울기가 계수 1짜리 Momentum처럼 작동했기 때문이다. 하지만 나머지 3개는 0.3 넘는 곳에서 끝났고, 중간에 loss가 81까지 튄 seed도 있었다. 즉 운이 좋으면 되지만 믿을 수 없는 학습이 된다. 직접 확인하려면 `train_xor.py`에서 `opt.zero_grad()`를 지우고 `--seed`를 바꿔 가며 돌려 본다.

## zero_grad가 왜 필요하고 언제 하나

`backward`는 기울기를 덮어쓰지 않고 **더한다**(`+=`). 한 값이 여러 경로로 쓰일 때 경로별 기울기를 합해야 하기 때문이다. 그래서 다음 걸음에서 지우지 않으면 지난 걸음의 기울기가 그대로 남아 섞인다. 예를 들어 같은 배치로 두 번 backward하면 기울기가 2배가 된다.

학습 루프의 순서는 다음과 같다.

```
opt.zero_grad()  →  loss = 손실(model(x), y)  →  loss.backward()  →  opt.step()
```

**새 backward를 하기 전에** 지우는 것이 핵심이다. 걸음 맨 앞(위 순서)이나 `step()` 바로 뒤에 해도 된다.

일부러 지우지 않고 몇 번 쌓은 뒤 한 번에 `step()`하면 큰 배치를 흉내 낼 수도 있다(gradient accumulation). 기울기를 더하는 설계라서 가능한 기법이다.

## SGD와 Momentum

`src/optim/optimizers.py`의 `SGD.step()`은 가장 단순한 갱신이다.

숫자로 먼저 보자. 가중치 w = 1.0, 기울기 g = 0.5, 학습률 η = 0.1이면 새 w는 1.0 − 0.1 × 0.5 = 0.95다. 기울기는 "손실이 커지는 쪽"을 가리키므로, 그 반대쪽으로 "기울기 × η"만큼 걷는다. 식으로는 θ ← θ − η·g다.

**Momentum**은 지금 기울기 하나 대신, 지난 기울기들을 모아 둔 v(속도)로 걷는다. 식은 v ← β·v + g, θ ← θ − η·v이고 β = 0.9를 흔히 쓴다(이 과제와 PyTorch가 같은 식이다. [비교 결과](06_pytorch_comparison.md#같은-입력으로-실제로-비교한-결과)).
- 기울기가 매번 1로 같으면 v는 1 → 1.9 → 2.71 → 3.439 → 4.0951로 커지고, 계속하면 1 / (1 − 0.9) = 10에 가까워진다. 꾸준한 방향으로는 보폭이 최대 10배까지 커진다.
- 기울기가 +1, −1로 번갈아 바뀌면 v는 1 → −0.1 → 0.91 → −0.181 → 0.8371 → −0.2466으로, 1보다 크게 흔들리지 않는다. 지그재그가 서로 상쇄된다.

(위 v 값은 v ← 0.9v + g를 `uv run python`으로 직접 계산한 것이다.)

### 원 논문에서: Momentum

**이 방법은 어디서 왔나** (원 논문에서: Rumelhart, Hinton, Williams 1986. 원전으로 꼽히는 Polyak 1964는 원문 확인 못 함)

Rumelhart 외 1986의 식 (9) Δw(t) = −ε∂E/∂w(t) + αΔw(t−1)(p.535. 서지는 [역전파 절](01_autograd.md#원-논문에서-역전파), 같은 쪽의 다른 문장은 [대칭 깨기 절](04_initialization.md#원-논문에서-대칭-깨기))는 위 v 식과 같은 모양이다. ε가 학습률 η, α가 β이고, Δw = −η·v로 놓으면 v ← α·v + g가 된다. Momentum의 원전으로 꼽히는 Polyak 1964는 원문을 구하지 못해 Sutskever 외 2013의 설명으로만 확인했다([원문을 확인하지 못한 문헌](07_papers.md#원문을-확인하지-못한-문헌)).

## Adam = Momentum + RMSProp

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

### 원 논문에서: Adam

**이 방법은 어디서 왔나** (원 논문에서: Kingma & Ba 2015)

**D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," ICLR 2015.** (확인한 사본: [arXiv 1412.6980](https://arxiv.org/abs/1412.6980))

> "Our method is designed to combine the advantages of two recently popular methods: AdaGrad (Duchi et al., 2011), which works well with sparse gradients, and RMSProp (Tieleman & Hinton, 2012)" (p.1, 초록 뒤 1절)

> "Good default settings for the tested machine learning problems are α = 0.001, β1 = 0.9, β2 = 0.999 and ϵ = 10−8." (p.2, Algorithm 1)

→ 이 과제 `Adam`의 기본값(lr 0.001, betas (0.9, 0.999), eps 1e-8)이 이 문장과 같고, 갱신 다섯 줄도 Algorithm 1과 같은 순서다([Adam = Momentum + RMSProp](#adam--momentum--rmsprop)).

---

[← 이전: 기울기 검증](02_gradient_check.md) · [README](../README.md) · [다음: 가중치 초기화 →](04_initialization.md)
