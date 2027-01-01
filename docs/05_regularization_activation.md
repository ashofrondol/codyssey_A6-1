# 규제와 활성화 함수 (보너스)

Dropout·L2 같은 규제가 과적합을 줄이는 방식과, 활성화 함수마다 모양과 쓰임이 어떻게 다른지 알 수 있다.

[← 이전: 가중치 초기화](04_initialization.md) · [README](../README.md) · [다음: 실제 프레임워크(PyTorch)와 비교 →](06_pytorch_comparison.md)

## 목차

- [핵심 공식 모음](#핵심-공식-모음)
- [보너스 과제](#보너스-과제)
  - [보너스 1. Dropout 및 Regularization](#보너스-1-dropout-및-regularization)
  - [보너스 2. 다양한 활성화 함수 구현](#보너스-2-다양한-활성화-함수-구현)

## 핵심 공식 모음

코드: `src/nn/layers.py`의 `Dropout`, `src/optim/optimizers.py`의 `weight_decay` · 실험: `experiment_bonus.py`

| 개념 | 공식 | 뜻 |
|---|---|---|
| 과적합 | 학습 정확도 ≫ 테스트 정확도 | 학습 데이터를 외웠다. 1,000장 실험에서 100% vs 90.6% |
| Inverted Dropout (학습) | 확률 p로 0, 남은 값은 ÷ (1 − p) | p = 0.5 → 남은 뉴런 ×2. 기댓값은 그대로 |
| Dropout (평가) | 그대로 통과 | 학습 때 미리 키워 두었으므로 아무것도 안 해도 된다 |
| L2 | 손실 + (λ/2)‖W‖² → 기울기 + λW | 큰 가중치에 벌점. 편향에는 걸지 않는다 |
| AdamW | 감쇠를 Adam 계산 밖에서 θ ← θ − ηλθ | Adam + L2는 감쇠가 √v̂로 나눠져 약해진다 (이 저장소 실험에서 효과 +0.3%p) |

| 활성화 | 식 | 미분 | MNIST 1 epoch (SGD) |
|---|---|---|---|
| Sigmoid | 1/(1 + e⁻ˣ) | σ(1 − σ), 최대 0.25 | 75.97% (기울기 소실) |
| Tanh | (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ) | 1 − tanh², 최대 1 | 92.10% |
| ReLU | max(0, x) | 0 또는 1 | **93.94%** |
| LeakyReLU | x (x > 0), 0.01x | 1 또는 0.01 | 93.91% |
| ELU | x (x > 0), α(eˣ − 1) | 1 또는 αeˣ | 92.48% |

## 보너스 과제

### 보너스 1. Dropout 및 Regularization

- [x] 학습 시와 테스트 시의 동작이 다른 Dropout 레이어(Inverted Dropout)를 구현한다. → `src/nn/layers.py`의 `Dropout`, `model.train()` / `model.eval()`
- [x] L2 Regularization(Weight Decay)을 옵티마이저에 추가한다. → `SGD(..., weight_decay=)`, `Adam(..., weight_decay=)`
- [x] 과적합 억제 효과를 확인한다. → [실험 리포트 보너스 1](../experiment_report.md#보너스-1-dropout과-l2-정규화)

![정규화 비교](../figures/bonus_regularization.png)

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

![L1과 L2 벌점의 모양](../figures/reg_penalty_shapes.png)

| 규제 | 식 (이 프레임워크 옵션) | 하는 일 | 숫자 예시 |
|---|---|---|---|
| **L2** | 손실 + (λ/2)Σw² → 기울기에 λw 더함 (`weight_decay=λ`) | 큰 가중치일수록 세게 0 쪽으로 끈다. 0에는 닿지 않고 작아지기만 한다 | λ = 1, 학습률 0.1이면 w = 1이 매 걸음 10%씩 줄어 1 → 0.9 → 0.81 → … (위 그림 오른쪽) |
| **L1** | 손실 + λΣ\|w\| → 기울기에 λ·sign(w) 더함 (`l1=λ`) | 가중치 크기와 상관없이 **같은 힘**으로 끈다. 작은 가중치는 정확히 0이 된다(희소) | 같은 조건에서 w = 1이 매 걸음 0.1씩 줄어 10걸음 만에 정확히 0 |
| **AdamW** | 기울기에 섞지 않고 매 걸음 w ← (1 − ηλ)w (`AdamW(weight_decay=λ)`) | Adam이 기울기를 나누는 과정과 상관없이 **모든 가중치를 같은 비율**로 줄인다 | η = 0.001, λ = 1이면 매 걸음 0.1%씩. 1,600걸음 뒤 0.999¹⁶⁰⁰ ≈ 0.20배 |
| **Max-norm** | 갱신 뒤 뉴런 하나로 들어오는 가중치 길이 ‖w‖가 c를 넘으면 c로 줄임 (`max_norm=c`) | 평소에는 아무것도 안 하다가, 한 뉴런의 가중치가 너무 커질 때만 막는다 | c = 1.5, 길이 2.0인 뉴런은 모든 가중치에 0.75를 곱해 길이 1.5로 |
| **Dropout** | 학습 때 뉴런을 확률 p로 끄고 남은 것을 1/(1 − p)배 (`Dropout(p)`) | 어느 뉴런도 다른 뉴런에 기댈 수 없게 해 함께 외우는 것을 막는다 | p = 0.5면 매 걸음 뉴런 512개 중 약 256개만 일한다 |
| **조기 종료** | 검증 정확도가 가장 높았던 epoch의 모델을 쓴다 | 외우기 시작하기 전에 멈춘다 | 아래 실험의 "검증 최고 epoch" |

**비교 실험** (`src/experiments/experiment_regularization.py`, [로그](../logs/experiment_regularization.log)): 위 보너스 실험과 같은 조건(MNIST 1,000장, 784 → 512 → 512 → 10, Adam lr 0.001, 100 epoch, seed 0)에서 규제마다 세기를 3\~4가지로 바꿔 학습했다. 세기는 테스트가 아니라, 학습에 쓰지 않은 MNIST 학습 이미지 10,000장(검증 데이터)의 정확도로 골랐다.

| 규제 | 시도한 세기 | 검증으로 고른 값 | 테스트 정확도 | 규제 없음 대비 | 학습-테스트 차이 | FC1 가중치 중 \|w\| < 0.001 |
|---|---|---|---|---|---|---|
| 없음 | - | - | 90.59% | - | 9.4%p | 1.5% |
| L2 (Adam) | 1e-4, 1e-3, 1e-2 | 1e-3 | 90.90% | +0.31%p | 9.1%p | 48.5% |
| L1 (Adam) | 1e-5, 1e-4, 1e-3 | 1e-5 | 91.20% | +0.61%p | 8.8%p | 56.4% |
| AdamW | 0.01, 0.1, 1 | 1 | 90.81% | +0.22%p | 9.2%p | 6.3% |
| Max-norm | 1, 1.5, 2, 3 | 1.5 | 90.72% | +0.13%p | 9.3%p | 1.5% |
| Dropout | 0.5 | 0.5 | **91.41%** | **+0.82%p** | 8.6%p | 1.4% |
| Dropout + Max-norm | c = 1, 1.5 | 1.5 | 91.24% | +0.65%p | 8.8%p | 1.5% |

![규제별 테스트 정확도와 과적합 차이](../figures/reg_curves.png)

![규제별 첫 층 가중치 분포](../figures/reg_weights.png)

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

**이 과제 결과와 연결**: 보너스 실험에서 Dropout 0.5는 테스트 정확도를 90.59% → 91.41%로 올리고, 학습-테스트 차이를 9.4%p → 8.6%p로 줄였다([실험 리포트](../experiment_report.md#보너스-1-dropout과-l2-정규화)). 학습 데이터가 1,000장뿐이라 논문만큼 큰 효과는 아니었지만 방향은 같다.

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
- 이 과제는 L2를 **가중치 행렬에만** 걸고 편향에는 걸지 않는다(`src/optim/optimizers.py`의 `_grad`, 2차원 이상만). 편향은 모델의 복잡도(입력에 얼마나 민감한가)에 거의 영향을 주지 않기 때문에 흔히 이렇게 한다. PyTorch는 기본으로 편향에도 걸어서 결과가 달라진다([실제 프레임워크와 비교](06_pytorch_comparison.md#실제-프레임워크pytorch와-비교)).

L1 벌점의 원전인 Tibshirani 1996(Lasso)은 원문을 받지 못해 요약만 [원문을 확인하지 못한 문헌](07_papers.md#원문을-확인하지-못한-문헌)에 적었다.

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
| (참고) 이 과제 | `src/steps/train_mnist.py` | FC 784-256-128-10, Adam, **1 epoch** | 3.36% (정확도 96.64%) |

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

![활성화 함수 비교](../figures/bonus_activations.png)

MNIST 1 epoch(SGD)의 테스트 정확도는 다음과 같다.
- ReLU 93.94%, LeakyReLU 93.91%, ELU 92.48%, Tanh 92.10%
- Sigmoid는 75.97%로 크게 뒤졌다. 미분이 최대 0.25라 층을 지날 때마다 기울기가 줄기 때문이다(기울기 소실).

#### 활성화 함수의 모양과 쓰임

![활성화 함수의 모양과 미분](../figures/activations.png)

실선이 함수, 점선이 미분이다. 미분은 손으로 쓴 식이 아니라 이 프레임워크의 `backward()`로 구한 값이다(`uv run python src/experiments/draw_activations.py`).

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

**이 과제 실험 결과와 연결** (MNIST 784 → 256 → 256 → 10, SGD 1 epoch, [로그](../logs/experiment_bonus.log)):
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

→ ReLU는 0에서 꺾여 미분이 없는데도 Tanh보다 낫거나 같다는 보고다. 이 논문 Table 1(p.320, 3층, 사전 학습 없음)의 MNIST 테스트 오류는 ReLU 1.43%, Tanh 1.57%, Softplus 1.77%였다. 이 과제 1 epoch 실험도 순서가 같았다(ReLU 93.94% > Tanh 92.10%). 0에서 미분이 없는 문제는 이 과제에서 x = 0일 때 미분을 0으로 정해 처리하고, 기울기 검증에서는 0 근처 입력을 피한다([검증 리포트](../verification_report.md)).

**A. L. Maas, A. Y. Hannun, A. Y. Ng, "Rectifier Nonlinearities Improve Neural Network Acoustic Models," ICML 2013 Workshop.** (확인한 사본: [Stanford 저자 사본](https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf))

> "The leaky rectified linear function (LReL) has a non-zero gradient over its entire domain, unlike the standard ReL function." (p.2)

→ 논문의 식 (3)이 음수 쪽에 0.01을 곱하는 형태다. 이 과제 `LeakyReLU(slope=0.01)`의 기본값이 여기서 왔다.

**D.-A. Clevert, T. Unterthiner, S. Hochreiter, "Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)," ICLR 2016.** (확인한 사본: [arXiv 1511.07289](https://arxiv.org/abs/1511.07289))

> "In contrast to ReLUs, ELUs have negative values which allows them to push mean unit activations closer to zero like batch normalization but with lower computational complexity." (p.1, 초록)

→ [활성화 함수 표](#활성화-함수의-모양과-쓰임)의 ELU 설명("출력 평균이 0에 가까워진다")의 출처다.

---

[← 이전: 가중치 초기화](04_initialization.md) · [README](../README.md) · [다음: 실제 프레임워크(PyTorch)와 비교 →](06_pytorch_comparison.md)
