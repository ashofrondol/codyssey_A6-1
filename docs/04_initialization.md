# 가중치 초기화

가중치를 처음에 어떤 값으로 두느냐가 왜 학습의 성패를 가르는지, He 초기화가 왜 ReLU에 맞는지 알 수 있다. 실험 결과는 [실험 리포트](../experiment_report.md)에 있다.

[← 이전: 레이어, 손실, 학습 루프와 옵티마이저](03_training.md) · [README](../README.md) · [다음: 규제와 활성화 함수 (보너스) →](05_regularization_activation.md)

## 목차

- [초기화 네 가지 한눈에 보기](#초기화-네-가지-한눈에-보기)
- [He Initialization이 ReLU에 맞는 이유](#he-initialization이-relu에-맞는-이유)
  - [원 논문에서: 가중치 초기화](#원-논문에서-가중치-초기화)
- [Zero Init의 대칭성 문제](#zero-init의-대칭성-문제)
  - [원 논문에서: 대칭 깨기](#원-논문에서-대칭-깨기)
- [초기화 기법 계보: 이 과제의 방법은 어디쯤인가](#초기화-기법-계보-이-과제의-방법은-어디쯤인가)

## 초기화 네 가지 한눈에 보기

코드: `src/nn/init.py` · 문서: [experiment_report.md](../experiment_report.md)

| 초기화 | 분포 | n_in = 784일 때 표준편차 | 맞는 활성화 |
|---|---|---|---|
| Zero | 모두 0 | 0 | 없음 (대칭이 안 깨짐) |
| Random | N(0, 1) | 1 | 없음 (넓은 층에서 폭주) |
| Xavier | N(0, √(2/(n_in + n_out))) | √(2/1040) = 0.044 (n_out = 256) | Sigmoid, Tanh |
| He | N(0, √(2/n_in)) | √(2/784) = 0.051 | ReLU |

**층 하나를 지날 때 신호 크기**

```math
\mathrm{Var}(z) = n_{\text{in}} \cdot \mathrm{Var}(w) \cdot E[a^2], \qquad \text{ReLU 뒤: } E[a^2] = \tfrac{1}{2}\mathrm{Var}(z_{\text{이전}})
```

→ 층마다 **½ · n_in · Var(w)** 배. 이것이 1이면 신호가 유지된다 → Var(w) = 2/n_in (He).

**숫자로 확인** (폭 256인 10층)

| 초기화 | 층마다 배율 (표준편차) | 10층 뒤 | 측정 |
|---|---|---|---|
| Random | √(½ × 256 × 1) = 11.3 | 11.3⁹ ≈ 3e9배 (폭주) | 약 12배씩 |
| Xavier | √(½ × 256 × 1/256) = 0.71 | 0.71⁹ ≈ 0.04배 (소실) | 약 0.75배씩 |
| He | √(½ × 256 × 2/256) = 1 | 그대로 | 약 1.06배씩 |

**Zero Init의 대칭성**: 모든 뉴런이 같은 값에서 시작하면 같은 입력을 받아 같은 출력을 내고, 같은 기울기를 받아 똑같이 바뀐다. 뉴런 8개가 끝까지 복사본이라 뉴런 1개와 같다. 무작위 초기화가 "대칭 깨기"를 한다. 편향은 0이어도 된다(가중치가 이미 다르므로).

**공부 포인트**: `uv run python src/steps/train_xor.py --init zero`와 `--init he`를 돌려 첫 층 가중치를 비교한다. `figures/init_zero_symmetry.png`의 가운데 그림(모든 가중치를 0.5로 시작, 뉴런 8개의 색이 끝까지 같다)이 대칭성이다.

**어디서 온 방법인가**: Rumelhart 외 1986(대칭 깨기) → LeCun 외 1998(표준편차 1/√n_in) → Glorot & Bengio 2010(Xavier) → He 외 2015(He)로 이어진 흐름과 원 논문 문장은 아래 [초기화 계보 절](#초기화-기법-계보-이-과제의-방법은-어디쯤인가)과 [원 논문 발췌(가중치 초기화)](#원-논문에서-가중치-초기화)에 있다.

## He Initialization이 ReLU에 맞는 이유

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

유도 과정과 그래프는 [실험 리포트 D](../experiment_report.md#d-깊은-신경망-소실과-폭주)에 있다.

### 원 논문에서: 가중치 초기화

**이 방법은 어디서 왔나** (원 논문에서: LeCun 외 1998, Glorot & Bengio 2010, He 외 2015)

**Y. LeCun, L. Bottou, G. B. Orr, K.-R. Müller, "Efficient BackProp," in *Neural Networks: Tricks of the Trade*, Springer, 1998.** (확인한 사본: [LeCun 홈페이지 PDF](http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf))

> "weights should be randomly drawn from a distribution (e.g. uniform) with mean zero and standard deviation σw = m^(−1/2) where m is the fan-in" (PDF p.13, 4.6절)

→ "입력이 m개면 가중치 표준편차를 1/√m로" 하라는 규칙이다. 입력 256개면 1/16 = 0.0625. 이 과제의 Random Init(표준편차 1)은 이 규칙보다 16배 크고, 그래서 MNIST 첫 배치 loss가 1600까지 튀었다([실험 리포트 C](../experiment_report.md#c-mnist-층이-넓으면-초기화-크기가-중요해진다)).

**X. Glorot, Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," AISTATS 2010, pp. 249–256.** (확인한 사본: [PMLR](https://proceedings.mlr.press/v9/glorot10a.html))

> "As a compromise between these two constraints, we might want to have ∀i, Var[W^i] = 2/(n_i + n_(i+1))" (p.253, 식 12)

→ 순전파 신호를 지키려면 Var = 1/n_in, 역전파 기울기를 지키려면 Var = 1/n_out이 필요하다. 둘 다 맞출 수는 없어서 평균을 낸 것이 Xavier다. 논문은 이 분산을 균등분포 U[−√6/√(n_in + n_out), +√6/√(n_in + n_out)](식 16)로 구현했다. 이 과제의 `xavier_normal`은 같은 분산을 정규분포로 뽑는다.

> "The standard initialization that we have used (eq.1) gives rise to variance with the following property: nVar[W] = 1/3" (p.253)

→ 당시 "표준" 초기화 U[−1/√n, 1/√n]은 분산이 1/(3n)이라, 층을 지날 때마다 신호가 줄어든다. 지금 PyTorch `nn.Linear`의 기본 초기화가 바로 이 U(−1/√n_in, 1/√n_in)이다([비교 표](06_pytorch_comparison.md#무엇이-같고-무엇이-다른가)).

**K. He, X. Zhang, S. Ren, J. Sun, "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification," ICCV 2015.** (확인한 사본: [arXiv 1502.01852](https://arxiv.org/abs/1502.01852))

> "Its derivation is based on the assumption that the activations are linear. This assumption is invalid for ReLU and PReLU." (p.3, 2.2절)

> "This leads to a zero-mean Gaussian distribution whose standard deviation (std) is √(2/n_l). This is our way of initialization. We also initialize b = 0." (p.4, 식 10 아래)

→ Xavier는 활성화가 직선(선형)이라고 가정했는데 ReLU는 음수를 0으로 지우므로 맞지 않는다. 지워진 절반을 보충하려고 분산을 2배(2/n_in)로 한 것이 He다. 이 과제 `he_normal`은 이 식 그대로이고 편향도 0으로 둔다.

> "When there are L layers, the std will be 1/√(2^L) of our derived std." (p.5)

→ Xavier로 ReLU 층 L개를 쌓으면 신호가 (1/√2)^L배로 준다는 예측이다. 이 과제 실험 D(784 → 256 × 10층)에서 10층 활성값 표준편차가 He 0.454, Xavier 0.0174로 약 26배 차이 났다. 예측 √(2¹⁰) = 32배와 같은 크기다(첫 층은 784 → 256이라 식이 조금 다르다).

## Zero Init의 대칭성 문제

모든 가중치가 같은 값이면 은닉 뉴런 8개가 같은 값을 내고, 역전파에서도 같은 기울기를 받아 똑같이 바뀐다.
- 몇 걸음이 지나도 8개는 서로 복사본이고, 뉴런이 1개인 것과 같아서 XOR을 풀 수 없다. 모든 가중치를 0.5로 시작한 실험에서, 가중치는 움직였지만 뉴런 사이의 차이는 끝까지 0이었다.
- 그 값이 0이면 더 심하다. ReLU는 출력이 0이라 모든 가중치의 기울기가 0이고, 아무것도 움직이지 않는다.

He 같은 무작위 초기화는 뉴런마다 다른 값에서 시작해 이 대칭을 깬다.

`uv run python src/steps/train_xor.py --init zero`로 직접 확인할 수 있다. 실행하면 100 epoch 동안 loss가 0.6931에서 전혀 변하지 않고, 첫 층 가중치가 끝까지 모두 0으로 남는다.

### 원 논문에서: 대칭 깨기

**이 방법은 어디서 왔나** (원 논문에서: Rumelhart, Hinton, Williams 1986. 서지는 [역전파 절](01_autograd.md#원-논문에서-역전파))

> "To break symmetry we start with small random weights." (p.535)

→ 이 과제 Zero Init 실험의 결론과 같다. 같은 쪽의 식 (9) Δw(t) = −ε∂E/∂w(t) + αΔw(t−1)는 지금의 Momentum이고, 그림 4 설명에는 가중치를 매번 0.2%씩 줄이는 "weight-decay"도 나온다. 1986년 논문 하나에 역전파, 무작위 초기화, Momentum, weight decay가 모두 들어 있다.

## 초기화 기법 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: "가중치를 처음에 어떤 값으로 둘까"라는 문제를 예전에는 어떻게 풀었고, 이 과제가 비교한 Zero / Random / Xavier / He가 그 흐름의 어디에 있는지.

![가중치 초기화 기법 계보](../figures/lineage_init.png)

*그림: 위 네 줄은 발표 연도 순서(2005년 이후는 1년을 3배 너비로 그림), 맨 아래 줄은 이 과제가 비교한 4종이다(가로 위치는 연결선을 보이려고 둔 것이고 연도와 상관없다). 빨간 테두리 + 굵은 글씨가 이 과제가 쓰거나 비교한 기법이다. "2006\~ 비지도 층별 사전 학습"은 Glorot & Bengio 2010 초록과 Saxe 외 2014가 비교 대상으로 언급한 흐름이고, 그 원 논문은 확인하지 못했다. 그림은 `uv run python src/experiments/draw_lineage.py`로 다시 만든다.*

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

**이 과제 결과와 연결** ([`logs/experiment_init.log`](../logs/experiment_init.log)):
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

---

[← 이전: 레이어, 손실, 학습 루프와 옵티마이저](03_training.md) · [README](../README.md) · [다음: 규제와 활성화 함수 (보너스) →](05_regularization_activation.md)
