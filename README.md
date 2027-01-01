# A6-1 : AI의 속 엔진(두뇌)을 내 손으로 직접 만들어보기

> 분야: 딥러닝 · 학습시간: 80시간 · 필수

**목차**: [프로젝트 개요](#프로젝트-개요) · [실험 결과 요약](#실험-결과-요약) · [핵심 질문과 짧은 답](#핵심-질문과-짧은-답) · [공부용 문서](#공부용-문서) · [모델 아키텍처](#모델-아키텍처) · [요구 사항별 위치](#요구-사항별-위치) · [할 일](#할-일) · [모듈 구조](#모듈-구조) · [설치 방법](#설치-방법) · [실행 방법](#실행-방법) · [데이터셋](#데이터셋) · [명세에서 확인할 점](#명세에서-확인할-점)

## 프로젝트 개요

PyTorch 같은 프레임워크 없이 **NumPy만으로 작은 딥러닝 프레임워크**를 만들었다. 핵심은 **자동 미분(AutoGrad)** 엔진이다.
- 계산을 하면서 "누가 누구로부터 어떻게 만들어졌는지"를 그래프로 기억해 둔다.
- `backward()`를 부르면 그 그래프를 거꾸로 따라가며 연쇄 법칙으로 모든 값의 기울기를 구한다.

명세의 학습 흐름 「구현 → 검증 → 실험」을 그대로 따랐다.

| 단계 | 한 일 | 결과물 |
|---|---|---|
| **구현** | Tensor와 AutoGrad 엔진, 레이어 8종, 초기화 4종, 손실 4종, 옵티마이저 2종, MNIST 로더 | [`core/`](src/core/), [`nn/`](src/nn/), [`optim/`](src/optim/), [`data_utils/`](src/data_utils/) |
| **검증** | 모든 연산과 레이어의 역전파 기울기를 수치 미분과 비교 | [`gradient_check.py`](src/steps/gradient_check.py), [검증 리포트](verification_report.md) |
| **실험** | XOR, MNIST로 정상 동작 확인. Zero / Random / He (+ Xavier) 초기화 비교 | [`train_xor.py`](src/steps/train_xor.py), [`train_mnist.py`](src/steps/train_mnist.py), [`experiment_init.py`](src/steps/experiment_init.py), [실험 리포트](experiment_report.md) |

딥러닝 학습이 실패하는 원인은 대부분 눈에 보이지 않는 수식 오류나 초기 설정의 작은 차이에서 온다. 그래서 세 가지를 직접 확인했다.
1. 만든 엔진이 맞는지 기울기 검증으로 **증명**한다.
2. 잘못된 초기화가 학습을 어떻게 망가뜨리는지 **재현**한다.
3. 그 이유를 수식과 측정값으로 **설명**한다.

## 실험 결과 요약

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| Gradient Check (모든 레이어) | 상대 오차 1e-7 이하 | 44개 항목 모두 통과, 최대 **7.7e-11** ([로그](logs/gradient_check.log)) | ✅ |
| 수치 미분 ε | 1e-5 | `src/core/gradcheck.py`의 `EPS = 1e-5`, 중심차분 | ✅ |
| XOR (He Init) | 100 Epoch 내 Loss < 0.1 또는 정확도 95% 이상 | 100 epoch 뒤 loss **0.0041**, 정확도 **100%** (36 epoch에 0.1 아래, seed 0)<br>seed 20개 모두 통과 | ✅ |
| MNIST 분류 | 1 Epoch 정확도 80% 이상 | 테스트 정확도 **96.64%** (784 → 256 → 128 → 10, He, Adam, 17초) | ✅ |
| Zero Init 실패 재현 | 50 Epoch 후 Loss 감소 없음 | 50 epoch, 100 epoch 모두 **0.6931** (ln 2 그대로, seed 20개 모두)<br>MNIST도 2.30 그대로 | ✅ |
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

## 핵심 질문과 짧은 답

| 질문 | 짧은 답 | 자세히 |
|---|---|---|
| Tensor의 구조와 backward 동작은? | data(값), grad(손실에 대한 기울기), _backward(국소 미분 × 받은 기울기를 입력에 더하는 함수), _prev(입력들). backward는 그래프를 위상 정렬해 출력 쪽부터 _backward를 부른다 | [자동 미분 엔진](docs/01_autograd.md#tensor의-구조와-backward) |
| 검증 코드를 학습과 분리한 이유는? | 수치 미분은 파라미터마다 순전파 2번이라 너무 느리다(MNIST 모델이면 한 걸음에 47만 번). 공식이 맞는지는 작은 입력으로 한 번 확인하면 된다 | [검증 리포트](verification_report.md#왜-검증-코드를-학습-루프와-분리했나) |
| zero_grad는 왜, 언제? | backward는 기울기를 더하므로(+=) 지우지 않으면 지난 걸음과 섞인다. 매 걸음 backward 전에 한다 | [zero_grad](docs/03_training.md#zero_grad가-왜-필요하고-언제-하나) |
| 연쇄 법칙의 코드 구현은? | 각 연산의 _backward가 `입력.grad += out.grad × 국소 미분`. backward가 노드를 지날 때마다 국소 미분이 곱해진다 | [연쇄 법칙](docs/01_autograd.md#연쇄-법칙이-코드에서-구현되는-방식) |
| 수치 미분을 학습에 안 쓰는 이유는? | 정확하지만 느리다(2n번). 역전파는 순전파 1번 비용으로 모든 기울기를 구한다 | [기울기 검증](docs/02_gradient_check.md#수치-미분을-검증에만-쓰는-이유) |
| Zero Init의 대칭성 문제와 He의 해결은? | 같은 값에서 시작한 뉴런은 같은 기울기를 받아 영원히 같다. 무작위 초기화가 대칭을 깨고, He는 그 크기를 2/n_in으로 맞춰 신호가 유지되게 한다 | [대칭성 문제](docs/04_initialization.md#zero-init의-대칭성-문제) |
| Adam의 Momentum + RMSProp 결합은? | m(기울기 평균) = Momentum, v(기울기 제곱 평균) = RMSProp. m̂ / √v̂로 방향을 크기로 나눈다 | [Adam](docs/03_training.md#adam--momentum--rmsprop) |
| 브로드캐스팅 차원의 축소는? | 순전파에서 복사된 축은 역전파에서 그 축으로 합친다. 새로 붙은 축은 sum(axis=0), 크기 1이던 축은 sum(keepdims=True) | [브로드캐스팅](docs/01_autograd.md#브로드캐스팅된-차원의-기울기-처리) |
| He가 ReLU에 맞는 이유(수학)? | Var(z) = n_in Var(w) E[a²], ReLU가 E[a²]를 반으로. 배율 ½ n_in Var(w) = 1 → Var(w) = 2/n_in | [He 초기화](docs/04_initialization.md#he-initialization이-relu에-맞는-이유), [실험 리포트 D](experiment_report.md#d-깊은-신경망-소실과-폭주) |

## 공부용 문서

개념 설명, 숫자 예시, 원 논문 발췌, 방법의 계보는 주제별로 나눠 `docs/`에 두었다. 번호 순서대로 읽으면 앞 문서가 뒤 문서의 재료가 된다. 각 절 끝의 "원 논문에서" 단락은 그 방법이 처음 나온 논문의 문장을 그대로 옮기고, 이 과제 코드·결과와 연결한 것이다. 인용을 어떻게 확인했는지는 [관련 논문](docs/07_papers.md#관련-논문)에 있다.

실습까지 함께 하는 순서는 [추천 진행 방식](docs/01_autograd.md#추천-진행-방식)에 있고, 미리 볼 자료(A2-1)는 그 절 바로 위에 있다. **급하면** 위 [핵심 질문 표](#핵심-질문과-짧은-답) → 1의 Tensor와 브로드캐스팅 → 2의 검증 방법 → 3의 zero_grad와 Adam → 4의 He와 Zero만 읽고, 5\~7과 "원 논문에서", 계보 절은 나중에 읽는다.

| 문서 | 무엇을 알 수 있나 |
|---|---|
| [1. 자동 미분 엔진](docs/01_autograd.md) | Tensor와 계산 그래프, 연쇄 법칙, 연산별 국소 미분, 브로드캐스팅의 기울기, 자동 미분의 계보 |
| [2. 기울기 검증](docs/02_gradient_check.md) | 수치 미분과 비교하는 방법, ε을 1e-5로 두는 이유, 학습에는 쓰지 않는 이유 |
| [3. 레이어, 손실, 학습 루프와 옵티마이저](docs/03_training.md) | Linear와 손실의 기울기, zero_grad, SGD·Momentum·Adam, 코드 사용 예시 |
| [4. 가중치 초기화](docs/04_initialization.md) | He가 ReLU에 맞는 이유(수식), Zero Init의 대칭성, 초기화 기법의 계보 |
| [5. 규제와 활성화 함수 (보너스)](docs/05_regularization_activation.md) | Dropout·L2·L1·AdamW·Max-norm 비교, 활성화 함수 5종 비교 |
| [6. 실제 프레임워크(PyTorch)와 비교](docs/06_pytorch_comparison.md) | 같은 가중치로 PyTorch와 비교한 결과, 같은 점과 다른 점 |
| [7. 관련 논문과 참고 자료](docs/07_papers.md) | 원 논문 목록과 발췌 위치, 원문을 확인하지 못한 문헌 |
| [데이터셋 조사](docs/dataset_survey.md) | 구현 전에 비교한 공개 데이터셋 |
| [검증 리포트](verification_report.md), [실험 리포트](experiment_report.md) | 기울기 검증과 초기화 실험의 전체 결과 |

## 모델 아키텍처

AlexNet 논문(Krizhevsky et al., 2012)의 구조 그림처럼, 층마다 출력을 상자로 그렸다. 상자 높이는 뉴런 수의 제곱근에 비례하고, 상자 사이의 선 묶음은 완전연결(앞 층의 모든 뉴런이 다음 층의 모든 뉴런과 연결)을 뜻한다. 아래 칸의 W는 가중치 행렬 크기, 괄호는 그 층의 파라미터 수(W + b)다. 층 이름은 Input, Flatten, 은닉층은 FC(Fully Connected, 완전연결층)에 번호를 붙여 FC1, FC2로, 출력층은 역할대로 Output으로 썼다. FC는 이 프레임워크의 `nn.Linear`, PyTorch의 `nn.Linear`, Keras의 `Dense`와 같은 층이고, 출력층도 계산은 FC와 같다(가중합 + 편향 뒤에 Softmax 또는 Sigmoid). 그림은 `uv run python src/experiments/draw_architecture.py`로 다시 만든다.

**MNIST 분류 모델** (`src/steps/train_mnist.py`): 28 × 28 이미지를 784칸 한 줄로 편 뒤 256 → 128 → 10으로 줄인다. 마지막 10개는 Softmax를 거쳐 숫자 0\~9일 확률이 되고, 교차 엔트로피로 손실을 잰다. 파라미터는 235,146개이고, 그중 85%(200,960개)가 첫 층에 있다.

![MNIST 분류 모델 아키텍처](figures/arch_mnist.png)

**XOR 모델** (`src/steps/train_xor.py`): 입력 2개 → 은닉 8개(ReLU) → 출력 1개(Sigmoid). 파라미터는 33개다.

![XOR 모델 아키텍처](figures/arch_xor.png)

**실험에 쓴 모델** (`src/steps/experiment_init.py`, `src/experiments/experiment_bonus.py`): 초기화·활성화 비교는 784 → 256 → 256 → 10, Dropout·L2 비교는 과적합이 잘 나도록 더 넓은 784 → 512 → 512 → 10, 깊은 신호 실험은 은닉층 256개짜리 10층이다.

![실험에 쓴 모델 아키텍처](figures/arch_experiments.png)

## 요구 사항별 위치

과제 명세의 최종 결과물, 자가 체크리스트, 과제 목표를 기준으로 정리했다.

| 명세 요구 사항 | 확인할 곳 |
|---|---|
| 프레임워크 소스 코드 (tensor, autograd, layer, optimizer 모듈) | [`src/core/`](src/core/), [`src/nn/`](src/nn/), [`src/optim/`](src/optim/), [모듈 구조](#모듈-구조) |
| 검증 리포트: 수치 미분과 역전파 오차 검증 로그 | [verification_report.md](verification_report.md), [`logs/gradient_check.log`](logs/gradient_check.log) |
| 실험 리포트: 초기화(Zero, Random, He)별 Loss 비교 그래프와 분석 | [experiment_report.md](experiment_report.md), [`figures/init_xor_loss.png`](figures/init_xor_loss.png), [`figures/init_mnist_loss.png`](figures/init_mnist_loss.png) |
| README: 구조 설명, 설치·실행 방법, 모듈별 사용 예시 | [모듈 구조](#모듈-구조), [설치 방법](#설치-방법), [실행 방법](#실행-방법), [사용 예시](#사용-예시) |
| 학습 검증 스크립트 (XOR, MNIST) | [`src/steps/train_xor.py`](src/steps/train_xor.py), [`src/steps/train_mnist.py`](src/steps/train_mnist.py) |
| `gradient_check.py` 실행 시 모든 레이어 오차 1e-7 이하 | `uv run python src/steps/gradient_check.py` (최대 7.7e-11) |
| Zero Init 학습 실패 재현 | `uv run python src/steps/train_xor.py --init zero`, [실험 리포트 B](experiment_report.md#b-zero-init은-왜-실패하나-대칭성) |
| He Init으로 XOR 정상 동작 (Loss < 0.1 또는 정확도 95% 이상) | `uv run python src/steps/train_xor.py` (loss 0.0041, 정확도 100%) |
| 초기화 비교 그래프가 `figures/`에 있음 | [`figures/`](figures/) |
| MNIST 1 Epoch 정확도 80% 이상 | `uv run python src/steps/train_mnist.py` (96.64%) |
| 계산 그래프의 동적 생성과 순전파/역전파 | [Tensor의 구조와 backward](docs/01_autograd.md#tensor의-구조와-backward), `src/core/tensor.py`, `src/core/autograd.py` |
| 수치 미분으로 역전파를 검증하는 원리 | [수치 미분을 검증에만 쓰는 이유](docs/02_gradient_check.md#수치-미분을-검증에만-쓰는-이유), [verification_report.md](verification_report.md) |
| 초기화가 기울기 소실·폭주에 미치는 영향 | [He가 ReLU에 맞는 이유](docs/04_initialization.md#he-initialization이-relu에-맞는-이유), [Zero Init의 대칭성 문제](docs/04_initialization.md#zero-init의-대칭성-문제), [실험 리포트 D](experiment_report.md#d-깊은-신경망-소실과-폭주) |
| 연쇄 법칙의 코드 구현 | [연쇄 법칙이 코드에서 구현되는 방식](docs/01_autograd.md#연쇄-법칙이-코드에서-구현되는-방식) |
| 브로드캐스팅이 기울기 계산에 미치는 영향 | [브로드캐스팅된 차원의 기울기 처리](docs/01_autograd.md#브로드캐스팅된-차원의-기울기-처리), `src/core/autograd.py`의 `unbroadcast` |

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
- [x] 두 기울기의 상대 오차가 1e-7 이하임을 증명하는 테스트 코드를 포함한다(모든 레이어 대상). → 44개 항목, 최대 7.7e-11
- [x] 검증 스크립트(`gradient_check.py`) 실행 로그를 검증 리포트로 남긴다. → [verification_report.md](verification_report.md)

### 3. 레이어 및 초기화 전략

- [x] Linear, ReLU, Sigmoid, Softmax 레이어를 모듈화하여 구현한다. → `src/nn/layers.py`
- [x] Zero, Random(N(0, 1)), He(N(0, √(2/n_in))), Xavier(N(0, √(2/(n_in+n_out)))) 초기화를 옵션으로 제공한다. → `src/nn/init.py`, `Linear(..., init="he")`

### 4. 학습 및 최적화

- [x] SGD와 Adam 옵티마이저를 구현한다. → `src/optim/optimizers.py`
- [x] XOR 문제를 해결한다: He Init, 100 epoch, loss 0.0041, 정확도 100%.
- [x] MNIST 분류를 수행한다: 1 epoch 테스트 정확도 96.64%.
- [x] MNIST 데이터 로더를 자동 로더 없이 직접 구현한다. → `src/data_utils/mnist.py`, `src/data_utils/loader.py`
- [x] Zero/Random/He 3종(+ Xavier)으로 초기화 비교 실험을 수행한다. → `experiment_init.py`
- [x] Zero Init 실패를 재현한다: 50 epoch, 100 epoch 뒤 loss 모두 0.6931 (처음 0.6931).
- [x] 초기화 방식에 따른 Loss 감소 속도를 그래프로 시각화하고 `figures/`에 저장한다.
- [x] 초기화 실험 결과를 분석해 실험 리포트로 정리한다. → [experiment_report.md](experiment_report.md)

### 5. README 작성

- [x] 프로젝트 개요, 설치 방법, 실행 방법, 모듈 구조, 사용 예시, 실험 결과 요약 섹션을 작성한다.
- [x] `requirements.txt`를 만들고 설치 명령(`pip install -r requirements.txt`)을 적는다.

## 모듈 구조

```
codyssey_A6-1/
├── src/                                  # 코드는 모두 여기
│   ├── core/                             # 1층: Tensor와 자동 미분 (NumPy만 사용)
│   │   ├── tensor.py                     #   Tensor(data, grad, _backward), 사칙연산·행렬 곱·활성화 연산의 순전파/역전파
│   │   ├── autograd.py                   #   backward(위상 정렬 + 연쇄 법칙), unbroadcast(브로드캐스팅 기울기 합치기), no_grad
│   │   └── gradcheck.py                  #   수치 미분, 상대 오차, check_gradients
│   ├── nn/                               # 2층: 신경망 부품 (core 위에서 동작)
│   │   ├── module.py                     #   Module(parameters, zero_grad, train/eval), Parameter
│   │   ├── layers.py                     #   Linear, ReLU, Sigmoid, Softmax, Tanh, LeakyReLU, ELU, Dropout, Sequential, mlp()
│   │   ├── init.py                       #   zero, random(N(0,1)), xavier, he 초기화
│   │   └── losses.py                     #   MSE, BCE, BCE with logits, 교차 엔트로피
│   ├── optim/                            # 2층: 파라미터 갱신 (core만 사용)
│   │   └── optimizers.py                 #   SGD(+momentum), Adam, AdamW, L2·L1·Max-norm 옵션
│   ├── data_utils/                       # 데이터 준비 (NumPy + 표준 라이브러리)
│   │   ├── mnist.py                      #   MNIST 내려받기(urllib) + IDX(UBYTE) 직접 파싱(gzip, np.frombuffer)
│   │   ├── loader.py                     #   미니배치 DataLoader (섞기, 자르기)
│   │   └── toy.py                        #   XOR, 반달(make_moons)
│   ├── utils.py                          # 로그 저장 도우미
│   ├── steps/                            # 3층: 과제가 요구한 검증과 실험
│   │   ├── gradient_check.py             #   검증 스크립트
│   │   ├── train_xor.py                  #   XOR 학습 검증
│   │   ├── train_mnist.py                #   MNIST 학습 검증
│   │   └── experiment_init.py            #   초기화 비교 실험
│   └── experiments/                      # 3층: 보너스, 추가 비교, 설명 그림
│       ├── experiment_bonus.py           #   보너스 실험 (정규화, 활성화)
│       ├── experiment_regularization.py  #   규제 종류별 비교 (L2, L1, AdamW, Max-norm, Dropout)
│       ├── compare_pytorch.py            #   PyTorch와 같은 가중치로 비교 (PyTorch는 비교 때만 설치)
│       ├── draw_architecture.py          #   모델 아키텍처 그림 (figures/arch_*.png)
│       ├── draw_activations.py           #   활성화 함수 모양·미분 그림 (figures/activations.png)
│       └── draw_lineage.py               #   계보 그림 2장 (figures/lineage_*.png)
├── verification_report.md      # 검증 리포트
├── experiment_report.md        # 실험 리포트
├── figures/                    # 모델 구조 그림, 초기화·보너스 실험 그래프, 계보 그림
├── logs/                       # 각 스크립트의 실행 로그
├── data/                       # 내려받은 MNIST (git에서 제외)
├── docs/                       # 공부용 문서 01~07, 데이터셋 조사, 발표 슬라이드
├── setup.sh            # 준비 스크립트 (source ./setup.sh)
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

## 설치 방법

Python 3.10 이상에서 동작한다. 의존성은 NumPy(구현)와 Matplotlib(그래프)뿐이다.

**한 번에 준비하기 (Mac의 zsh·bash)**: 저장소 맨 위 폴더에서 실행한다.

```bash
source ./setup.sh
```

[setup.sh](setup.sh)는 [CabinMacSetupFile](https://github.com/Rara-rookie/CabinMacSetupFile)을 `~/.cache/codyssey`에 클론하고, 그 안의 `uv.sh`로 [uv](https://docs.astral.sh/uv/)를 활성화한 뒤 `uv sync --locked`로 라이브러리를 설치한다. uv가 없으면 관리자 권한 없이 `~/.local/bin`에 설치한다. Python은 `.python-version`에 적힌 버전을 uv가 받는다. 터미널 설정을 바꾸므로 `bash`가 아니라 `source`로 실행한다. 준비가 끝나면 이 문서의 `uv run ...` 명령을 그대로 쓴다. 새 터미널을 열어 `uv`를 찾지 못하면 같은 명령을 다시 실행한다.

`uv.sh`는 Python 3.12와 그 pip도 준비하고, 현재 터미널에 바탕 화면으로 가는 별칭 `d`를 만든다. 잠시 꺼 둔 `python`·`pip` 별칭은 `source ./setup.sh off`로 되돌린다.

pip을 쓰면 가상 환경을 먼저 만든다.

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

uv가 이미 있으면 아래 명령만으로 가상 환경 생성과 설치를 한 번에 한다.

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgomp1`은 병렬 계산용이다. 선택 비교 `uv run --with torch ...`에는 `--index https://download.pytorch.org/whl/cpu`를 붙여야 GPU용 패키지를 받지 않는다.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgomp1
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
| 1 | `uv run python src/steps/gradient_check.py` | 모든 연산·레이어의 기울기 검증. 실패하면 종료 코드 1 | 1초 | `logs/gradient_check.log` |
| 2 | `uv run python src/steps/train_xor.py` | He Init으로 XOR 학습 (100 epoch) | 1초 | `logs/train_xor_he.log` |
| 3 | `uv run python src/steps/train_xor.py --init zero` | Zero Init 실패 재현 | 1초 | `logs/train_xor_zero.log` |
| 4 | `uv run python src/steps/train_mnist.py` | MNIST 1 epoch 학습. 처음 실행하면 데이터(약 11.6MB)를 `data/mnist/`에 받는다 | 20초 | `logs/train_mnist.log` |
| 5 | `uv run python src/steps/experiment_init.py` | 초기화 비교 실험 4가지 | 1분 | `logs/experiment_init.log`, `figures/init_*.png` |
| 6 | `uv run python src/experiments/experiment_bonus.py` | (보너스) Dropout·L2, 활성화 함수 비교 | 7\~8분 | `logs/experiment_bonus.log`, `figures/bonus_*.png` |
| 7 | `uv run python src/experiments/draw_architecture.py` | 모델 아키텍처 그림 3장 | 몇 초 | `figures/arch_*.png` |
| 8 | `uv run --with torch python src/experiments/compare_pytorch.py` | (선택) PyTorch와 같은 가중치로 값·속도 비교. PyTorch는 이때만 설치 | 1분 | `logs/compare_pytorch.log` |
| 9 | `uv run python src/experiments/draw_activations.py` | 활성화 함수 모양과 미분 그림 | 몇 초 | `figures/activations.png` |
| 10 | `uv run python src/experiments/experiment_regularization.py` | (보너스) 규제 7종 비교, 세기는 검증 데이터로 선택 | 15분 | `logs/experiment_regularization.log`, `figures/reg_*.png` |
| 11 | `uv run python src/experiments/draw_lineage.py` | 자동 미분·프레임워크 계보, 초기화 계보 그림 | 몇 초 | `figures/lineage_*.png` |

시간은 이 저장소의 로그를 만든 컴퓨터 기준이다(예: MNIST 1 epoch는 `logs/train_mnist.log`에 17.2초, 보너스의 정규화 실험 네 개만 합해 370초).

스크립트는 실행할 때마다 `logs/`의 해당 파일을 새로 쓴다. `train_mnist.py`를 기본값(He, Adam)이 아닌 옵션으로 돌리면 `logs/train_mnist_zero_adam.log`처럼 옵션 이름이 붙은 파일에 따로 쓰고, `train_xor.py`는 `--init`마다 파일이 나뉜다. 시연한 뒤 커밋된 로그로 되돌리려면 `git checkout logs/`를 실행한다.

**옵션 예시**

```bash
uv run python src/steps/train_xor.py --init random --optimizer sgd --lr 0.5 --seed 3
```

```bash
uv run python src/steps/train_mnist.py --epochs 3 --init xavier --optimizer sgd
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

## 사용 예시

아래 코드는 `src/` 폴더 안에서 실행한다(`cd src` 후 `uv run python`).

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

손 계산 확인과 기울기 검증 예제: [docs/03_training.md](docs/03_training.md#사용-예시)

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
| **Zero Init "Loss 감소 없음"의 판정** | 처음 loss와 50·100 epoch 뒤 loss를 비교해 출력한다. 실제 변화는 정확히 0이다 |
| **리포트 파일 이름**: 명세는 검증 리포트와 실험 리포트를 요구하지만 파일 이름은 정하지 않았다 | `verification_report.md`, `experiment_report.md`로 이름 붙여 맨 위 폴더에 두었다 |
