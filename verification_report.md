# 검증 리포트 (Verification Report)

이 리포트는 역전파로 구한 기울기(해석적 기울기)가 맞는지, 수치 미분으로 구한 기울기와 비교해 확인한 결과다.

- 실행: `uv run python src/steps/gradient_check.py`
- 실행 로그 원본: [`logs/gradient_check.log`](logs/gradient_check.log)
- 코드: [`gradient_check.py`](src/steps/gradient_check.py), [`src/core/gradcheck.py`](src/core/gradcheck.py)

## 결론

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| 수치 미분 공식 | [f(x+ε) − f(x−ε)] / (2ε), ε = 1e-5 | `src/core/gradcheck.py`의 `numerical_gradient`, `EPS = 1e-5` | ✅ |
| 상대 오차 | 모든 레이어 1e-7 이하 | 44개 항목 모두 통과, 가장 큰 오차 **7.7e-11** | ✅ |
| 대상 | 모든 레이어 | 필수: Linear, ReLU, Sigmoid, Softmax<br>보너스: Tanh, LeakyReLU, ELU, Dropout<br>그 밖에: 사칙연산, 행렬 곱, 브로드캐스팅, 손실 4종, 전체 MLP | ✅ |
| 버그를 잡는가 | (추가 확인) | 일부러 틀린 미분 2개를 넣으면 상대 오차 0.45, 0.47로 FAIL | ✅ |

가장 큰 오차 7.7e-11은 기준 1e-7보다 **1,000배 이상 작다.** 남은 오차는 두 가지뿐이다.
- 수치 미분 자체의 근사 오차(ε² 정도, 1e-10 수준)
- 컴퓨터 반올림 오차

따라서 역전파 공식은 맞다고 볼 수 있다.

## 어떻게 검증했나

### 1. 두 가지 방법으로 같은 기울기를 구한다

| | 해석적 기울기 (역전파) | 수치 기울기 (중심차분) |
|---|---|---|
| 방법 | 각 연산의 미분 공식을 연쇄 법칙으로 곱한다 | x를 ±ε 움직여 손실이 얼마나 변하나 본다 |
| 계산량 | 순전파 1번 + 역전파 1번 | 원소 하나당 순전파 2번. 파라미터 n개면 2n번 |
| 약점 | 공식을 하나라도 틀리면 조용히 틀린 값이 나온다 | 느리다. ε이 너무 크면 근사 오차, 너무 작으면 반올림 오차가 커진다 |

수치 미분은 공식을 쓰지 않으므로 "틀린 공식"이 끼어들 수 없다. 그래서 정답지로 쓴다.

### 2. 상대 오차로 비교한다

```math
\text{relative error} = \frac{\lVert g_{\text{analytic}} - g_{\text{numerical}} \rVert}{\lVert g_{\text{analytic}} \rVert + \lVert g_{\text{numerical}} \rVert}
```

절대 오차(그냥 뺀 값)는 기울기 크기에 따라 의미가 달라져서 하나의 기준을 정할 수 없다. 예를 들어 차이가 0.001이면, 기울기가 1000일 때는 매우 정확한 것이고 0.01일 때는 10%나 틀린 것이다. 전체 크기로 나누면 "몇 자리까지 맞나"를 같은 눈금으로 볼 수 있다.

### 3. 검증이 의미 있도록 조건을 맞춘다

- **손실은 Σ(출력 ⊙ R)**: 출력에 무작위 가중치 R을 곱해 더한다. 그냥 Σ 출력을 쓰면 Softmax처럼 출력 합이 항상 1인 레이어는 기울기가 정확히 0이 된다. 그러면 미분 공식이 틀려도 통과해 버린다.
- **입력 x의 기울기도 확인한다**: 역전파는 각 레이어가 앞 레이어로 넘기는 기울기(∂L/∂x)로 이어진다. 파라미터만 확인하면 이 연결이 틀린 것을 놓친다.
- **ReLU 계열은 꺾인 점을 피한다**: ReLU는 x = 0에서 꺾여 미분이 정의되지 않는다. x가 0 근처(|x| < ε)이면 x + ε과 x − ε이 꺾인 점 양쪽에 걸쳐, 수치 미분이 0과 1의 중간값을 낸다. 그래서 입력을 |x| ≥ 0.1로 만든다.
- **편향에 0이 아닌 값을 넣는다**: 편향이 0이면 일부 계산이 우연히 맞아 보일 수 있다.
- **float64로 계산한다**: float32는 유효숫자가 약 7자리라 1e-7 기준을 판정할 수 없다. 반올림 오차만으로 1e-4 정도가 생긴다.
- **Dropout은 같은 마스크를 쓴다**: 매번 같은 시드로 마스크를 만든다. 그래야 수치 미분의 f(x+ε)와 f(x−ε)가 같은 뉴런을 끈 상태에서 비교된다.
- **브로드캐스팅을 따로 확인한다**: (4, 3) + (3,), (4, 3) − (4, 1)처럼 모양이 다른 덧셈·뺄셈·곱셈·나눗셈을 따로 검사한다. 늘어난 축의 기울기를 합쳐 원래 모양으로 되돌리는지(`src/core/autograd.py`의 `unbroadcast`) 확인하기 위해서다.
- **같은 값을 두 번 쓰는 경우도 확인한다**: A*A + A처럼 한 값이 여러 경로로 출력에 영향을 주면, 기울기를 경로마다 **더해야** 한다. backward가 기울기를 덮어쓰지 않고 `+=`로 더하는지 확인한다.

### 4. 대조 실험: 검사기가 실제로 버그를 잡는가

검증 코드가 항상 Pass만 낸다면 아무 의미가 없다. 그래서 흔한 실수 두 가지를 일부러 넣었다.

| 넣은 버그 | 상대 오차 | 판정 |
|---|---|---|
| Sigmoid의 미분을 σ(1 − σ) 대신 σ로 씀 | 0.45 | FAIL (버그를 잡음) |
| Linear 편향의 기울기를 배치 N개 행의 합 대신 첫 행만 씀 (브로드캐스팅 처리 누락) | 0.47 | FAIL (버그를 잡음) |

정상 구현의 오차(1e-11 수준)와 버그가 있을 때의 오차(0.45 수준)는 10자리 이상 차이가 난다. 그래서 1e-7 기준으로 확실히 구별된다.

## 처음 검사가 놓친 오류: z = 0

처음에는 43개 항목이 모두 통과했지만, BCE with logits에 오류가 하나 남아 있었다. 로짓 z가 **정확히 0**일 때 기울기가 σ(0) − y가 아니라 −y로 나왔다.

- **원인**: softplus를 ReLU 여러 개를 조립해 만들었다. softplus는 매끄러운 함수지만, 조립에 쓴 ReLU는 0에서 기울기를 0으로 정한다. 그래서 z = 0에서 σ(0) = 0.5가 사라졌다.
- **왜 놓쳤나**: 검사에 쓴 z가 무작위 수라 정확히 0이 되는 일이 없었다.
- **실제 영향**: 편향을 0으로 시작하면 XOR의 입력 (0, 0)은 첫 걸음에서 항상 z = 0이다. 그래서 XOR 학습의 첫 기울기가 틀려 있었다. 고친 뒤 기본 실행(seed 0)에서 loss < 0.1에 도달한 시점이 63 epoch에서 36 epoch로 당겨졌다.
- **고친 방법**: softplus를 미분이 σ(z)인 연산 하나로 만들었다(`src/core/tensor.py`). z = 0만 따로 검사하는 항목도 추가했다. 고치기 전 코드는 이 항목에서 상대 오차 0.38로 실패한다.

## 왜 검증 코드를 학습 루프와 분리했나

- **속도**: 수치 미분은 파라미터 하나마다 순전파 2번이 필요하다.
  - MNIST 모델(파라미터 235,146개)이면 한 걸음에 순전파가 47만 번이다.
  - 역전파는 순전파 1번 + 역전파 1번이면 된다.
  - 학습 중에 매번 검증하면 학습이 수십만 배 느려진다.
- **목적이 다르다**: 검증은 "엔진의 공식이 맞나"를 확인하는 것이고, 공식은 학습 데이터와 상관없다. 그래서 작은 입력(6 × 5 행렬 등)으로 한 번 확인하면 된다.
- **활용 방법**:
  - 새 연산이나 레이어를 추가할 때마다 `gradient_check.py`에 한 줄을 추가하고 돌린다.
  - 학습이 이상할 때 먼저 이 스크립트를 돌려 "엔진 문제인지, 데이터·학습 설정 문제인지"를 나눈다.
  - 실패하면 종료 코드 1을 돌려주므로 자동 검사(CI)에도 쓸 수 있다.

## 실행 로그 전체

```
Gradient Check  (수치 미분 ε = 1e-05, 통과 기준: 상대 오차 ≤ 1e-07, seed = 0)

=== 1. Tensor 연산 (사칙연산, 행렬 곱, 브로드캐스팅) ===
[Pass] add (a + b)                A              shape=(4, 3)    Analytic: -2.203510, Numerical: -2.203510, Diff: 5.3e-12
[Pass] add (a + b)                B              shape=(4, 3)    Analytic: -2.203510, Numerical: -2.203510, Diff: 5.6e-12
[Pass] add broadcast (A + b)      A              shape=(4, 3)    Analytic: -2.203510, Numerical: -2.203510, Diff: 1.1e-11
[Pass] add broadcast (A + b)      b              shape=(3,)      Analytic: -1.552383, Numerical: -1.552383, Diff: 1.7e-11
[Pass] sub broadcast (A - b)      A              shape=(4, 3)    Analytic: -2.203510, Numerical: -2.203510, Diff: 8.7e-12
[Pass] sub broadcast (A - b)      b              shape=(4, 1)    Analytic:  2.282256, Numerical:  2.282256, Diff: 9.5e-12
[Pass] mul broadcast (A * b)      A              shape=(4, 3)    Analytic:  1.638308, Numerical:  1.638308, Diff: 4.2e-12
[Pass] mul broadcast (A * b)      b              shape=(3,)      Analytic: -1.664230, Numerical: -1.664230, Diff: 7.3e-12
[Pass] div (A / P)                A              shape=(4, 3)    Analytic:  1.801776, Numerical:  1.801776, Diff: 1.0e-11
[Pass] div (A / P)                P              shape=(4, 3)    Analytic:  1.036859, Numerical:  1.036859, Diff: 4.4e-11
[Pass] div broadcast (A / b)      A              shape=(4, 3)    Analytic:  1.510247, Numerical:  1.510247, Diff: 8.2e-12
[Pass] div broadcast (A / b)      b              shape=(4, 1)    Analytic: -1.067943, Numerical: -1.067943, Diff: 4.2e-11
[Pass] pow (A ** 3)               A              shape=(4, 3)    Analytic:  6.342848, Numerical:  6.342848, Diff: 2.8e-11
[Pass] matmul (A @ M)             A              shape=(4, 3)    Analytic: -3.997131, Numerical: -3.997131, Diff: 7.2e-12
[Pass] matmul (A @ M)             M              shape=(3, 5)    Analytic: -3.576161, Numerical: -3.576161, Diff: 8.7e-12
[Pass] mean                       A              shape=(4, 3)    Analytic: -0.183626, Numerical: -0.183626, Diff: 7.4e-12
[Pass] sum(axis=0)                A              shape=(4, 3)    Analytic:  1.638308, Numerical:  1.638308, Diff: 4.3e-12
[Pass] sum(axis=0)                b              shape=(3,)      Analytic: -1.664230, Numerical: -1.664230, Diff: 3.5e-12
[Pass] exp                        A              shape=(4, 3)    Analytic: -2.296480, Numerical: -2.296480, Diff: 1.1e-11
[Pass] log                        P              shape=(4, 3)    Analytic:  1.801776, Numerical:  1.801776, Diff: 1.8e-11
[Pass] reuse (A*A + A)            A              shape=(4, 3)    Analytic: -2.385634, Numerical: -2.385634, Diff: 2.4e-12

=== 2. 레이어 (파라미터와 입력 x의 기울기) ===
[Pass] Linear_1 (he)              W              shape=(5, 4)    Analytic:  5.381639, Numerical:  5.381639, Diff: 1.1e-11
[Pass] Linear_1 (he)              b              shape=(4,)      Analytic:  4.542474, Numerical:  4.542474, Diff: 6.6e-12
[Pass] Linear_1 (he)              x              shape=(6, 5)    Analytic: -4.330666, Numerical: -4.330666, Diff: 1.1e-11
[Pass] Linear_2 (xavier)          W              shape=(4, 4)    Analytic: -19.686881, Numerical: -19.686881, Diff: 1.2e-11
[Pass] Linear_2 (xavier)          b              shape=(4,)      Analytic:  4.542474, Numerical:  4.542474, Diff: 1.2e-11
[Pass] ReLU()                     x              shape=(6, 5)    Analytic:  1.647339, Numerical:  1.647339, Diff: 1.3e-11
[Pass] Sigmoid()                  x              shape=(6, 5)    Analytic:  0.444870, Numerical:  0.444870, Diff: 1.6e-11
[Pass] Softmax()                  x              shape=(6, 5)    Analytic: -0.420242, Numerical: -0.420242, Diff: 1.9e-11
[Pass] Tanh()                     x              shape=(6, 5)    Analytic:  1.674340, Numerical:  1.674340, Diff: 1.6e-11
[Pass] LeakyReLU(0.1)             x              shape=(6, 5)    Analytic:  1.647339, Numerical:  1.647339, Diff: 2.0e-11
[Pass] ELU(1.0)                   x              shape=(6, 5)    Analytic:  1.647339, Numerical:  1.647339, Diff: 2.6e-11
[Pass] Dropout(p=0.3, train)      x              shape=(6, 5)    Analytic: -2.777521, Numerical: -2.777521, Diff: 2.3e-11

=== 3. 손실 함수 ===
[Pass] MSE                        z              shape=(6, 4)    Analytic:  0.298875, Numerical:  0.298875, Diff: 3.8e-11
[Pass] BCE(sigmoid(z))            z              shape=(6, 1)    Analytic: -0.157712, Numerical: -0.157712, Diff: 2.5e-11
[Pass] BCE with logits            z              shape=(6, 1)    Analytic: -0.157712, Numerical: -0.157712, Diff: 3.4e-11
[Pass] BCE with logits (z = 0)    z              shape=(3, 1)    Analytic:  0.166667, Numerical:  0.166667, Diff: 3.3e-12
[Pass] CrossEntropy (log_softmax) z              shape=(6, 4)    Analytic: -0.159777, Numerical: -0.159777, Diff: 4.4e-11

=== 4. 전체 모델 (Linear → ReLU → Linear → Softmax 교차 엔트로피, 모든 파라미터) ===
[Pass] MLP 5-8-8-3                0_Linear_W     shape=(5, 8)    Analytic: -0.475975, Numerical: -0.475975, Diff: 5.4e-11
[Pass] MLP 5-8-8-3                0_Linear_b     shape=(8,)      Analytic:  0.220992, Numerical:  0.220992, Diff: 7.7e-11
[Pass] MLP 5-8-8-3                2_Linear_W     shape=(8, 8)    Analytic:  0.611698, Numerical:  0.611698, Diff: 4.5e-11
[Pass] MLP 5-8-8-3                2_Linear_b     shape=(8,)      Analytic:  0.270863, Numerical:  0.270863, Diff: 4.4e-11
[Pass] MLP 5-8-8-3                4_Linear_W     shape=(8, 3)    Analytic: -0.638525, Numerical: -0.638525, Diff: 5.0e-11
[Pass] MLP 5-8-8-3                4_Linear_b     shape=(3,)      Analytic: -0.186818, Numerical: -0.186818, Diff: 2.2e-11

=== 5. 대조 실험: 일부러 틀린 역전파를 넣으면 잡아내는가 (판정에는 넣지 않는다) ===
[FAIL] buggy sigmoid (σ' = σ)     상대 오차 4.50e-01  → 버그를 잡았다 (기대한 결과)
[FAIL] buggy Linear (b 합 누락)      상대 오차 4.74e-01  → 버그를 잡았다 (기대한 결과)

=== 요약 ===
검사 44개, 통과 44개, 실패 0개
가장 큰 상대 오차: 7.70e-11 (MLP 5-8-8-3.0_Linear_b)
All gradient checks passed! Maximum difference: 7.7e-11 < 1e-07 ✓
```
