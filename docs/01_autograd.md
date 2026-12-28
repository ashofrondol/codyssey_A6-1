# 자동 미분 엔진

미분과 연쇄 법칙에서 시작해, 이 과제의 Tensor가 계산 그래프를 만들고 `backward()`로 기울기를 구하는 과정을 알 수 있다. 자동 미분이 어떤 흐름에서 나왔는지도 정리했다.

[README](../README.md) · [다음: 기울기 검증 →](02_gradient_check.md)

## 목차

- [추천 진행 방식](#추천-진행-방식)
- [준비: 미분과 연쇄 법칙](#준비-미분과-연쇄-법칙)
- [Tensor의 구조와 backward](#tensor의-구조와-backward)
  - [계산 그래프를 숫자로 따라가기](#계산-그래프를-숫자로-따라가기)
  - [원 논문에서: 계산 그래프와 자동 미분](#원-논문에서-계산-그래프와-자동-미분)
- [연쇄 법칙이 코드에서 구현되는 방식](#연쇄-법칙이-코드에서-구현되는-방식)
  - [연산마다의 국소 미분](#연산마다의-국소-미분)
  - [원 논문에서: 역전파](#원-논문에서-역전파)
- [브로드캐스팅된 차원의 기울기 처리](#브로드캐스팅된-차원의-기울기-처리)
  - [브로드캐스팅 기울기를 숫자로](#브로드캐스팅-기울기를-숫자로)
- [자동 미분과 딥러닝 프레임워크 계보: 이 과제의 방법은 어디쯤인가](#자동-미분과-딥러닝-프레임워크-계보-이-과제의-방법은-어디쯤인가)

미분, 기울기, 연쇄 법칙, 경사하강법이 처음이라면 먼저 [A2-1](https://github.com/ashofrondol/codyssey_A2-1)의 1장(미분), 2장(경사하강법), 4장(역전파)을 보고 오면 좋다.

## 추천 진행 방식

1. **엔진 읽기** (이 문서): `src/core/tensor.py`의 `__add__`, `__mul__`, `__matmul__`, `sum` → `src/core/autograd.py`의 `backward`, `unbroadcast` 순서로 읽는다. [계산 그래프 예제](#계산-그래프를-숫자로-따라가기) `x * y + x`를 직접 실행한다.
2. **검증 돌려 보기** ([2. 기울기 검증](02_gradient_check.md)): `uv run python src/gradient_check.py`를 실행하고 로그를 읽는다. sigmoid 미분을 일부러 틀려 보고 FAIL을 확인한 뒤 되돌린다.
3. **학습 돌려 보기** ([3. 학습 루프](03_training.md)): `train_xor.py`를 읽고 실행한다. `--optimizer sgd`, `--lr`을 바꿔 본다. `train_mnist.py`로 96%를 확인한다.
4. **초기화 실험** ([4. 가중치 초기화](04_initialization.md)): `experiment_init.py`를 실행하고 그래프 4장을 [실험 리포트](../experiment_report.md)의 설명과 대조한다. "XOR에서는 왜 Random과 He가 비슷했나"를 스스로 설명해 본다.
5. **보너스** ([5. 규제와 활성화 함수](05_regularization_activation.md)): `experiment_bonus.py`를 실행한다. Dropout 비율이나 L2 크기를 바꿔 테스트 정확도가 어떻게 달라지는지 본다.

## 준비: 미분과 연쇄 법칙

| 개념 | 공식 | 숫자 예시 |
|---|---|---|
| 미분 (기울기) | f′(x) = x를 아주 조금 늘릴 때 f가 몇 배로 변하나 | f = x², x = 3 → f′ = 2x = 6 |
| 중심차분 (수치 미분) | f′(x) ≈ [f(x + ε) − f(x − ε)] / (2ε) | [3.00001² − 2.99999²] / 0.00002 = 6.0000 |
| 연쇄 법칙 | y = f(g(x))이면 dy/dx = f′(g(x)) × g′(x) | y = (2x + 1)², x = 1 → 2 × 3 × 2 = **12** |
| 편미분 | 변수가 여럿이면 하나만 움직이고 나머지는 고정 | f = xy → ∂f/∂x = y, ∂f/∂y = x |

**공부 포인트**: 연쇄 법칙은 "톱니바퀴"다. 바깥 바퀴가 안쪽 바퀴의 3배로 돌고, 안쪽 바퀴가 x의 2배로 돌면, 바깥 바퀴는 x의 3 × 2 = 6배로 돈다. 역전파는 이 곱셈을 그래프의 끝에서 처음까지 차례로 하는 것이다.

## Tensor의 구조와 backward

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

### 계산 그래프를 숫자로 따라가기

코드: `src/core/tensor.py`, `src/core/autograd.py`

| 개념 | 뜻 | 이 저장소에서 |
|---|---|---|
| Tensor | 값(data) + 기울기(grad) + "나를 만든 연산의 미분 규칙"(_backward)을 함께 든 상자 | `Tensor.__init__` |
| 계산 그래프 | 값이 어떤 연산을 거쳐 만들어졌는지를 노드와 화살표로 나타낸 것 | `_prev`(입력들), `_op`(연산 이름) |
| 동적 그래프 (define-by-run) | 계산하는 순간에 그래프가 만들어진다. if문, 반복문도 그대로 반영된다 | 모든 연산이 `_make`로 결과에 `_prev`, `_backward`를 단다 |
| 위상 정렬 | 그래프의 노드를 "만들어진 순서"로 줄 세우기 | `autograd.topological_order` |
| backward | 출력의 기울기를 1로 두고, 출력 쪽 노드부터 `_backward()`를 부른다 | `autograd.backward` |
| no_grad | 그래프를 만들지 않는 구간 (평가, 파라미터 갱신, 수치 미분) | `with no_grad():` |

**숫자로 따라가기**: `z = x * y + x`, x = 2, y = 3

```
순전파:  a = x * y = 6     z = a + x = 8
그래프:  x ──┬──▶ (*) ──▶ a ──▶ (+) ──▶ z
         y ──┘                 ▲
         x ────────────────────┘
역전파:  z.grad = 1
         (+)의 _backward: a.grad += 1,  x.grad += 1          ← 덧셈은 기울기를 그대로 나눠 준다
         (*)의 _backward: x.grad += a.grad × y = 3,  y.grad += a.grad × x = 2
         결과: x.grad = 1 + 3 = 4,  y.grad = 2
확인:    z = xy + x 이므로 ∂z/∂x = y + 1 = 4,  ∂z/∂y = x = 2  ✓
```

x가 두 경로(곱셈과 덧셈)로 z에 영향을 주므로, 두 경로의 기울기 1과 3을 **더한다**. 그래서 코드는 `=`가 아니라 `+=`를 쓴다.

**공부 포인트**: `src/core/tensor.py`에서 `__add__`, `__mul__`, `__matmul__` 세 개만 먼저 읽고, 위 예제를 직접 실행해 x.grad가 4인지 확인한다.

```bash
cd src && uv run python -c "from core import Tensor; x=Tensor(2.); y=Tensor(3.); z=x*y+x; z.backward(); print(x.grad, y.grad)"
```

**어디서 온 방법인가**: 이 방식(역방향 자동 미분 + 동적 그래프)이 수치 미분 → 기호 미분 → 역전파(1986) → Theano·TensorFlow(정적 그래프) → Chainer·PyTorch(동적 그래프)로 이어지는 흐름의 어디에 있는지는 아래 [계보 절](#자동-미분과-딥러닝-프레임워크-계보-이-과제의-방법은-어디쯤인가)에 그림과 함께 정리했다.

### 원 논문에서: 계산 그래프와 자동 미분

**이 방법은 어디서 왔나** (원 논문에서: Baydin 외 2018, Paszke 외 2019)

**A. G. Baydin, B. A. Pearlmutter, A. A. Radul, J. M. Siskind, "Automatic Differentiation in Machine Learning: a Survey," JMLR 18(153), 2018.** (확인한 사본: [arXiv 1502.05767 v4](https://arxiv.org/abs/1502.05767))

> "numerical differentiation is simple to implement but can be highly inaccurate due to round-off and truncation errors" (p.2, 1절)

> "the backpropagation algorithm is only a special case of AD" (p.17, 4.2절)

→ 미분을 컴퓨터로 구하는 방법은 세 가지다. 수치 미분은 쉽지만 부정확하고 느리며, 기호 미분은 식이 부풀어 오른다. 자동 미분(AD)은 연산 하나하나의 국소 미분을 연쇄 법칙으로 이어 붙여 정확한 값을 얻는다. 신경망의 역전파는 그중 "역방향 모드"를 손실 함수에 쓴 것이다. 이 과제의 `backward()`가 바로 역방향 모드 자동 미분이고, 수치 미분은 정답지(기울기 검증)로만 쓴다([수치 미분을 검증에만 쓰는 이유](02_gradient_check.md#수치-미분을-검증에만-쓰는-이유)).

> "the terms define-by-run and dynamic computational graph refer to the general-purpose AD capability available in newer PyTorch-like systems where a model is a regular program in the host programming language" (p.18, 4.2절)

→ 이 과제의 엔진은 이 뜻의 **동적 그래프(define-by-run)**다. 그래프를 미리 정의하지 않고, `x * y + x`를 계산하는 순간 노드가 생긴다.

**A. Paszke 외, "PyTorch: An Imperative Style, High-Performance Deep Learning Library," NeurIPS 2019.** (확인한 사본: [arXiv 1912.01703](https://arxiv.org/abs/1912.01703))

> "PyTorch uses the operator overloading approach, which builds up a representation of the computed function every time it is executed." (p.5, 4.3절)

→ 이 과제의 `Tensor`도 `__add__`, `__mul__`, `__matmul__`을 다시 정의(연산자 오버로딩)해서, 계산할 때마다 부모 노드와 `_backward`를 기록한다. 그래서 같은 가중치와 입력이면 PyTorch와 기울기가 1e-17 수준까지 같았다([실제 프레임워크와 비교](06_pytorch_comparison.md#실제-프레임워크pytorch와-비교)).

Chainer(Tokui 외 2015)의 같은 생각과, 이 방식이 수치 미분·기호 미분·정적 그래프와 어떻게 다른지는 아래 [자동 미분과 딥러닝 프레임워크 계보](#자동-미분과-딥러닝-프레임워크-계보-이-과제의-방법은-어디쯤인가)에 정리했다.

## 연쇄 법칙이 코드에서 구현되는 방식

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

### 연산마다의 국소 미분

코드: `src/core/tensor.py`의 각 연산의 `_bw` 함수. 모든 `_bw`는 "받은 기울기 g × 국소 미분"을 입력에 더한다.

| 연산 | 순전파 | 역전파 (입력에 더하는 값) | 숫자 예시 (g = 1) |
|---|---|---|---|
| 덧셈 | a + b | a: g, b: g | 그대로 나눠 준다 |
| 뺄셈 | a − b | a: g, b: −g | |
| 곱셈 | a × b | a: g × b, b: g × a | a = 2, b = 3 → a에 3, b에 2 |
| 나눗셈 | a / b | a: g / b, b: −g × a / b² | a = 6, b = 3 → a에 1/3, b에 −6/9 |
| 거듭제곱 | aᵖ | p × aᵖ⁻¹ × g | a = 3, p = 2 → 6 |
| 행렬 곱 | Y = A @ B | A: g @ Bᵀ, B: Aᵀ @ g | 모양으로 확인: A (n,k), B (k,m) → g @ Bᵀ는 (n,m)(m,k) = (n,k) |
| 합 | Σ a | 모든 원소에 g | |
| 평균 | Σ a / N | 모든 원소에 g / N | N = 4 → 0.25 |
| exp | eᵃ | eᵃ × g | a = 0 → 1 |
| log | ln a | g / a | a = 2 → 0.5 |
| ReLU | max(0, a) | a > 0이면 g, 아니면 0 | |
| sigmoid | σ(a) | σ(1 − σ) × g | a = 0 → 0.5 × 0.5 = 0.25 |
| tanh | tanh a | (1 − tanh²) × g | a = 0 → 1 |
| softmax | s = eᶻ / Σeᶻ | s ⊙ (g − Σ g·s) | 야코비안 행렬을 만들지 않고 곱만 계산 |
| log_softmax | z − log Σ eᶻ | g − s × Σ g | 교차 엔트로피에서 쓴다 |
| softplus | log(1 + eˣ) | g × σ(x) | BCE with logits에서 쓴다. ReLU를 조립해 만들면 x = 0에서 기울기가 0으로 틀린다 |

**행렬 곱의 역전파를 모양으로 외우기**: 결과 기울기 g의 모양은 출력 Y와 같고, 입력 A의 기울기는 A와 모양이 같아야 한다. A가 (n, k), Y가 (n, m)이면, (n, m)을 (n, k)로 만드는 방법은 g @ Bᵀ (= (n, m) @ (m, k))뿐이다. B도 마찬가지로 Aᵀ @ g다.

**공부 포인트**: sigmoid의 미분 σ(1 − σ)를 직접 유도해 본다. σ = 1/(1 + e⁻ˣ)를 몫의 미분으로 미분하면 e⁻ˣ/(1 + e⁻ˣ)²이고, 이것이 σ × (1 − σ)와 같다.

### 원 논문에서: 역전파

**이 방법은 어디서 왔나** (원 논문에서: Rumelhart, Hinton, Williams 1986)

**D. E. Rumelhart, G. E. Hinton, R. J. Williams, "Learning representations by back-propagating errors," Nature 323, pp. 533–536, 1986.** (확인한 사본: [Hinton 교수 홈페이지의 스캔본](https://www.cs.utoronto.ca/~hinton/absps/naturebp.pdf). 텍스트 층이 없어 쪽 그림을 읽었다)

> "We describe a new learning procedure, back-propagation, for networks of neurone-like units." (p.533, 초록)

> "We can then apply the chain rule to compute ∂E/∂x_j" (p.534)

→ 출력의 오차에서 시작해 연쇄 법칙으로 한 층씩 거꾸로 기울기를 구한다. 이 과제의 `_backward` 함수들이 하는 일이 정확히 이것이다. 같은 쪽의 식 (6) ∂E/∂w = ∂E/∂x · y가 `Linear` 층에서 "가중치 기울기 = 입력ᵀ × 출력 기울기"가 되는 이유다.

**숫자로 확인**: [사용 예시 1](03_training.md#사용-예시)에서 ∂L/∂z = −0.2546이었고, 이 값이 식 (6)의 ∂E/∂x에 해당한다. 입력 x = (1, 2)가 식 (6)의 y(앞 층의 출력)에 해당한다. 둘을 곱하면 −0.2546 × 1 = −0.2546, −0.2546 × 2 = −0.5092로, 코드가 출력한 `W.grad` = [[-0.2546], [-0.5092]]와 같다.

**역전파는 1986년에 처음 나온 생각이 아니다.** Baydin 외 2018(서지는 [위 계산 그래프 절](#원-논문에서-계산-그래프와-자동-미분))의 역사 절은 이렇게 정리한다.

> "Prior to Werbos, the work by Linnainmaa (1970, 1976) is often cited as the first published description of the reverse mode." (p.14, 3.3절)

> "Speelpenning (1980) subsequently introduced reverse mode AD as we know it, in the sense that he gave the first implementation that was actually automatic" (p.14, 3.3절)

→ 역방향 모드는 신경망보다 먼저, 계산 오차 분석과 제어 이론에서 나왔다. 같은 절은 신경망 쪽에서 이 방법이 여러 번 다시 발견되다가 Rumelhart 외 1986으로 널리 알려졌다고 정리한다. Linnainmaa(핀란드어 석사 논문), Werbos(박사 논문), Speelpenning, Wengert 1964의 원문은 구하지 못해 연도와 내용은 이 서베이로만 확인했다.

## 브로드캐스팅된 차원의 기울기 처리

`x @ W + b`에서 x @ W는 (N, 4), b는 (4,)이다. 순전파에서 b는 N개 행에 **복사되어** 더해진다. 복사된 N개가 모두 손실에 영향을 주었으므로, 역전파에서는 N개 행의 기울기를 **합쳐야** b의 기울기가 된다.

`src/core/autograd.py`의 `unbroadcast(grad, shape)`가 이 일을 한다.

| 경우 | 순전파 | 역전파에서 할 일 | 예 |
|---|---|---|---|
| 앞에 축이 새로 붙음 | (4,) → (N, 4) | 새 축(0번)으로 합친다 | `grad.sum(axis=0)` → (4,) |
| 크기 1인 축이 늘어남 | (N, 1) → (N, 4) | 그 축으로 합치되 크기 1은 유지 | `grad.sum(axis=1, keepdims=True)` → (N, 1) |

모든 이항 연산(+, −, ×, ÷)이 입력에 기울기를 넘기기 전에 `unbroadcast`를 거친다.

이 처리를 빠뜨리면 기울기 모양이 (N, 4)가 되어 (4,)짜리 b에 더할 수 없거나, 첫 행만 더하는 버그가 생긴다. 검증 리포트의 대조 실험에서 이 버그를 일부러 넣었더니 상대 오차 0.47로 잡혔다.

### 브로드캐스팅 기울기를 숫자로

코드: `src/core/autograd.py`의 `unbroadcast`

| 순전파 | 무슨 일이 일어났나 | 역전파 |
|---|---|---|
| (N, 4) + (4,) | (4,)짜리 b가 N개 행에 복사되어 더해짐 | b의 기울기 = N개 행의 기울기의 **합** → `sum(axis=0)` |
| (N, 4) + (N, 1) | (N, 1)이 4개 열에 복사됨 | `sum(axis=1, keepdims=True)` |
| (N, 4) × 스칼라 | 스칼라가 4N개 칸에 복사됨 | 모든 칸의 합 |

**숫자 예시**: x @ W 결과가 3행이고, 행마다 b에 대한 기울기가 (1, 2), (3, 4), (5, 6)이면, b의 기울기는 (1 + 3 + 5, 2 + 4 + 6) = **(9, 12)** 다. b가 세 행 모두에 쓰였으므로 세 행이 받은 영향을 모두 합친다.

**왜 합인가**: b를 0.01 늘리면 세 행의 출력이 모두 0.01씩 늘어난다. 손실은 세 행 모두를 통해 변하므로, 변화량은 각 행 기울기의 합이다. "한 값이 여러 곳에 쓰이면 기울기를 더한다"는 [앞의 계산 그래프 예제](#계산-그래프를-숫자로-따라가기)의 규칙과 같은 것이다.

**공부 포인트**: `gradient_check.py`의 대조 실험 "buggy Linear (b 합 누락)"을 읽는다. 첫 행만 쓰면 상대 오차가 0.47로 나오는 것을 확인한다.

## 자동 미분과 딥러닝 프레임워크 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: "컴퓨터가 미분을 대신 구하게 하는 문제"를 예전에는 어떻게 풀었고, 이 과제가 만든 엔진(NumPy 동적 그래프 + 역방향 자동 미분)이 60년 흐름의 어디에 있는지.

![자동 미분과 딥러닝 프레임워크 계보](../figures/lineage_autodiff.png)

*그림: 가로축은 발표 연도(2005년 이후는 1년을 3배 너비로 그림). 상자가 겹치지 않게 가로 위치를 몇 년씩 옮긴 것이 있으니, 정확한 연도는 상자 안 숫자를 본다. 수치 미분·기호 미분은 한 사람의 발명이 아니라서 연도를 적지 않았다. 빨간 테두리 + 굵은 글씨가 이 과제가 쓰는 기술이다. 실선 화살표는 앞 방법을 직접 고치거나 넓힌 관계, 점선은 아이디어를 물려받은 관계다. 대표 연결만 골랐다. 연도는 이 저장소 문서에 옮긴 원 논문 발췌와 Baydin 외 2018 서베이 3.3절로 확인했다. 그림은 `uv run python src/draw_lineage.py`로 다시 만든다.*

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

**이 과제 결과와 연결** (숫자는 [`logs/compare_pytorch.log`](../logs/compare_pytorch.log), [`logs/gradient_check.log`](../logs/gradient_check.log)):

| 확인한 것 | 이 과제 숫자 | 뜻 |
|---|---|---|
| 역방향 자동 미분이 맞는가 | 수치 미분과 44개 항목 비교, 최대 상대 오차 7.7e-11 | 1970\~1986년에 나온 방법을 정확히 구현했다 |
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

---

[README](../README.md) · [다음: 기울기 검증 →](02_gradient_check.md)
