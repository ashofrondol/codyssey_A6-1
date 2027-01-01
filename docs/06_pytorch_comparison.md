# 실제 프레임워크(PyTorch)와 비교

직접 만든 엔진과 PyTorch에 같은 입력을 넣었을 때 결과가 얼마나 같은지, 실제 프레임워크에는 무엇이 더 있는지 알 수 있다.

[← 이전: 규제와 활성화 함수 (보너스)](05_regularization_activation.md) · [README](../README.md) · [다음: 관련 논문과 참고 자료 →](07_papers.md)

## 목차

- [실제 프레임워크(PyTorch)와 비교](#실제-프레임워크pytorch와-비교)
  - [같은 입력으로 실제로 비교한 결과](#같은-입력으로-실제로-비교한-결과)
  - [무엇이 같고 무엇이 다른가](#무엇이-같고-무엇이-다른가)

## 실제 프레임워크(PyTorch)와 비교

우리 프레임워크는 PyTorch와 **같은 방식**(연산할 때마다 그래프를 만들고, backward에서 연쇄 법칙으로 거꾸로 기울기를 더함)으로 동작한다. 그래서 같은 가중치와 같은 입력을 넣으면 숫자가 거의 똑같이 나온다. 다른 점은 "얼마나 많은 일을, 얼마나 빠르고 안전하게 하느냐"다.

### 같은 입력으로 실제로 비교한 결과

`src/experiments/compare_pytorch.py`가 우리 MNIST 모델(784 → 256 → 128 → 10)의 가중치를 그대로 PyTorch 모델에 복사한 뒤 같은 MNIST 64장을 넣어 비교한다. 결과: [logs/compare_pytorch.log](../logs/compare_pytorch.log)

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
uv run --with torch python src/experiments/compare_pytorch.py
```

Intel Mac은 최신 PyTorch 배포판이 없어서 Python 3.12 + PyTorch 2.2.2로 실행했다(명령은 `src/experiments/compare_pytorch.py` 맨 위에 있다).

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

---

[← 이전: 규제와 활성화 함수 (보너스)](05_regularization_activation.md) · [README](../README.md) · [다음: 관련 논문과 참고 자료 →](07_papers.md)
