# 관련 논문과 참고 자료

이 과제에서 쓴 방법의 원 논문 목록, 문서 안에서 그 논문을 발췌한 위치, 확인 방법과 참고 자료를 모았다.

[← 이전: 실제 프레임워크(PyTorch)와 비교](06_pytorch_comparison.md) · [README](../README.md)

## 목차

- [관련 논문](#관련-논문)
  - [원문을 확인하지 못한 문헌](#원문을-확인하지-못한-문헌)
- [참고 자료](#참고-자료)

## 관련 논문

각 원 논문의 발췌는 본문에서 그 방법을 처음 설명하는 곳("원 논문에서" 단락)에 있다. 아래 표는 그 목록과 위치다.

원문 PDF를 내려받아 텍스트를 뽑은 뒤 본문의 인용문이 원문에 그대로 있는지 확인했다(줄바꿈 하이픈과 띄어쓰기만 정리). Rumelhart 외 1986은 스캔본이라 쪽 그림을 직접 읽어 확인했다. 쪽 번호는 학술지 쪽 번호가 있으면 그것을, arXiv 사본이면 PDF 쪽을 적었다. 원문을 구하지 못한 문헌은 인용 없이 요약만 적고 "못 함"으로 표시했다.

| 방법 | 이 과제 코드 | 원 논문 | 원문 확인 | 발췌 위치 |
|---|---|---|---|---|
| 역방향 자동 미분 (계산 그래프 + 연쇄 법칙) | `src/core/tensor.py`, `src/core/autograd.py` | Linnainmaa 1970 (역방향 모드 첫 기술), Speelpenning 1980 (첫 자동 구현) | 못 함 (Baydin 외 2018 서베이로 확인) | [역전파](01_autograd.md#원-논문에서-역전파) |
| 자동 미분 개념 정리, 수치·기호 미분과 비교 | 위 전체, `src/core/gradcheck.py` | Baydin 외 2018 서베이 | 확인 | [계산 그래프](01_autograd.md#원-논문에서-계산-그래프와-자동-미분) |
| 역전파와 Momentum 갱신식 | `backward()`, `SGD(momentum=)` | Rumelhart, Hinton, Williams 1986 | 확인 (스캔본) | [역전파](01_autograd.md#원-논문에서-역전파), [Momentum](03_training.md#원-논문에서-momentum) |
| 연산자 오버로딩으로 그래프 만들기 | `Tensor.__add__`, `__mul__`, `__matmul__` | Paszke 외 2019 (PyTorch) | 확인 | [계산 그래프](01_autograd.md#원-논문에서-계산-그래프와-자동-미분) |
| 수치 미분 기울기 검증 (중심 차분, 상대 오차) | `src/core/gradcheck.py`, `src/steps/gradient_check.py` | Baydin 외 2018 (오차 분석), CS231n 강의 노트 | 확인 | [기울기 검증](02_gradient_check.md#원-논문에서-기울기-검증) |
| Random 초기화의 원래 목적 (대칭 깨기) | `init.random_normal`, 비교용 `init.zeros` | Rumelhart 외 1986 | 확인 (스캔본) | [대칭 깨기](04_initialization.md#원-논문에서-대칭-깨기) |
| 입력 개수로 크기 맞추기 (표준편차 1/√n_in) | (이 과제는 쓰지 않음. Xavier·He의 출발점) | LeCun 외 1998 | 확인 | [가중치 초기화](04_initialization.md#원-논문에서-가중치-초기화) |
| Xavier 초기화 | `init.xavier_normal` | Glorot & Bengio 2010 | 확인 | [가중치 초기화](04_initialization.md#원-논문에서-가중치-초기화) |
| He 초기화 (기본값) | `init.he_normal` | He 외 2015 | 확인 | [가중치 초기화](04_initialization.md#원-논문에서-가중치-초기화) |
| Momentum | `SGD(momentum=)` | Polyak 1964 | 못 함 (Sutskever 외 2013의 설명으로 확인) | [Momentum](03_training.md#원-논문에서-momentum) |
| Adam | `Adam` | Kingma & Ba 2015 | 확인 | [Adam](03_training.md#원-논문에서-adam) |
| AdamW | `AdamW` | Loshchilov & Hutter 2019 | 확인 | [L2 규제](05_regularization_activation.md#원-논문에서-l2-규제-weight-decay) |
| L2 (weight decay) | `weight_decay=` | Krogh & Hertz 1992 | 확인 | [L2 규제](05_regularization_activation.md#원-논문에서-l2-규제-weight-decay) |
| L1 | `l1=` | Tibshirani 1996 (Lasso) | 못 함 | [아래 목록](#원문을-확인하지-못한-문헌) |
| Dropout, Max-norm | `nn.Dropout`, `max_norm=` | Hinton 외 2012, Srivastava 외 2014 | 확인 (Srivastava 외 2014) | [Dropout](05_regularization_activation.md#원-논문에서-dropout) |
| ReLU | `Tensor.relu`, `nn.ReLU` | Nair & Hinton 2010, Glorot 외 2011 | 확인 | [활성화 함수](05_regularization_activation.md#원-논문에서-활성화-함수) |
| LeakyReLU | `Tensor.leaky_relu`, `nn.LeakyReLU(0.01)` | Maas 외 2013 | 확인 | [활성화 함수](05_regularization_activation.md#원-논문에서-활성화-함수) |
| ELU | `Tensor.elu`, `nn.ELU(1.0)` | Clevert 외 2016 | 확인 | [활성화 함수](05_regularization_activation.md#원-논문에서-활성화-함수) |

### 원문을 확인하지 못한 문헌

인용 없이 요약만 적었다.

- S. Linnainmaa, 석사 논문(헬싱키 대학), 1970; B. Speelpenning, 박사 논문(일리노이 대학), 1980; R. E. Wengert, "A simple automatic derivative evaluation program," Communications of the ACM 7, 1964. — 역방향·전진 모드 자동 미분의 시작. 무료 원문을 찾지 못해 Baydin 외 2018의 3.3절로만 확인했다.
- A. Griewank, A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM, 2008. — 자동 미분 교과서. Baydin 외 2018이 표기법을 따른 책이다. 원문 확인 못 함.
- B. T. Polyak, "Some methods of speeding up the convergence of iteration methods," USSR Computational Mathematics and Mathematical Physics 4(5), 1964. — Momentum의 원전. Sutskever 외 2013(ICML, p.2, 2절)이 "The momentum method (Polyak, 1964) ... accumulates a velocity vector in directions of persistent reduction in the objective"라고 설명하는 것으로만 확인했다.
- R. Tibshirani, "Regression Shrinkage and Selection via the Lasso," JRSS-B 58(1), 1996. — L1 벌점(가중치 절댓값 합)을 붙여 일부 계수를 정확히 0으로 만드는 방법. 이 과제 L1 실험에서 가중치가 정확히 0으로 모이는 현상과 같은 원리다. 무료 원문을 받지 못했다.
- T. Tieleman, G. Hinton, RMSProp(Coursera 강의 6e, 2012). — 논문이 아니라 강의 슬라이드다. Adam 논문 1절이 RMSProp을 Adam의 두 뿌리 중 하나로 든다.

## 참고 자료

- 과제 명세: Codyssey 과제 원문 (저장소에 올리지 않음)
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

---

[← 이전: 실제 프레임워크(PyTorch)와 비교](06_pytorch_comparison.md) · [README](../README.md)
