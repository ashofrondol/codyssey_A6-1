"""Gradient Checking: 모든 연산과 레이어의 역전파 기울기를 수치 미분과 비교한다.

    uv run python src/steps/gradient_check.py          # 결과를 화면과 logs/gradient_check.log에 남긴다

판정: 상대 오차 ‖역전파 − 수치‖ / (‖역전파‖ + ‖수치‖) ≤ 1e-7 이면 통과 (수치 미분 ε = 1e-5).
하나라도 넘으면 종료 코드 1로 끝난다(자동 검사에 쓸 수 있도록).

검증 방법
- 출력이 행렬인 레이어는 무작위 가중치 R을 곱해 더한 L = Σ (출력 ⊙ R)을 손실로 쓴다.
  그냥 Σ 출력을 쓰면 softmax처럼 출력 합이 항상 1인 레이어는 기울기가 0이 되어 아무것도 검증하지 못한다.
- 레이어의 파라미터(W, b)뿐 아니라 **입력 x의 기울기**도 확인한다. 역전파에서 앞 층으로 넘기는 값이기 때문이다.
- ReLU 계열은 0에서 꺾여 미분이 없으므로, 입력을 0에서 충분히 떨어지게(|x| ≥ 0.1) 만든다.
- 모든 계산은 float64로 한다. float32는 유효숫자가 7자리 정도라 1e-7 기준을 판정할 수 없다.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
import nn
from core import Tensor, check_gradients
from core.gradcheck import EPS
from utils import Logger

THRESHOLD = 1e-7
SEED = 0


def away_from_zero(rng, shape, lo=0.1):
    """|값| ≥ lo인 난수. ReLU 계열의 꺾인 점(0)을 피한다."""
    x = rng.uniform(lo, 1.5, shape)
    return x * rng.choice([-1.0, 1.0], shape)


def run_case(log, name, loss_fn, params, results):
    """한 항목을 검사하고 파라미터별로 한 줄씩 기록한다."""
    out = check_gradients(loss_fn, params, eps=EPS)
    for pname, (err, ana, num) in out.items():
        i = np.unravel_index(np.argmax(np.abs(ana)), ana.shape)  # 가장 큰 기울기 원소를 대표로 보여 준다
        ok = err <= THRESHOLD
        results.append((f"{name}.{pname}", err, ok))
        log(f"[{'Pass' if ok else 'FAIL'}] {name:<26} {pname:<14} shape={str(ana.shape):<9} "
            f"Analytic: {ana[i]: .6f}, Numerical: {num[i]: .6f}, Diff: {err:.1e}")


def main():
    rng = np.random.default_rng(SEED)
    log = Logger("gradient_check.log")
    results = []
    log(f"Gradient Check  (수치 미분 ε = {EPS:g}, 통과 기준: 상대 오차 ≤ {THRESHOLD:g}, seed = {SEED})")

    # ---------------------------------------------------------------- 1. Tensor 기본 연산
    log("\n=== 1. Tensor 연산 (사칙연산, 행렬 곱, 브로드캐스팅) ===")
    A = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    B = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    b_row = Tensor(rng.normal(size=(3,)), requires_grad=True)   # (3,) → (4, 3)으로 브로드캐스팅
    b_col = Tensor(rng.normal(size=(4, 1)), requires_grad=True)  # (4, 1) → (4, 3)으로 브로드캐스팅
    Pos = Tensor(rng.uniform(0.5, 2.0, size=(4, 3)), requires_grad=True)  # 나눗셈, log용 양수
    M = Tensor(rng.normal(size=(3, 5)), requires_grad=True)
    R43 = Tensor(rng.normal(size=(4, 3)))
    R45 = Tensor(rng.normal(size=(4, 5)))

    op_cases = [
        ("add (a + b)", lambda: ((A + B) * R43).sum(), {"A": A, "B": B}),
        ("add broadcast (A + b)", lambda: ((A + b_row) * R43).sum(), {"A": A, "b": b_row}),
        ("sub broadcast (A - b)", lambda: ((A - b_col) * R43).sum(), {"A": A, "b": b_col}),
        ("mul broadcast (A * b)", lambda: ((A * b_row) * R43).sum(), {"A": A, "b": b_row}),
        ("div (A / P)", lambda: ((A / Pos) * R43).sum(), {"A": A, "P": Pos}),
        ("div broadcast (A / b)", lambda: ((A / (b_col * b_col + 1)) * R43).sum(), {"A": A, "b": b_col}),
        ("pow (A ** 3)", lambda: ((A ** 3) * R43).sum(), {"A": A}),
        ("matmul (A @ M)", lambda: ((A @ M) * R45).sum(), {"A": A, "M": M}),
        ("mean", lambda: (A * R43).mean(), {"A": A}),
        ("sum(axis=0)", lambda: ((A * R43).sum(axis=0) * b_row).sum(), {"A": A, "b": b_row}),
        ("exp", lambda: (A.exp() * R43).sum(), {"A": A}),
        ("log", lambda: (Pos.log() * R43).sum(), {"P": Pos}),
        ("reuse (A*A + A)", lambda: ((A * A + A) * R43).sum(), {"A": A}),
    ]
    for name, fn, params in op_cases:
        run_case(log, name, fn, params, results)

    # ---------------------------------------------------------------- 2. 레이어
    log("\n=== 2. 레이어 (파라미터와 입력 x의 기울기) ===")
    X = Tensor(rng.normal(size=(6, 5)), requires_grad=True)
    Xk = Tensor(away_from_zero(rng, (6, 5)), requires_grad=True)  # 꺾인 점을 피한 입력
    R65 = Tensor(rng.normal(size=(6, 5)))
    R64 = Tensor(rng.normal(size=(6, 4)))

    lin1 = nn.Linear(5, 4, init="he", rng=rng)
    lin1.b.data = rng.normal(size=4)  # 편향이 0이면 편향 기울기 검사가 약해지므로 값을 넣는다
    lin2 = nn.Linear(4, 4, init="xavier", rng=rng)
    lin2.b.data = rng.normal(size=4)

    run_case(log, "Linear_1 (he)", lambda: (lin1(X) * R64).sum(), {"W": lin1.W, "b": lin1.b, "x": X}, results)
    run_case(log, "Linear_2 (xavier)", lambda: (lin2(lin1(X)) * R64).sum(),
             {"W": lin2.W, "b": lin2.b}, results)

    for layer in [nn.ReLU(), nn.Sigmoid(), nn.Softmax(), nn.Tanh(), nn.LeakyReLU(0.1), nn.ELU(1.0)]:
        x_in = Xk if isinstance(layer, (nn.ReLU, nn.LeakyReLU, nn.ELU)) else X
        run_case(log, repr(layer), lambda layer=layer, x_in=x_in: (layer(x_in) * R65).sum(), {"x": x_in}, results)

    # Dropout: 학습 모드에서는 무작위 마스크를 쓰므로, 매번 같은 시드로 같은 마스크를 만들어 비교한다.
    def dropout_loss():
        layer = nn.Dropout(p=0.3, rng=np.random.default_rng(123))
        return (layer(X) * R65).sum()

    run_case(log, "Dropout(p=0.3, train)", dropout_loss, {"x": X}, results)

    # ---------------------------------------------------------------- 3. 손실 함수
    log("\n=== 3. 손실 함수 ===")
    logits = Tensor(rng.normal(size=(6, 4)), requires_grad=True)
    labels = rng.integers(0, 4, size=6)
    z1 = Tensor(rng.normal(size=(6, 1)) * 2, requires_grad=True)
    y01 = rng.integers(0, 2, size=(6, 1)).astype(float)
    target = rng.normal(size=(6, 4))

    run_case(log, "MSE", lambda: nn.mse_loss(logits, target), {"z": logits}, results)
    run_case(log, "BCE(sigmoid(z))", lambda: nn.binary_cross_entropy(z1.sigmoid(), y01), {"z": z1}, results)
    run_case(log, "BCE with logits", lambda: nn.binary_cross_entropy_with_logits(z1, y01), {"z": z1}, results)
    # z = 0은 따로 검사한다. 편향이 0인 새 모델에 입력 (0, 0)을 넣으면 로짓이 정확히 0이 되는데, 무작위 z로는 이 점을 밟지 못한다.
    z0 = Tensor(np.zeros((3, 1)), requires_grad=True)
    y0 = np.array([[0.0], [1.0], [1.0]])
    run_case(log, "BCE with logits (z = 0)", lambda: nn.binary_cross_entropy_with_logits(z0, y0), {"z": z0}, results)
    run_case(log, "CrossEntropy (log_softmax)", lambda: nn.cross_entropy(logits, labels), {"z": logits}, results)

    # ---------------------------------------------------------------- 4. 전체 모델
    log("\n=== 4. 전체 모델 (Linear → ReLU → Linear → Softmax 교차 엔트로피, 모든 파라미터) ===")
    model = nn.mlp([5, 8, 8, 3], activation="relu", init="he", rng=rng)
    for p in model.parameters():
        if p.ndim == 1:
            p.data = rng.normal(0, 0.5, p.shape)
    xm = Tensor(rng.normal(size=(10, 5)))
    ym = rng.integers(0, 3, size=10)
    params = {name.replace("Linear.", "Linear_").replace(".", "_"): p for name, p in model.named_parameters()}
    run_case(log, "MLP 5-8-8-3", lambda: nn.cross_entropy(model(xm), ym), params, results)

    # ---------------------------------------------------------------- 5. 대조 실험: 버그를 잡는가
    log("\n=== 5. 대조 실험: 일부러 틀린 역전파를 넣으면 잡아내는가 (판정에는 넣지 않는다) ===")
    Xs = Tensor(rng.normal(size=(6, 5)), requires_grad=True)

    def buggy_sigmoid(x):
        """σ의 미분을 σ(1 − σ) 대신 σ로 잘못 쓴 버전. 흔한 실수를 흉내 낸다."""
        s = x.sigmoid().data

        def _bw(out):
            x.grad += out.grad * s  # 틀림: (1 − s)를 빠뜨렸다

        return x._make(s, (x,), "buggy_sigmoid", _bw)

    def buggy_matmul_bias(x):
        """편향 기울기를 브로드캐스팅 축으로 합치지 않고 첫 행만 쓴 버전."""
        out_data = x.data @ lin1.W.data + lin1.b.data

        def _bw(out):
            x.grad += out.grad @ lin1.W.data.T
            lin1.W.grad += x.data.T @ out.grad
            lin1.b.grad += out.grad[0]  # 틀림: N개 행을 더해야 한다

        return x._make(out_data, (x, lin1.W, lin1.b), "buggy_linear", _bw)

    for name, fn, params in [
        ("buggy sigmoid (σ' = σ)", lambda: (buggy_sigmoid(Xs) * R65).sum(), {"x": Xs}),
        ("buggy Linear (b 합 누락)", lambda: (buggy_matmul_bias(Xs) * R64).sum(), {"b": lin1.b}),
    ]:
        err = check_gradients(fn, params)[next(iter(params))][0]
        log(f"[{'Pass' if err <= THRESHOLD else 'FAIL'}] {name:<26} 상대 오차 {err:.2e}  "
            f"→ {'버그를 놓쳤다' if err <= THRESHOLD else '버그를 잡았다 (기대한 결과)'}")

    # ---------------------------------------------------------------- 요약
    worst_name, worst, _ = max(results, key=lambda r: r[1])
    failed = [r for r in results if not r[2]]
    log("\n=== 요약 ===")
    log(f"검사 {len(results)}개, 통과 {len(results) - len(failed)}개, 실패 {len(failed)}개")
    log(f"가장 큰 상대 오차: {worst:.2e} ({worst_name})")
    if failed:
        log(f"Gradient check FAILED: {[r[0] for r in failed]}")
    else:
        log(f"All gradient checks passed! Maximum difference: {worst:.1e} < {THRESHOLD:.0e} ✓")
    log.close()
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
