"""우리 프레임워크와 PyTorch를 같은 가중치·같은 입력으로 비교한다 (값이 같은가, 얼마나 빠른가).

    uv run --with torch python src/experiments/compare_pytorch.py     # 1분 안팎. 로그는 logs/compare_pytorch.log

PyTorch는 비교에만 쓰므로 프로젝트 의존성에는 넣지 않았다(`--with torch`로 그때만 설치해 실행).
Intel Mac은 최신 PyTorch 배포판이 없어서 아래처럼 Python 3.12 + PyTorch 2.2.2로 실행한다(로그는 이 방법으로 만들었다).

    uv run --no-project --python 3.12 --with "torch==2.2.2" --with "numpy<2" --with matplotlib \
        python src/experiments/compare_pytorch.py

1. 순전파·역전파: MNIST 64장, 784 → 256 → 128 → 10 (ReLU), float64. logits, loss, 모든 기울기의 최대 차이.
2. 옵티마이저: SGD(momentum 0.9)와 Adam을 같은 배치 열로 30걸음 돌린 뒤 파라미터 최대 차이.
3. weight decay: 우리는 가중치 행렬(2차원)에만 L2를 걸고 PyTorch는 기본으로 편향까지 건다. 그 차이를 보인다.
4. 속도: float32, 배치 64로 1 epoch(938걸음) 학습 시간. PyTorch는 스레드 1개와 기본값 두 경우.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
import nn
import optim
from core import Tensor
from data_utils import DataLoader, load_mnist
from utils import Logger

SIZES = [784, 256, 128, 10]


def ours_model(rng, dtype=np.float64):
    model = nn.mlp(SIZES, activation="relu", init="he", rng=rng)
    for p in model.parameters():
        p.data = p.data.astype(dtype)
    return model


def torch_copy(model, dtype=torch.float64):
    """우리 모델과 같은 가중치를 가진 PyTorch 모델. 우리 W는 (n_in, n_out), torch Linear.weight는 (n_out, n_in)."""
    layers = []
    linears = [m for m in model.layers if isinstance(m, nn.Linear)]
    for i, lin in enumerate(linears):
        t = torch.nn.Linear(lin.n_in, lin.n_out, dtype=dtype)
        with torch.no_grad():
            t.weight.copy_(torch.from_numpy(lin.W.data.T.copy()))
            t.bias.copy_(torch.from_numpy(lin.b.data.copy()))
        layers.append(t)
        if i < len(linears) - 1:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers)


def pairs(model, tmodel):
    """(우리 파라미터, 대응하는 torch 파라미터, 전치 필요 여부) 목록."""
    linears = [m for m in model.layers if isinstance(m, nn.Linear)]
    tlin = [m for m in tmodel if isinstance(m, torch.nn.Linear)]
    out = []
    for a, b in zip(linears, tlin):
        out += [(a.W, b.weight, True), (a.b, b.bias, False)]
    return out


def max_param_diff(model, tmodel):
    return max(np.abs((p.data - (t.detach().numpy().T if tr else t.detach().numpy()))).max()
               for p, t, tr in pairs(model, tmodel))


def part_forward_backward(log, X, y):
    log("=== 1. 순전파·역전파 (같은 가중치, MNIST 64장, float64) ===")
    model = ours_model(np.random.default_rng(0))
    tmodel = torch_copy(model)
    xb, yb = X[:64].astype(np.float64), y[:64]

    logits = model(Tensor(xb))
    loss = nn.cross_entropy(logits, yb)
    model.zero_grad()
    loss.backward()

    tl = tmodel(torch.from_numpy(xb))
    tloss = torch.nn.functional.cross_entropy(tl, torch.from_numpy(yb.astype(np.int64)))
    tloss.backward()

    log(f"loss: 우리 {loss.item():.12f}, PyTorch {tloss.item():.12f}, 차이 {abs(loss.item() - tloss.item()):.1e}")
    log(f"logits 최대 차이: {np.abs(logits.data - tl.detach().numpy()).max():.1e}")
    names = ["W1", "b1", "W2", "b2", "W3", "b3"]
    for name, (p, t, tr) in zip(names, pairs(model, tmodel)):
        tg = t.grad.numpy().T if tr else t.grad.numpy()
        log(f"  {name:<3} 기울기 최대 차이 {np.abs(p.grad - tg).max():.1e}  (기울기 크기 최대 {np.abs(tg).max():.1e})")


def run_steps(model, tmodel, opt, topt, X, y, steps=30, batch=64):
    rng = np.random.default_rng(1)
    for _ in range(steps):
        idx = rng.choice(len(X), batch, replace=False)
        xb, yb = X[idx].astype(np.float64), y[idx]
        opt.zero_grad()
        nn.cross_entropy(model(Tensor(xb)), yb).backward()
        opt.step()
        topt.zero_grad()
        torch.nn.functional.cross_entropy(tmodel(torch.from_numpy(xb)),
                                          torch.from_numpy(yb.astype(np.int64))).backward()
        topt.step()
    return max_param_diff(model, tmodel)


def part_optimizers(log, X, y):
    log("\n=== 2. 옵티마이저: 같은 배치 열로 30걸음 뒤 파라미터 최대 차이 (float64) ===")
    m = ours_model(np.random.default_rng(0))
    t = torch_copy(m)
    d = run_steps(m, t, optim.SGD(m.parameters(), lr=0.05, momentum=0.9),
                  torch.optim.SGD(t.parameters(), lr=0.05, momentum=0.9), X, y)
    log(f"SGD (lr 0.05, momentum 0.9): {d:.1e}")
    m = ours_model(np.random.default_rng(0))
    t = torch_copy(m)
    d = run_steps(m, t, optim.Adam(m.parameters(), lr=1e-3), torch.optim.Adam(t.parameters(), lr=1e-3), X, y)
    log(f"Adam (lr 0.001, betas 0.9/0.999, eps 1e-8): {d:.1e}")
    m = ours_model(np.random.default_rng(0))
    t = torch_copy(m)
    groups = [{"params": [p for p in t.parameters() if p.ndim >= 2], "weight_decay": 0.1},
              {"params": [p for p in t.parameters() if p.ndim < 2], "weight_decay": 0.0}]
    d = run_steps(m, t, optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1), torch.optim.AdamW(groups, lr=1e-3), X, y)
    log(f"AdamW (lr 0.001, weight_decay 0.1, 편향 제외): {d:.1e}")

    log("\n=== 3. weight decay를 어디에 거나 (Adam, L2 1e-2, 30걸음) ===")
    m = ours_model(np.random.default_rng(0))
    t = torch_copy(m)
    d_all = run_steps(m, t, optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-2),
                      torch.optim.Adam(t.parameters(), lr=1e-3, weight_decay=1e-2), X, y)
    m = ours_model(np.random.default_rng(0))
    t = torch_copy(m)
    groups = [{"params": [p for p in t.parameters() if p.ndim >= 2], "weight_decay": 1e-2},
              {"params": [p for p in t.parameters() if p.ndim < 2], "weight_decay": 0.0}]
    d_grp = run_steps(m, t, optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-2),
                      torch.optim.Adam(groups, lr=1e-3), X, y)
    log(f"PyTorch 기본(편향에도 L2): 차이 {d_all:.1e}")
    log(f"PyTorch param group으로 편향 제외: 차이 {d_grp:.1e}")


def epoch_time_ours(X, y):
    rng = np.random.default_rng(0)
    model = ours_model(rng, np.float32)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.perf_counter()
    for xb, yb in DataLoader(X, y, 64, rng=rng):
        opt.zero_grad()
        nn.cross_entropy(model(Tensor(xb)), yb).backward()
        opt.step()
    return time.perf_counter() - t0


def epoch_time_torch(X, y, threads):
    torch.set_num_threads(threads)
    model = torch_copy(ours_model(np.random.default_rng(0), np.float32), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
    g = torch.Generator().manual_seed(0)
    t0 = time.perf_counter()
    perm = torch.randperm(len(X), generator=g)
    for i in range(0, len(X), 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(Xt[idx]), yt[idx]).backward()
        opt.step()
    return time.perf_counter() - t0


def part_speed(log, X, y):
    default_threads = torch.get_num_threads()
    log(f"\n=== 4. 속도: MNIST 1 epoch (60,000장, 배치 64, 938걸음, float32, Adam), CPU ===")
    ours = epoch_time_ours(X, y)
    t1 = epoch_time_torch(X, y, 1)
    tn = epoch_time_torch(X, y, default_threads)
    torch.set_num_threads(default_threads)
    log(f"우리 프레임워크 (NumPy)        : {ours:6.1f}초")
    log(f"PyTorch (스레드 1개)          : {t1:6.1f}초  → 우리가 {ours / t1:.1f}배 느림")
    log(f"PyTorch (스레드 {default_threads}개, 기본값)   : {tn:6.1f}초  → 우리가 {ours / tn:.1f}배 느림")
    log(f"(PyTorch {torch.__version__}, NumPy {np.__version__}. 시간은 컴퓨터 부하에 따라 달라진다)")


def main():
    log = Logger("compare_pytorch.log")
    torch.manual_seed(0)
    X, y, _, _ = load_mnist()
    part_forward_backward(log, X, y)
    part_optimizers(log, X, y)
    part_speed(log, X, y)
    log.close()


if __name__ == "__main__":
    main()
