"""XOR 학습: 만든 프레임워크가 비선형 문제를 실제로 푸는지 확인한다.

    uv run python src/steps/train_xor.py                  # He 초기화, Adam, 100 epoch (명세 기준)
    uv run python src/steps/train_xor.py --init zero      # Zero 초기화 실패 재현
    uv run python src/steps/train_xor.py --init random --optimizer sgd --lr 0.5

모델: 2 → 8 (ReLU) → 1 (sigmoid), 손실: 이진 교차 엔트로피(BCE).
데이터가 4개뿐이라 1 epoch = 4개 전체로 한 번 갱신(full batch)이다.
성공 기준(명세): He Init으로 100 epoch 안에 Loss < 0.1 또는 정확도 95% 이상.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
import nn
import optim
from core import Tensor, no_grad
from data_utils import make_xor
from utils import Logger


def build_model(init, rng, hidden=8):
    return nn.Sequential(nn.Linear(2, hidden, init=init, rng=rng), nn.ReLU(), nn.Linear(hidden, 1, init=init, rng=rng))


def make_optimizer(name, params, lr):
    if name == "adam":
        return optim.Adam(params, lr=lr)
    return optim.SGD(params, lr=lr)


def train(init="he", optimizer="adam", lr=None, epochs=100, seed=0, hidden=8, verbose=True, log=print):
    """XOR을 학습하고 epoch별 손실과 정확도를 돌려준다.

    Returns:
        dict(losses=[epoch 0(학습 전), 1, ..., epochs], accs=[...], model=..., probs=마지막 예측 확률)
    """
    rng = np.random.default_rng(seed)
    X, y = make_xor()
    xt = Tensor(X)
    model = build_model(init, rng, hidden)
    lr = lr if lr is not None else (0.05 if optimizer == "adam" else 0.5)
    opt = make_optimizer(optimizer, model.parameters(), lr)

    def evaluate():
        with no_grad():
            logits = model(xt)
            loss = nn.binary_cross_entropy_with_logits(logits, y).item()
            prob = logits.sigmoid().data
        return loss, float(((prob > 0.5) == y).mean()), prob

    loss0, acc0, _ = evaluate()
    losses, accs = [loss0], [acc0]
    for epoch in range(1, epochs + 1):
        opt.zero_grad()                                          # 1. 지난 기울기 지우기
        loss = nn.binary_cross_entropy_with_logits(model(xt), y)  # 2. 순전파 + 손실
        loss.backward()                                          # 3. 역전파
        opt.step()                                               # 4. 파라미터 갱신
        l, a, _ = evaluate()
        losses.append(l)
        accs.append(a)
        if verbose and (epoch % 10 == 0 or epoch == 1):
            log(f"epoch {epoch:3d}  loss {l:.4f}  acc {a * 100:5.1f}%")
    _, _, prob = evaluate()
    return {"losses": losses, "accs": accs, "model": model, "probs": prob}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="he", choices=["zero", "random", "xavier", "he"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=None, help="기본: adam 0.05, sgd 0.5")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    log = Logger(f"train_xor_{args.init}.log")

    log(f"XOR 학습: init={args.init}, optimizer={args.optimizer}, epochs={args.epochs}, seed={args.seed}")
    r = train(args.init, args.optimizer, args.lr, args.epochs, args.seed, log=log)
    X, y = make_xor()
    log("\n입력   정답  예측 확률")
    for xi, yi, pi in zip(X, y, r["probs"]):
        log(f"{xi.astype(int)}  {int(yi[0])}     {pi[0]:.4f}")

    first = next((i for i, l in enumerate(r["losses"]) if l < 0.1), None)
    final_loss, final_acc = r["losses"][-1], r["accs"][-1]
    ok = final_loss < 0.1 or final_acc >= 0.95
    log(f"\n최종 loss {final_loss:.4f}, 정확도 {final_acc * 100:.0f}%"
          f"{f', loss < 0.1 첫 도달 epoch {first}' if first is not None else ', loss < 0.1 도달 못 함'}")
    log(f"명세 기준 (loss < 0.1 또는 정확도 95% 이상): {'통과' if ok else '미달'}")

    if args.init == "zero":
        log(f"Zero Init: epoch 0 loss {r['losses'][0]:.4f} → epoch {args.epochs} loss {final_loss:.4f}"
              f" (변화 {final_loss - r['losses'][0]:+.2e})")
        hidden_w = r["model"].layers[0].W.data
        log(f"첫 층 가중치가 모두 0인가: {np.all(hidden_w == 0)}  (은닉 뉴런 8개가 끝까지 같은 값)")

    log.close()

if __name__ == "__main__":
    main()
