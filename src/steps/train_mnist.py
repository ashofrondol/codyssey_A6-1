"""MNIST 분류: 손글씨 숫자 60,000장으로 1 epoch 학습하고 테스트 10,000장으로 정확도를 잰다.

    uv run python src/steps/train_mnist.py                     # 784 → 256 → 128 → 10, He, Adam, 1 epoch
    uv run python src/steps/train_mnist.py --epochs 3 --init xavier

데이터는 data_utils.mnist가 UBYTE 파일을 직접 파싱해 읽고, DataLoader가 미니배치로 자른다.
성공 기준(명세): 1 epoch 정확도 80% 이상.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
import nn
import optim
from core import Tensor, no_grad
from data_utils import DataLoader, load_mnist
from utils import Logger


def accuracy(model, X, y, batch=2000):
    """평가 모드로 정확도를 잰다 (그래프를 만들지 않아 빠르다)."""
    model.eval()
    correct = 0
    with no_grad():
        for i in range(0, len(X), batch):
            logits = model(Tensor(X[i:i + batch])).data
            correct += int((logits.argmax(axis=1) == y[i:i + batch]).sum())
    model.train()
    return correct / len(X)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="he", choices=["zero", "random", "xavier", "he"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=None, help="기본: adam 0.001, sgd 0.05")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    lr = args.lr if args.lr is not None else (0.001 if args.optimizer == "adam" else 0.05)

    default = args.init == "he" and args.optimizer == "adam"
    log = Logger("train_mnist.log" if default else f"train_mnist_{args.init}_{args.optimizer}.log")
    rng = np.random.default_rng(args.seed)
    Xtr, ytr, Xte, yte = load_mnist()
    log(f"MNIST: 학습 {Xtr.shape}, 테스트 {Xte.shape}, 픽셀 0~1로 정규화")

    model = nn.mlp([784, 256, 128, 10], activation="relu", init=args.init, rng=rng)
    opt = optim.Adam(model.parameters(), lr=lr) if args.optimizer == "adam" else optim.SGD(model.parameters(), lr=lr)
    n_params = sum(p.size for p in model.parameters())
    log(f"모델: {model}\n파라미터 {n_params:,}개, init={args.init}, optimizer={args.optimizer}(lr={lr}), "
        f"batch={args.batch_size}, seed={args.seed}")
    log(f"학습 전 테스트 정확도: {accuracy(model, Xte, yte) * 100:.2f}%")

    loader = DataLoader(Xtr, ytr, batch_size=args.batch_size, shuffle=True, rng=rng)
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        running = []
        for it, (xb, yb) in enumerate(loader, 1):
            opt.zero_grad()
            loss = nn.cross_entropy(model(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            running.append(loss.item())
            if it % 200 == 0:
                log(f"epoch {epoch} iter {it:4d}/{len(loader)}  최근 200 배치 평균 loss {np.mean(running[-200:]):.4f}")
        test_acc = accuracy(model, Xte, yte)
        log(f"== epoch {epoch} 끝: 학습 loss 평균 {np.mean(running):.4f}, 테스트 정확도 {test_acc * 100:.2f}% "
            f"({time.time() - start:.1f}초)")

    train_acc = accuracy(model, Xtr, ytr)
    log(f"\n최종: 학습 정확도 {train_acc * 100:.2f}%, 테스트 정확도 {test_acc * 100:.2f}%")
    log(f"명세 기준 (1 epoch 정확도 80% 이상): {'통과' if test_acc >= 0.8 else '미달'}")
    log.close()


if __name__ == "__main__":
    main()
