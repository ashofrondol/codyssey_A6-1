"""미니배치 DataLoader: 데이터를 섞고 batch_size씩 잘라 돌려준다 (torch.utils.data를 쓰지 않는다)."""

import numpy as np


class DataLoader:
    """for xb, yb in DataLoader(X, y, batch_size=64, shuffle=True, rng=rng): ...

    매 epoch 처음에 인덱스를 섞는다. 마지막 배치는 batch_size보다 작을 수 있다.
    """

    def __init__(self, X, y, batch_size=64, shuffle=True, rng=None):
        if len(X) != len(y):
            raise ValueError("X와 y의 개수가 다르다.")
        self.X, self.y = X, y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = rng if rng is not None else np.random.default_rng()

    def __len__(self):
        return (len(self.X) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        idx = self.rng.permutation(len(self.X)) if self.shuffle else np.arange(len(self.X))
        for start in range(0, len(idx), self.batch_size):
            b = idx[start:start + self.batch_size]
            yield self.X[b], self.y[b]
