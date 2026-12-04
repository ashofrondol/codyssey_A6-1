"""MNIST 로더: gzip으로 압축된 IDX(UBYTE) 파일을 직접 파싱해 NumPy 배열로 읽는다.

IDX 파일 구조 (정수는 모두 4바이트, 큰 자리부터 적는 big-endian)
    이미지 파일: [매직 2051][개수][행 28][열 28] + 픽셀 바이트(개수 × 28 × 28, 0~255)
    라벨 파일  : [매직 2049][개수]               + 라벨 바이트(개수, 0~9)

다운로드는 표준 라이브러리 urllib만 쓴다. 이미 받은 파일은 다시 받지 않는다.
원래 주소(yann.lecun.com)는 2026-11 기준 파일이 없어, Torchvision이 쓰는 미러를 차례로 시도한다.
"""

import gzip
import os
import urllib.request

import numpy as np

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", 2051, 60000),
    "train_labels": ("train-labels-idx1-ubyte.gz", 2049, 60000),
    "test_images": ("t10k-images-idx3-ubyte.gz", 2051, 10000),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", 2049, 10000),
}
DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "mnist")


def download(filename, data_dir=DEFAULT_DIR):
    """filename을 data_dir에 받는다. 이미 있으면 그대로 쓴다. 미러를 차례로 시도한다."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, filename)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    errors = []
    for base in MIRRORS:
        try:
            print(f"  내려받는 중: {base}{filename}")
            urllib.request.urlretrieve(base + filename, path + ".part")
            os.replace(path + ".part", path)
            return path
        except Exception as e:  # 다음 미러로
            errors.append(f"{base}: {e}")
    raise RuntimeError("MNIST를 받지 못했다.\n" + "\n".join(errors))


def parse_idx(path, expected_magic, expected_count):
    """IDX 파일 하나를 읽어 NumPy 배열로. 헤더의 매직 넘버와 개수로 파일이 온전한지 확인한다."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, count = np.frombuffer(raw[:8], dtype=">i4")  # big-endian 4바이트 정수 2개
    if magic != expected_magic or count != expected_count:
        raise ValueError(f"{os.path.basename(path)} 헤더 이상: magic={magic}, count={count}")
    if magic == 2051:  # 이미지
        rows, cols = np.frombuffer(raw[8:16], dtype=">i4")
        data = np.frombuffer(raw[16:], dtype=np.uint8)
        return data.reshape(count, rows, cols)
    return np.frombuffer(raw[8:], dtype=np.uint8)  # 라벨


def load_mnist(data_dir=DEFAULT_DIR, flatten=True, normalize=True, dtype=np.float32):
    """MNIST를 (X_train, y_train, X_test, y_test)로 돌려준다.

    Args:
        flatten: True면 이미지를 (N, 784)로 편다 (완전연결층 입력).
        normalize: True면 픽셀 0~255를 0~1로 나눈다. 입력 크기가 크면 첫 층 출력이 커져 학습이 불안정해진다.
    """
    arrays = {}
    for key, (fname, magic, count) in FILES.items():
        arrays[key] = parse_idx(download(fname, data_dir), magic, count)
    out = []
    for split in ("train", "test"):
        X = arrays[f"{split}_images"].astype(dtype)
        if normalize:
            X /= 255.0
        if flatten:
            X = X.reshape(len(X), -1)
        out += [X, arrays[f"{split}_labels"].astype(np.int64)]
    return tuple(out)
