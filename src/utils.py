"""스크립트 공용 도구: 화면 출력을 로그 파일에도 남기는 Logger."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 맨 위 (src/의 부모)
LOG_DIR = os.path.join(ROOT, "logs")
FIG_DIR = os.path.join(ROOT, "figures")


class Logger:
    """log("...")는 화면에 출력하고 logs/<이름>.log에도 같은 줄을 쓴다."""

    def __init__(self, name):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, name)
        self.f = open(self.path, "w", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()

    def close(self):
        self.f.close()
