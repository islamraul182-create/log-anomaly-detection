import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOKENIZER_PATH = os.path.join(os.path.dirname(BASE_DIR), "albert-base-v2-tokenizer")  # 上级目录（src）拼接
