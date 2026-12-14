"""实验数据：仓库里的真实文本切成小块后的向量，另附规模实验用的合成向量和精确最近邻。

真实向量用来比较各种索引，因为它有真实语义数据的邻域结构；规模实验要十万条，向量化来不及，改用带主题簇的合成向量。
本模块不能导入 torch：同一个进程里先加载 torch 再让本机版向量库建图索引，进程会直接崩溃（见 E1），向量化放在 encode_corpus.py 单独跑。
"""
import logging
import re
import warnings
from pathlib import Path

import numpy as np

# 本机的 numpy 走 Accelerate，矩阵乘法会报一串假的溢出告警（向量库内部也在用），不是真的算错了
warnings.filterwarnings("ignore", message=".*(divide by zero|overflow|invalid value) encountered in matmul")
# 本机版建索引失败时除了抛异常，还会往标准错误打一遍堆栈；结果日志里只留我们自己打的一行结论
logging.getLogger("milvus_lite").setLevel(logging.CRITICAL)

CORPUS_DIRS = ("data", "docs", "notes", "Extra-chapter")
WINDOW_CHARS = 80
STEP_CHARS = 60
MIN_LINE_CHARS = 12
MIN_CJK_RATIO = 0.25
MAX_CHUNKS = 10000
QUERY_COUNT = 200
VECTOR_DIM = 1024
TENANT_COUNT = 100
CATEGORY_COUNT = 10
CLUSTER_COUNT = 500
CLUSTER_NOISE = 0.6
SCALE_SEED = 7

CODE_FENCE = re.compile(r"```.*?```", re.S)
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
HTML_TAG = re.compile(r"<[^>]{1,80}>")
MARKS = re.compile(r"[#*>`_|\-]+")
URL = re.compile(r"https?://\S+")
WHITESPACE = re.compile(r"\s+")
CJK = re.compile(r"[\u4e00-\u9fff]")


def clean_file(path):
    """去掉代码块、链接地址和各种排版符号，只留正文。"""
    text = CODE_FENCE.sub(" ", path.read_text(encoding="utf-8", errors="ignore"))
    kept = []
    for line in text.splitlines():
        line = HTML_TAG.sub(" ", LINK.sub(r"\1", line))
        line = URL.sub(" ", MARKS.sub(" ", line))
        line = WHITESPACE.sub(" ", line).strip()
        if len(line) >= MIN_LINE_CHARS:
            kept.append(line)
    return " ".join(kept)


def collect_chunks(repo_root):
    files = sorted(path for name in CORPUS_DIRS for path in (Path(repo_root) / name).rglob("*.md"))
    chunks = []
    for path in files:
        text = clean_file(path)
        # 小于一个窗口的文件就不切了，避免出现只有几个字的块
        chunks += [text[start:start + WINDOW_CHARS] for start in range(0, max(len(text) - WINDOW_CHARS, 0) + 1, STEP_CHARS)]
    solid = [chunk for chunk in chunks if len(CJK.findall(chunk)) >= len(chunk) * MIN_CJK_RATIO]
    return list(dict.fromkeys(solid))[:MAX_CHUNKS]


def query_rows(row_count):
    return np.linspace(0, row_count - 1, QUERY_COUNT).astype("int64")


def exact_topk(vectors, query_indices, limit, eligible=None):
    """精确最近邻，直接算点积，当作召回率的基准。eligible 给定时只在其中的行里找，返回的还是原始行号。"""
    database = vectors if eligible is None else vectors[eligible]
    scores = vectors[query_indices] @ database.T
    # 先粗筛出前 limit 个再排序，比整体排序省时间
    rough = np.argpartition(-scores, limit - 1, axis=1)[:, :limit]
    order = np.argsort(np.take_along_axis(-scores, rough, axis=1), axis=1, kind="stable")
    top = np.take_along_axis(rough, order, axis=1)
    return top if eligible is None else eligible[top]


def tenant_of(row):
    return f"t{row % TENANT_COUNT}"


def category_of(row):
    return f"c{row % CATEGORY_COUNT}"


def normalize(matrix):
    return (matrix / np.linalg.norm(matrix, axis=1, keepdims=True)).astype("float32")


def uniform_sampler(rng):
    """各方向等概率的随机单位向量，没有邻域结构，是近似索引的最坏情况。"""
    return lambda count: normalize(rng.normal(size=(count, VECTOR_DIM)).astype("float32"))


def clustered_sampler(rng):
    """先抽 500 个中心，每个向量取一个中心再加噪声，模拟同一主题的块聚在一起。"""
    centers = normalize(rng.normal(size=(CLUSTER_COUNT, VECTOR_DIM)).astype("float32"))
    produced = 0

    def sample(count):
        nonlocal produced
        picked = centers[np.arange(produced, produced + count) % CLUSTER_COUNT]
        produced += count
        return normalize(picked + rng.normal(size=(count, VECTOR_DIM)).astype("float32") * CLUSTER_NOISE)

    return sample
