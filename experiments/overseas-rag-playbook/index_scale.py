"""索引规模实验：数据量变大后，FLAT（暴力检索）和 HNSW（近似检索）在写入耗时、查询耗时、召回率上的差别。

单独运行，不要接在长流程的末尾：实测在主流程末尾灌十万条向量时，进程内的引擎崩溃过一次。
各方向等概率的随机向量没有邻域结构，是近似索引的最坏情况；真实语义向量是成簇的，所以再加一组带主题簇的向量做对照。

用法：
    python index_scale.py --sizes 10000,100000
"""
import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from pymilvus import DataType, MilvusClient

VECTOR_DIM = 1024
INSERT_BATCH = 2000
QUERY_COUNT = 30
TOP_K = 10
HNSW_PARAMS = {"M": 16, "efConstruction": 200}
HNSW_EF_SEARCHES = (128, 512)
CLUSTER_COUNT = 500
CLUSTER_NOISE = 0.6
DEFAULT_SIZES = "10000,100000"


def normalize(matrix):
    return (matrix / np.linalg.norm(matrix, axis=1, keepdims=True)).astype("float32")


def uniform_sampler(rng):
    """各方向等概率的随机单位向量。"""
    return lambda count: normalize(rng.normal(size=(count, VECTOR_DIM)))


def clustered_sampler(rng):
    """先抽 500 个中心，每个向量取一个中心再加噪声，模拟同一主题的块聚在一起。"""
    centers = normalize(rng.normal(size=(CLUSTER_COUNT, VECTOR_DIM)))
    produced = 0

    def sample(count):
        nonlocal produced
        picked = centers[np.arange(produced, produced + count) % CLUSTER_COUNT]
        produced += count
        return normalize(picked + rng.normal(size=(count, VECTOR_DIM)) * CLUSTER_NOISE)

    return sample


DISTRIBUTIONS = (("随机向量", uniform_sampler), ("带 500 个主题簇的向量", clustered_sampler))


def build_collection(client, name, index_type, vectors):
    """建集合并把同一批向量按同样顺序灌进去。两种索引必须装同样的数据，召回率才有意义。"""
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type=index_type, metric_type="IP",
                           params=HNSW_PARAMS if index_type == "HNSW" else {})
    client.create_collection(name, schema=schema, index_params=index_params)
    started = time.perf_counter()
    for start in range(0, len(vectors), INSERT_BATCH):
        client.insert(name, [{"vector": vector} for vector in vectors[start:start + INSERT_BATCH].tolist()])
    client.flush(name)
    return time.perf_counter() - started


def search(client, name, queries, ef=128):
    started = time.perf_counter()
    results = client.search(name, data=queries, limit=TOP_K, search_params={"params": {"ef": ef}})
    query_ms = (time.perf_counter() - started) * 1000 / QUERY_COUNT
    return query_ms, [sorted(hit["id"] for hit in hits) for hits in results]


def recall_of(found_lists, truth_lists):
    return sum(len(set(found) & set(truth)) / TOP_K for found, truth in zip(found_lists, truth_lists)) / QUERY_COUNT


def compare_one(db_path, size, label, make_sampler):
    """每次对比用一个全新的库：Lite 在用过的库里删掉集合再建同名集合会报文件已存在。"""
    db_path = db_path.with_name(f"{db_path.stem}_{size}_{abs(hash(label)) % 100000}.db")
    shutil.rmtree(db_path, ignore_errors=True)
    client = MilvusClient(str(db_path))
    try:
        rng = np.random.default_rng(7)
        sampler = make_sampler(rng)
        vectors = sampler(size)
        queries = vectors[-QUERY_COUNT:].tolist()
        flat_seconds = build_collection(client, "kb_flat", "FLAT", vectors)
        flat_query_ms, truth = search(client, "kb_flat", queries)
        hnsw_seconds = build_collection(client, "kb_hnsw", "HNSW", vectors)
        parts = []
        for ef in HNSW_EF_SEARCHES:
            query_ms, found = search(client, "kb_hnsw", queries, ef)
            parts.append(f"ef={ef} 时召回率 {recall_of(found, truth):.1%}、单次查询 {query_ms:.1f} 毫秒")
        print(f"【E9 索引规模】{size} 条 {VECTOR_DIM} 维{label}：FLAT 写入 {flat_seconds:.1f} 秒、单次查询 {flat_query_ms:.1f} 毫秒；"
              f"HNSW 建索引 {hnsw_seconds:.1f} 秒，" + "，".join(parts) + f"（top-{TOP_K} 召回率以暴力检索的结果为准）", flush=True)
    finally:
        client.close()
        shutil.rmtree(db_path, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help="逗号分隔的向量条数")
    args = parser.parse_args()
    db_path = Path(tempfile.gettempdir()) / "rag_playbook_index_scale.db"
    for size in (int(item) for item in args.sizes.split(",") if int(item) > 0):
        for label, make_sampler in DISTRIBUTIONS:
            compare_one(db_path, size, label, make_sampler)


if __name__ == "__main__":
    main()
