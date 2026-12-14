"""E5：数据量变大后，暴力检索和近似索引的差别。单独起一个进程跑，不接在长流程后面。

向量是带主题簇的合成向量（十万条真实文本来不及向量化）。查询向量取自数据本身，召回率以暴力检索的结果为准。
用法：
    python scale_lab.py --sizes 10000,100000
"""
import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from pymilvus import DataType, MilvusClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SCALE_SEED, VECTOR_DIM, clustered_sampler, uniform_sampler  # noqa: E402

INSERT_BATCH = 2000
QUERY_COUNT = 50
LIMIT = 10
MILLISECOND = 1000
DEFAULT_SIZES = "10000,100000"
LABEL_SUFFIX_RANGE = 100000
HNSW_PARAMS = {"M": 16, "efConstruction": 200}
HNSW_EFS = (64, 256, 512)
# 本机版会忽略建索引时的簇数，固定建成 128 个簇（见 E2），所以只扫 nprobe
IVF_NLIST = 128
IVF_NPROBES = (8, 32, 64, 128)
DISTRIBUTIONS = (("随机向量", uniform_sampler), ("带 500 个主题簇的向量", clustered_sampler))


def build(client, name, index_type, vectors, params):
    """建集合并写入，再单独计时建索引。写入和建索引分开量，才能看出时间花在哪一步。"""
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type=index_type, metric_type="IP", params=params)
    client.create_collection(name, schema=schema)
    started = time.perf_counter()
    for start in range(0, len(vectors), INSERT_BATCH):
        client.insert(name, [{"id": start + offset, "vector": vector.tolist()} for offset, vector in enumerate(vectors[start:start + INSERT_BATCH])])
    client.flush(name)
    insert_seconds = time.perf_counter() - started
    started = time.perf_counter()
    client.create_index(name, index_params)
    client.load_collection(name)
    return insert_seconds, time.perf_counter() - started


def measure(client, name, queries, params):
    started = time.perf_counter()
    results = client.search(name, data=queries, limit=LIMIT, search_params={"params": params})
    query_ms = (time.perf_counter() - started) * MILLISECOND / len(queries)
    return query_ms, [[int(hit["id"]) for hit in hits] for hits in results]


def recall_of(found, truth):
    return sum(len(set(hits) & set(wanted)) / LIMIT for hits, wanted in zip(found, truth)) / len(found)


def compare_one(db_path, size, label, sampler):
    """每次对比用一个全新的库：在本机版里删掉集合再建同名集合会报文件已存在。"""
    db_path = db_path.with_name(f"{db_path.stem}_{size}_{abs(hash(label)) % LABEL_SUFFIX_RANGE}.db")
    shutil.rmtree(db_path, ignore_errors=True)
    client = MilvusClient(str(db_path))
    try:
        vectors = sampler(size)
        queries = vectors[-QUERY_COUNT:].tolist()
        insert_seconds, flat_seconds = build(client, "kb_flat", "FLAT", vectors, {})
        flat_ms, truth = measure(client, "kb_flat", queries, {})
        _, hnsw_seconds = build(client, "kb_hnsw", "HNSW", vectors, HNSW_PARAMS)
        parts = []
        for ef in HNSW_EFS:
            query_ms, found = measure(client, "kb_hnsw", queries, {"ef": ef})
            parts.append(f"HNSW ef={ef} 召回 {recall_of(found, truth):.1%}、单次查询 {query_ms:.1f} 毫秒")
        _, ivf_seconds = build(client, "kb_ivf", "IVF_FLAT", vectors, {"nlist": IVF_NLIST})
        for nprobe in IVF_NPROBES:
            query_ms, found = measure(client, "kb_ivf", queries, {"nprobe": nprobe})
            parts.append(f"IVF_FLAT nprobe={nprobe} 召回 {recall_of(found, truth):.1%}、单次查询 {query_ms:.1f} 毫秒")
        print(f"【E5 规模】{size} 条 1024 维{label}：写入 {insert_seconds:.1f} 秒；FLAT 建索引 {flat_seconds:.1f} 秒、单次查询 {flat_ms:.1f} 毫秒；"
              f"HNSW 建索引 {hnsw_seconds:.1f} 秒；IVF_FLAT nlist={IVF_NLIST} 建索引 {ivf_seconds:.1f} 秒；" + "；".join(parts), flush=True)
    finally:
        client.close()
        shutil.rmtree(db_path, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help="逗号分隔的向量条数")
    args = parser.parse_args()
    rng = np.random.default_rng(SCALE_SEED)
    db_path = Path(tempfile.gettempdir()) / "milvus_index_scale.db"
    for size in (int(item) for item in args.sizes.split(",") if int(item) > 0):
        for label, make_sampler in DISTRIBUTIONS:
            compare_one(db_path, size, label, make_sampler(rng))


if __name__ == "__main__":
    main()
