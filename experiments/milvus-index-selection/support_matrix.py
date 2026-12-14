"""E1：本机向量库到底支持哪些索引。

几件事分开试：
    建集合时带索引参数（early）    本机版这一步不校验类型，什么都能“建成功”
    写入后再建索引（late）          这一步才真正建索引，不支持的类型在这里报错
    建好后不带查询参数直接查（noparams）  看会不会退回到默认参数
    先加载 torch 再建索引（torch）  向量化用的深度学习库会不会和向量库冲突
    标量索引（scalar）、分区键等写法（feature）
每种组合放在单独的子进程里：不支持的情况有可能不是报错而是直接把进程弄崩。
用法：
    python support_matrix.py                       跑全部组合
    python support_matrix.py --probe late:HNSW:IP  只试一种，给子进程用
"""
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from pymilvus import DataType, MilvusClient

# 本机的 numpy 走 Accelerate，矩阵乘法会报一串假的溢出告警（向量库内部也在用），不是真的算错了
warnings.filterwarnings("ignore", message=".*(divide by zero|overflow|invalid value) encountered in matmul")

PROBE_DIM = 64
PROBE_ROWS = 2000
SPARSE_NON_ZERO = 8
TENANT_COUNT = 7
TAG_FIELD = "tag"
VECTOR_FIELD = "vector"
COLLECTION = "probe"
HNSW_BUILD = {"M": 16, "efConstruction": 200}
IVF_BUILD = {"nlist": 16}
GRAPH_SEARCH = {"ef": 32}
IVF_SEARCH = {"nprobe": 4}
PROBE_TIMEOUT_SECONDS = 180
ERROR_LINE_WIDTH = 150

# (索引类型, 度量, 建索引参数)
FLOAT_INDEXES = (
    ("FLAT", "IP", {}), ("FLAT", "COSINE", {}), ("FLAT", "L2", {}), ("BRUTE_FORCE", "IP", {}),
    ("AUTOINDEX", "IP", {}),
    ("HNSW", "IP", HNSW_BUILD), ("HNSW_SQ", "IP", HNSW_BUILD),
    ("HNSW_PQ", "IP", {**HNSW_BUILD, "m": 16}), ("HNSW_PRQ", "IP", {**HNSW_BUILD, "m": 16, "nbits": 8}),
    ("IVF_FLAT", "IP", IVF_BUILD), ("IVF_SQ8", "IP", IVF_BUILD),
    ("IVF_PQ", "IP", {**IVF_BUILD, "m": 16, "nbits": 8}),
    ("IVF_RABITQ", "IP", IVF_BUILD), ("IVF_RABITQ_FASTSCAN", "IP", IVF_BUILD),
    ("DISKANN", "IP", {}), ("SCANN", "IP", IVF_BUILD), ("AISAQ", "IP", {}),
    ("FAISS", "IP", {"faiss_index_name": "IVF16,Flat"}),
    ("GPU_CAGRA", "IP", {}), ("GPU_IVF_FLAT", "IP", {}), ("GPU_BRUTE_FORCE", "IP", {}),
)
BINARY_INDEXES = (("BIN_FLAT", "HAMMING", {}), ("BIN_IVF_FLAT", "HAMMING", IVF_BUILD))
SPARSE_INDEXES = (("SPARSE_INVERTED_INDEX", "IP", {}),)
VECTOR_INDEX_TABLES = FLOAT_INDEXES + BINARY_INDEXES + SPARSE_INDEXES
GRAPH_INDEXES = ("HNSW", "HNSW_SQ", "HNSW_PQ", "HNSW_PRQ", "AISAQ", "AUTOINDEX")
TORCH_PROBES = (("HNSW", "IP", HNSW_BUILD), ("IVF_FLAT", "IP", IVF_BUILD), ("FLAT", "IP", {}))
NO_PARAM_PROBES = (("FLAT", "IP", {}), ("AUTOINDEX", "IP", {}), ("HNSW", "IP", HNSW_BUILD), ("HNSW_SQ", "IP", HNSW_BUILD),
                   ("IVF_FLAT", "IP", IVF_BUILD), ("IVF_SQ8", "IP", IVF_BUILD))
SCALAR_INDEXES = (
    ("VARCHAR", "INVERTED"), ("VARCHAR", "BITMAP"), ("VARCHAR", "TRIE"),
    ("INT64", "INVERTED"), ("INT64", "BITMAP"), ("INT64", "STL_SORT"),
)
FEATURES = ("partition_key", "partition_key_isolation", "iterative_filter_hint", "partition", "search_iterator")


def vector_kind(index_type):
    if index_type.startswith("SPARSE"):
        return "sparse"
    return "binary" if index_type.startswith("BIN") else "float"


def make_vectors(rng, kind):
    if kind == "sparse":
        return [{int(index): float(rng.random()) for index in rng.choice(PROBE_DIM, SPARSE_NON_ZERO, replace=False)} for _ in range(PROBE_ROWS)]
    bits = rng.integers(0, 2, size=(PROBE_ROWS, PROBE_DIM)).astype("uint8")
    matrix = np.packbits(bits, axis=1) if kind == "binary" else rng.normal(size=(PROBE_ROWS, PROBE_DIM)).astype("float32")
    return [matrix[row].tolist() for row in range(PROBE_ROWS)]


def rows_of(vectors, extra_of=None):
    return [{"id": row, VECTOR_FIELD: vectors[row], **(extra_of(row) if extra_of else {})} for row in range(PROBE_ROWS)]


def open_probe(work_dir):
    client = MilvusClient(str(Path(work_dir) / "probe.db"))
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    return client, schema


def search_params_of(index_type):
    if index_type in GRAPH_INDEXES:
        return {"params": GRAPH_SEARCH}
    return {"params": IVF_SEARCH} if "IVF" in index_type or index_type == "SCANN" else {"params": {}}


def vector_index_params(client, index_type, metric, params):
    index_params = client.prepare_index_params()
    index_params.add_index(field_name=VECTOR_FIELD, index_type=index_type, metric_type=metric, params=params)
    return index_params


def probe_vector_index(mode, index_type, metric, params):
    with tempfile.TemporaryDirectory() as work_dir:
        client, schema = open_probe(work_dir)
        try:
            kind = vector_kind(index_type)
            data_types = {"float": DataType.FLOAT_VECTOR, "binary": DataType.BINARY_VECTOR, "sparse": DataType.SPARSE_FLOAT_VECTOR}
            if kind == "sparse":
                schema.add_field(VECTOR_FIELD, data_types[kind])
            else:
                schema.add_field(VECTOR_FIELD, data_types[kind], dim=PROBE_DIM)
            index_params = vector_index_params(client, index_type, metric, params)
            # 建集合时就带上索引参数：本机版只是把它记下来，不会真的去建
            if mode == "early":
                client.create_collection(COLLECTION, schema=schema, index_params=index_params)
            else:
                client.create_collection(COLLECTION, schema=schema)
            vectors = make_vectors(np.random.default_rng(11), kind)
            client.insert(COLLECTION, rows_of(vectors))
            # 先落盘再建索引：数据还在内存里没落盘时，建索引这一步没东西可建，什么类型都不会报错
            client.flush(COLLECTION)
            if mode != "early":
                client.create_index(COLLECTION, index_params)
            client.load_collection(COLLECTION)
            search_params = {} if mode == "noparams" else search_params_of(index_type)
            hits = client.search(COLLECTION, data=[vectors[0]], limit=5, search_params=search_params, anns_field=VECTOR_FIELD)[0]
            indexed_rows = client.describe_index(COLLECTION, VECTOR_FIELD).get("indexed_rows")
            print(f"OK 查到 {len(hits)} 条，库里登记已建索引 {indexed_rows} 行", flush=True)
        finally:
            client.close()


def probe_scalar_index(field_type, index_type):
    with tempfile.TemporaryDirectory() as work_dir:
        client, schema = open_probe(work_dir)
        try:
            is_text = field_type == "VARCHAR"
            schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=PROBE_DIM)
            schema.add_field(TAG_FIELD, DataType.VARCHAR if is_text else DataType.INT64, **({"max_length": 32} if is_text else {}))
            index_params = vector_index_params(client, "FLAT", "IP", {})
            index_params.add_index(field_name=TAG_FIELD, index_type=index_type)
            client.create_collection(COLLECTION, schema=schema)
            rng = np.random.default_rng(11)
            vectors = make_vectors(rng, "float")
            tag_of = (lambda row: f"t{row % TENANT_COUNT}") if is_text else (lambda row: row % TENANT_COUNT)
            client.insert(COLLECTION, rows_of(vectors, lambda row: {TAG_FIELD: tag_of(row)}))
            client.create_index(COLLECTION, index_params)
            client.load_collection(COLLECTION)
            condition = 'tag == "t1"' if is_text else "tag == 1"
            hits = client.search(COLLECTION, data=[vectors[0]], limit=5, filter=condition, search_params={"params": {}})[0]
            print(f"OK 过滤后查到 {len(hits)} 条", flush=True)
        finally:
            client.close()


def probe_feature(feature):
    """分区键、迭代过滤、手工分区、搜索迭代器这几个功能在本机版本能不能用。"""
    with tempfile.TemporaryDirectory() as work_dir:
        client, schema = open_probe(work_dir)
        try:
            uses_graph = feature == "partition_key_isolation"
            index_type = "HNSW" if uses_graph else "FLAT"
            schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=PROBE_DIM)
            schema.add_field("tenant", DataType.VARCHAR, max_length=32, is_partition_key=feature.startswith("partition_key"))
            index_params = vector_index_params(client, index_type, "IP", HNSW_BUILD if uses_graph else {})
            if feature.startswith("partition_key"):
                isolation = {"is_partition_key_isolation": True} if uses_graph else {}
                index_params.add_index(field_name="tenant", index_type="INVERTED", params=isolation)
            client.create_collection(COLLECTION, schema=schema)
            if feature == "partition":
                client.create_partition(COLLECTION, "p_east")
            vectors = make_vectors(np.random.default_rng(11), "float")
            client.insert(COLLECTION, rows_of(vectors, lambda row: {"tenant": f"t{row % TENANT_COUNT}"}),
                          partition_name="p_east" if feature == "partition" else None)
            client.create_index(COLLECTION, index_params)
            client.load_collection(COLLECTION)
            if feature == "search_iterator":
                iterator = client.search_iterator(COLLECTION, data=[vectors[0]], batch_size=20, limit=60)
                batch_sizes = []
                while True:
                    batch = iterator.next()
                    if not batch:
                        break
                    batch_sizes.append(len(batch))
                print(f"OK 迭代器分 {len(batch_sizes)} 批累计取到 {sum(batch_sizes)} 条", flush=True)
                return
            search_params = {"params": GRAPH_SEARCH} if uses_graph else {"params": {}}
            if feature == "iterative_filter_hint":
                search_params = {"params": {}, "hints": "iterative_filter"}
            options = {"filter": 'tenant == "t1"'} if feature.startswith("partition_key") or feature == "iterative_filter_hint" else {}
            if feature == "partition":
                options["partition_names"] = ["p_east"]
            hits = client.search(COLLECTION, data=[vectors[0]], limit=5, search_params=search_params, **options)[0]
            print(f"OK 查到 {len(hits)} 条", flush=True)
        finally:
            client.close()


def run_probe(spec):
    category, first, second = spec.split(":", 2)
    if category == "scalar":
        probe_scalar_index(first, second)
        return
    if category == "feature":
        probe_feature(first)
        return
    if category == "torch":
        import torch  # noqa: F401

        table = TORCH_PROBES
    else:
        table = NO_PARAM_PROBES if category == "noparams" else VECTOR_INDEX_TABLES
    params = next((item[2] for item in table if item[0] == first and item[1] == second), None)
    if params is None:
        raise ValueError(f"没有这种组合：{spec}")
    probe_vector_index("late" if category == "torch" else category, first, second, dict(params))


def all_specs():
    specs = [f"{mode}:{name}:{metric}" for mode in ("early", "late") for name, metric, _ in VECTOR_INDEX_TABLES]
    specs += [f"{mode}:{name}:{metric}" for mode, table in (("noparams", NO_PARAM_PROBES), ("torch", TORCH_PROBES)) for name, metric, _ in table]
    specs += [f"scalar:{field}:{index}" for field, index in SCALAR_INDEXES]
    specs += [f"feature:{name}:-" for name in FEATURES]
    return specs


def last_error_line(stderr_text):
    lines = [line.strip() for line in stderr_text.splitlines() if line.strip()]
    return lines[-1][:ERROR_LINE_WIDTH] if lines else "没有错误输出"


def judge(done):
    if done.returncode == 0:
        return done.stdout.strip().splitlines()[-1] if done.stdout.strip() else "OK"
    if done.returncode < 0:
        return f"进程崩溃（信号 {-done.returncode}）"
    return "报错 " + last_error_line(done.stderr)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        run_probe(sys.argv[2])
        return
    for spec in all_specs():
        try:
            done = subprocess.run([sys.executable, "-I", __file__, "--probe", spec], capture_output=True, text=True, timeout=PROBE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            print(f"【E1 支持矩阵】{spec} -> 超时", flush=True)
            continue
        print(f"【E1 支持矩阵】{spec} -> {judge(done)}", flush=True)


if __name__ == "__main__":
    main()
