"""E2 到 E4、E6、E7：在一万条真实向量上比较各种索引，看参数、过滤条件和返回条数各自怎么影响召回与延迟。

召回率的基准是用矩阵乘法直接算出来的精确最近邻；延迟是逐条查询的中位数，包含客户端的开销。
本文件和它导入的模块都不能加载 torch：加载过 torch 的进程再建图索引或倒排查引会直接崩溃（见 E1）。
"""
import contextlib
import shutil
import time
from pathlib import Path

import faiss
import numpy as np
from pymilvus import DataType, MilvusClient

from dataset import VECTOR_DIM, category_of, exact_topk, query_rows, tenant_of

COLLECTION = "kb"
INSERT_BATCH = 1000
LIMIT = 10
MILLISECOND = 1000
MB = 1024 * 1024
STAGES = ("baseline", "hnsw", "ivf", "buildparams", "unlisted", "filter", "topk", "realscale", "files")
HNSW_BUILD = {"M": 16, "efConstruction": 200}
HNSW_EF_SWEEP = (16, 32, 64, 128, 256, 512)
HNSW_SQ_EFS = (32, 64, 128, 256)
AUTOINDEX_PROBES = (("按 ef 传参", "ef", {"ef": 64}), ("按 nprobe 传参", "nprobe", {"nprobe": 8}))
IVF_NLIST = 128
IVF_NPROBE_SWEEP = (1, 2, 4, 8, 16, 32, 64, 128)
IVF_SETTINGS = ("IVF_FLAT", "IVF_SQ8")
# 把建索引参数取极端值，和常规配置比：查询结果一样、索引文件里的簇数一样，说明这些参数没有被用上
HNSW_BUILD_PROBES = (HNSW_BUILD, {"M": 2, "efConstruction": 1}, {"M": 64, "efConstruction": 2000})
HNSW_BUILD_PROBE_EFS = (16, 64)
NLIST_PROBES = (IVF_NLIST, 8, 1024)
# 建索引时可能不报错、但官方说明里没列为本机支持的类型，用来验证“没报错不等于真建了”
UNLISTED_INDEXES = ("IVF_PQ", "IVF_RABITQ", "DISKANN", "SCANN", "AISAQ", "GPU_CAGRA", "FAISS")
UNLISTED_BUILD_PARAMS = {"IVF_PQ": {"nlist": IVF_NLIST, "m": 64, "nbits": 8}, "IVF_RABITQ": {"nlist": IVF_NLIST}, "SCANN": {"nlist": IVF_NLIST},
                         "FAISS": {"faiss_index_name": "IVF128,Flat"}}
FILTER_INDEXES = (("FLAT", {}, {}), ("HNSW", HNSW_BUILD, {"ef": 64}), ("IVF_FLAT", {"nlist": IVF_NLIST}, {"nprobe": 8}))
FILTER_CASES = (("不过滤", None, None), ("按租户等值过滤", "tenant", tenant_of), ("按类目等值过滤", "category", category_of))
TOPKS = (10, 100, 1000)
TOPK_INDEXES = (("FLAT", {}, lambda limit: {}), ("HNSW", HNSW_BUILD, lambda limit: {"ef": 2 * limit}),
                ("IVF_FLAT", {"nlist": IVF_NLIST}, lambda limit: {"nprobe": 32}))
REAL_SCALES = (2000, 5000, 10000)
REAL_SCALE_INDEXES = (("FLAT", {}, {}), ("HNSW", HNSW_BUILD, {"ef": 64}), ("IVF_FLAT", {"nlist": IVF_NLIST}, {"nprobe": 8}))
SIZE_INDEXES = (("FLAT", {}), ("HNSW", HNSW_BUILD), ("HNSW_SQ", HNSW_BUILD), ("IVF_FLAT", {"nlist": IVF_NLIST}), ("IVF_SQ8", {"nlist": IVF_NLIST}))
FIELD_VALUES = {"tenant": tenant_of, "category": category_of}


def dir_size(path):
    if path.is_dir():
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) / MB
    return path.stat().st_size / MB if path.exists() else 0.0


def build_collection(client, db_path, vectors, index_type, params, scalar_fields=(), scalar_index=True):
    """按“建集合、写入、建索引、加载”的顺序来，量建索引耗时和库文件大小。"""
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
    for field in scalar_fields:
        schema.add_field(field, DataType.VARCHAR, max_length=16)
    client.create_collection(COLLECTION, schema=schema)
    for start in range(0, len(vectors), INSERT_BATCH):
        end = min(start + INSERT_BATCH, len(vectors))
        client.insert(COLLECTION, [{"id": row, "vector": vectors[row].tolist(), **{field: FIELD_VALUES[field](row) for field in scalar_fields}}
                                   for row in range(start, end)])
    client.flush(COLLECTION)
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type=index_type, metric_type="IP", params=params)
    # 官方建议给过滤字段建标量索引；本机版只支持 INVERTED。对照项不建标量索引，看它到底有没有用
    if scalar_index:
        for field in scalar_fields:
            index_params.add_index(field_name=field, index_type="INVERTED")
    started = time.perf_counter()
    client.create_index(COLLECTION, index_params)
    build_seconds = time.perf_counter() - started
    client.load_collection(COLLECTION)
    return build_seconds, dir_size(db_path)


@contextlib.contextmanager
def built(work_dir, label, vectors, index_type, params, scalar_fields=(), scalar_index=True):
    """每种配置用一个全新的库，库文件大小才只反映这一种索引。"""
    db_path = Path(work_dir) / f"{label}.db"
    shutil.rmtree(db_path, ignore_errors=True)
    client = MilvusClient(str(db_path))
    try:
        yield client, build_collection(client, db_path, vectors, index_type, params, scalar_fields, scalar_index)
    finally:
        client.close()
        shutil.rmtree(db_path, ignore_errors=True)


def search(client, queries, limit, params, filters=None):
    latencies, found = [], []
    for position, vector in enumerate(queries):
        started = time.perf_counter()
        hits = client.search(COLLECTION, data=[vector.tolist()], limit=limit, search_params={"params": params},
                             filter=filters[position] if filters else "")[0]
        latencies.append((time.perf_counter() - started) * MILLISECOND)
        found.append([int(hit["id"]) for hit in hits])
    return found, latencies


def recall_of(found, truth, limit=LIMIT):
    return np.mean([len(set(hits) & set(wanted)) / limit for hits, wanted in zip(found, truth)])


def agreement_of(left, right):
    return np.mean([set(one) == set(two) for one, two in zip(left, right)])


def build_note(stats):
    seconds, size = stats
    return f"建索引 {seconds:.1f} 秒，库文件 {size:.1f} MB"


def result_note(found, truth, latencies, limit=LIMIT):
    return f"召回 {recall_of(found, truth, limit):.1%}、中位延迟 {float(np.median(latencies)):.2f} 毫秒"


def baseline_stage(work_dir, vectors, queries, truth, query_indices):
    with built(work_dir, "flat", vectors, "FLAT", {}) as (client, stats):
        found, latencies = search(client, queries, LIMIT, {})
        print(f"【E2 基准】FLAT：top-{LIMIT} {result_note(found, truth, latencies)}（{build_note(stats)}）", flush=True)
    # 自动选型到底选了什么：拿 HNSW 做参照，看同样传参时结果是否逐条一致
    with built(work_dir, "hnsw", vectors, "HNSW", HNSW_BUILD) as (client, _):
        reference = {key: search(client, queries, LIMIT, params)[0] for _, key, params in AUTOINDEX_PROBES}
    with built(work_dir, "autoindex", vectors, "AUTOINDEX", {}) as (client, stats):
        for name, key, params in AUTOINDEX_PROBES:
            found, latencies = search(client, queries, LIMIT, params)
            print(f"【E2 自动选型】AUTOINDEX（{name}）：top-{LIMIT} {result_note(found, truth, latencies)}，"
                  f"和 HNSW 同样传参的结果逐条一致 {agreement_of(found, reference[key]):.1%}（{build_note(stats)}）", flush=True)


def hnsw_stage(work_dir, vectors, queries, truth, query_indices):
    with built(work_dir, "hnsw", vectors, "HNSW", HNSW_BUILD) as (client, stats):
        for ef in HNSW_EF_SWEEP:
            found, latencies = search(client, queries, LIMIT, {"ef": ef})
            print(f"【E2 HNSW】M={HNSW_BUILD['M']} efConstruction={HNSW_BUILD['efConstruction']}：ef={ef} {result_note(found, truth, latencies)}"
                  f"（{build_note(stats)}）", flush=True)
    with built(work_dir, "hnsw_sq", vectors, "HNSW_SQ", HNSW_BUILD) as (client, stats):
        for ef in HNSW_SQ_EFS:
            found, latencies = search(client, queries, LIMIT, {"ef": ef})
            print(f"【E2 HNSW_SQ】M={HNSW_BUILD['M']} efConstruction={HNSW_BUILD['efConstruction']}：ef={ef} {result_note(found, truth, latencies)}"
                  f"（{build_note(stats)}）", flush=True)


def ivf_stage(work_dir, vectors, queries, truth, query_indices):
    for index_type in IVF_SETTINGS:
        with built(work_dir, f"{index_type}_nlist{IVF_NLIST}", vectors, index_type, {"nlist": IVF_NLIST}) as (client, stats):
            for nprobe in IVF_NPROBE_SWEEP:
                found, latencies = search(client, queries, LIMIT, {"nprobe": nprobe})
                print(f"【E2 {index_type}】nlist={IVF_NLIST}：nprobe={nprobe} {result_note(found, truth, latencies)}（{build_note(stats)}）", flush=True)


def cluster_count_of(db_path):
    """把库目录里的索引文件读出来，数它实际有多少个簇。"""
    index_file = next(db_path.rglob("*.idx"))
    return faiss.extract_index_ivf(faiss.read_index(str(index_file))).nlist


def buildparams_stage(work_dir, vectors, queries, truth, query_indices):
    """建索引参数有没有被用上：取极端值和常规配置比。查询结果一样、索引文件里的簇数一样，就是没用上。"""
    reference = {}
    for position, params in enumerate(HNSW_BUILD_PROBES):
        label = f"buildparams_hnsw_{position}"
        with built(work_dir, label, vectors, "HNSW", params) as (client, stats):
            for ef in HNSW_BUILD_PROBE_EFS:
                found, latencies = search(client, queries, LIMIT, {"ef": ef})
                if position == 0:
                    reference[ef] = found
                    comparison = "，作为参照"
                else:
                    comparison = f"，和常规配置的结果逐条一致 {agreement_of(found, reference[ef]):.1%}"
                print(f"【E2 建索引参数】HNSW M={params['M']} efConstruction={params['efConstruction']}：ef={ef} {result_note(found, truth, latencies)}"
                      f"{comparison}（{build_note(stats)}）", flush=True)
    for position, nlist in enumerate(NLIST_PROBES):
        label = f"buildparams_ivf_{position}"
        with built(work_dir, label, vectors, "IVF_FLAT", {"nlist": nlist}) as (client, stats):
            db_path = Path(work_dir) / f"{label}.db"
            print(f"【E2 建索引参数】IVF_FLAT 要求 nlist={nlist}：索引文件里实际有 {cluster_count_of(db_path)} 个簇（{build_note(stats)}）", flush=True)


def unlisted_stage(work_dir, vectors, queries, truth, query_indices):
    for index_type in UNLISTED_INDEXES:
        try:
            with built(work_dir, f"unlisted_{index_type}", vectors, index_type, UNLISTED_BUILD_PARAMS.get(index_type, {})) as (client, _):
                print(f"【E2 未列入支持范围的类型】{index_type}：建索引成功", flush=True)
        except Exception as error:
            print(f"【E2 未列入支持范围的类型】{index_type}：建索引失败 {str(error)[:110]}", flush=True)


def filter_truth(vectors, query_indices, key_of):
    """带过滤条件时，精确最近邻只在和查询同组的行里找。"""
    if key_of is None:
        return exact_topk(vectors, query_indices, LIMIT)
    return [exact_topk(vectors, [row], LIMIT, np.array([other for other in range(len(vectors)) if key_of(other) == key_of(row)]))[0]
            for row in query_indices]


def filter_stage(work_dir, vectors, queries, truth, query_indices):
    for index_type, params, search_params in FILTER_INDEXES:
        for scalar_index in (True, False):
            # 过滤字段始终要有，对照的只是建没建标量索引
            with built(work_dir, f"filter_{index_type}_{int(scalar_index)}", vectors, index_type, params, ("tenant", "category"), scalar_index) as (client, _):
                for name, field, key_of in FILTER_CASES:
                    filters = [f'{field} == "{key_of(row)}"' for row in query_indices] if field else None
                    found, latencies = search(client, queries, LIMIT, search_params, filters)
                    returned = float(np.mean([len(hits) for hits in found]))
                    print(f"【E3 过滤】{index_type}，过滤字段{'有' if scalar_index else '没有'}标量索引：{name} 召回 "
                          f"{recall_of(found, filter_truth(vectors, query_indices, key_of)):.1%}、平均返回 {returned:.1f} 条、"
                          f"中位延迟 {float(np.median(latencies)):.2f} 毫秒", flush=True)


def topk_stage(work_dir, vectors, queries, truth, query_indices):
    for index_type, params, search_params_of in TOPK_INDEXES:
        with built(work_dir, f"topk_{index_type}", vectors, index_type, params) as (client, _):
            for limit in TOPKS:
                found, latencies = search(client, queries, limit, search_params_of(limit))
                print(f"【E4 返回条数】{index_type}：top-{limit} {result_note(found, exact_topk(vectors, query_indices, limit), latencies, limit)}",
                      flush=True)


def realscale_stage(work_dir, vectors, queries, truth, query_indices):
    """真实向量从两千条加到一万条，看三种索引的延迟各涨多少。"""
    for rows in REAL_SCALES:
        subset = vectors[:rows]
        indices = query_rows(rows)
        subset_truth = exact_topk(subset, indices, LIMIT)
        parts = []
        for index_type, params, search_params in REAL_SCALE_INDEXES:
            with built(work_dir, f"realscale_{index_type}_{rows}", subset, index_type, params) as (client, _):
                found, latencies = search(client, subset[indices], LIMIT, search_params)
                parts.append(f"{index_type} {result_note(found, subset_truth, latencies)}")
        print(f"【E6 真实向量规模】{rows} 条：" + "；".join(parts), flush=True)


def file_breakdown(db_path):
    """库目录里除了索引文件，还有一份原始数据。只看合计，会把原始数据也算到索引头上。"""
    files = [item for item in db_path.rglob("*") if item.is_file()]
    index_bytes = sum(item.stat().st_size for item in files if item.suffix == ".idx")
    return (sum(item.stat().st_size for item in files) - index_bytes) / MB, index_bytes / MB


def files_stage(work_dir, vectors, queries, truth, query_indices):
    for index_type, params in SIZE_INDEXES:
        label = f"files_{index_type}"
        with built(work_dir, label, vectors, index_type, params) as (_, stats):
            data_mb, index_mb = file_breakdown(Path(work_dir) / f"{label}.db")
            print(f"【E7 库文件构成】{index_type}：原始数据 {data_mb:.1f} MB，索引文件 {index_mb:.1f} MB，合计 {stats[1]:.1f} MB", flush=True)


def run_stage(name, work_dir, vectors):
    query_indices = query_rows(len(vectors))
    queries = vectors[query_indices]
    truth = exact_topk(vectors, query_indices, LIMIT)
    context = (Path(work_dir), vectors, queries, truth, query_indices)
    stages = {"baseline": baseline_stage, "hnsw": hnsw_stage, "ivf": ivf_stage, "buildparams": buildparams_stage,
              "unlisted": unlisted_stage, "filter": filter_stage, "topk": topk_stage, "realscale": realscale_stage,
              "files": files_stage}
    stages[name](*context)
