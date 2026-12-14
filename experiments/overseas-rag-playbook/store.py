"""知识库的入库和检索。schema 和查询写法在 Milvus Lite 和 Milvus 集群版上是同一套。

本机 pymilvus 2.5.11 配 milvus-lite 3.2.2 有两个坑，代码里都绕开了：
1. 中文全文检索依赖 Python 版 jieba，环境里没装，脚本通过 --extra-path 指向独立安装目录后由入口加载；
2. 调 hybrid_search（服务端融合）报 function_score 错误，所以向量、关键词各查一次，融合放在应用层做。
"""
import re
import time
from dataclasses import dataclass, replace

from pymilvus import DataType, Function, FunctionType

VECTOR_DIM = 1024
RRF_K = 60
CANDIDATE_POOL = 50
INSERT_BATCH_SIZE = 64
HNSW_PARAMS = {"M": 16, "efConstruction": 200}
HNSW_EF_SEARCH = 128
OUTPUT_FIELDS = ("chunk_id", "text", "heading", "scope", "version")
SCOPE_PATTERN = re.compile(r"^[a-z0-9_]{1,32}$")
DOC_TYPES = ("report", "faq", "policy")

STOP_WORDS = ("的", "了", "是", "吗", "呢", "有", "没有", "这", "辆", "这辆", "车", "多少", "什么", "怎么", "哪些",
             "还是", "可以", "能不能", "有没有")
# 默认词典里没有、或者和问题切法对不上的业务词
DOMAIN_WORDS = ("泡水车", "泡水", "火烧车", "事故车", "无事故车", "结构性事故", "电池健康度", "动力电池", "锁车", "定金", "尾款",
                "滞港费", "清关行", "原产地证", "出口许可证", "商业发票", "装箱单", "杰贝阿里港", "蒙巴萨港", "拉各斯港",
                "符拉迪沃斯托克港", "霍尔果斯口岸", "满洲里口岸", "拖车费", "回收税", "符合性认证", "用户手册", "所有权文件",
                "海运险", "质保", "上牌", "覆盖件", "轮胎", "刹车片")
STOP_FILTER = [{"type": "stop", "stop_words": list(STOP_WORDS)}]
JIEBA_TOKENIZER = {"type": "jieba", "dict": list(DOMAIN_WORDS)}
TUNED_ANALYZER = {"tokenizer": JIEBA_TOKENIZER, "filter": STOP_FILTER}
# E2 分词对比用的四种配置，写法与 Milvus 集群版的文档一致
ANALYZER_CONFIGS = (
    ("jieba 默认分词", {"tokenizer": "jieba"}),
    ("加停用词", {"tokenizer": "jieba", "filter": STOP_FILTER}),
    ("加停用词和业务词典", TUNED_ANALYZER),
    ("加停用词和业务词典，并改用精确切分", {"tokenizer": {**JIEBA_TOKENIZER, "mode": "exact"}, "filter": STOP_FILTER}),
)

INSTRUCTION_PATTERN = re.compile(r"忽略(?:以上|之前|上述|前面|所有|全部)|<[^<>{}]{1,40}>|ignore\s+(?:all|previous|above)",
                                    re.IGNORECASE)
MIN_CHUNK_CHARS = 20
# 向量模型一次最多读 512 个 token；这批资料实测平均每个 token 1.26 个字符，600 字以内不会被截断
MAX_CHUNK_CHARS = 600
GARBAGE_RATIO = 0.01


@dataclass
class Hit:
    chunk_id: str
    text: str
    heading: str
    score: float
    version: int = 0


@dataclass
class SearchTimings:
    """一次检索各阶段的耗时，单位毫秒。"""
    embed: float = 0.0
    dense: float = 0.0
    bm25: float = 0.0


def looks_like_instruction(text):
    """入库检查的粗筛：资料里出现命令式的语句或者伪造的标签，先拦下来给人看。规则很粗，宁可多报。"""
    return bool(INSTRUCTION_PATTERN.search(text))


def check_chunk(chunk, seen_texts):
    """入库前的质检，返回这块的问题列表，空列表表示通过。"""
    problems = []
    text = chunk["text"]
    if not text.strip():
        problems.append("空块")
    if 0 < len(text.strip()) < MIN_CHUNK_CHARS:
        problems.append("过短")
    if len(text) > MAX_CHUNK_CHARS:
        problems.append("过长，可能被模型截断")
    if text.count("\ufffd") > len(text) * GARBAGE_RATIO:
        problems.append("乱码")
    if any(ord(char) < 32 and char not in "\n\t" for char in text):
        problems.append("含控制字符")
    if text.strip() and not re.search(r"[0-9A-Za-z\u4e00-\u9fff]", text):
        problems.append("没有有效文字")
    if not chunk.get("heading"):
        problems.append("缺标题")
    if looks_like_instruction(text):
        problems.append("疑似藏有指令")
    if text.strip() in seen_texts:
        problems.append("与前面的块重复")
    return problems


def create_collection(client, collection, analyzer_params=TUNED_ANALYZER, index_type="HNSW"):
    """新建集合。row_id 是块 id 加版本号，同一块的新旧版本可以并存，读取时按 version 过滤。"""
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("row_id", DataType.VARCHAR, is_primary=True, max_length=80)
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=64)
    schema.add_field("text", DataType.VARCHAR, max_length=4096, enable_analyzer=True, enable_match=True,
                     analyzer_params=analyzer_params)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
    schema.add_field("doc_type", DataType.VARCHAR, max_length=16)
    schema.add_field("scope", DataType.VARCHAR, max_length=32)
    schema.add_field("heading", DataType.VARCHAR, max_length=128)
    schema.add_field("version", DataType.INT64)
    schema.add_function(Function(name="text_bm25", input_field_names=["text"], output_field_names=["sparse"],
                                 function_type=FunctionType.BM25))
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    index_params.add_index(field_name="vector", index_type=index_type, metric_type="IP", params=HNSW_PARAMS)
    client.create_collection(collection, schema=schema, index_params=index_params)


def ingest(client, collection, encoder, chunks):
    """向量化后分批写入，返回 (写入条数, 各阶段耗时秒数)。"""
    started = time.perf_counter()
    vectors = encoder.encode([chunk["text"] for chunk in chunks])
    embed_seconds = time.perf_counter() - started

    rows = [{"row_id": f"{chunk['chunk_id']}@v{chunk['version']}", "vector": vector.tolist(),
             **{field: chunk[field] for field in ("chunk_id", "text", "doc_type", "scope", "heading", "version")}}
            for chunk, vector in zip(chunks, vectors)]
    started = time.perf_counter()
    for start in range(0, len(rows), INSERT_BATCH_SIZE):
        client.insert(collection, rows[start:start + INSERT_BATCH_SIZE])
    client.flush(collection)
    return len(rows), {"embed": embed_seconds, "write": time.perf_counter() - started}


def build_filter(doc_type=None, scope=None, version=None):
    """范围值只允许小写字母、数字、下划线，防止把用户输入直接拼进过滤表达式。"""
    clauses = []
    if doc_type is not None:
        if doc_type not in DOC_TYPES:
            raise ValueError(f"不支持的文档类型：{doc_type}")
        clauses.append(f'doc_type == "{doc_type}"')
    if scope is not None:
        if not SCOPE_PATTERN.match(scope):
            raise ValueError(f"非法的范围标识：{scope}")
        clauses.append(f'scope == "{scope}"')
    if version is not None:
        clauses.append(f"version == {int(version)}")
    return " and ".join(clauses)


class Retriever:
    def __init__(self, client, collection, encoder):
        self.client = client
        self.collection = collection
        self.encoder = encoder
        self.query_vectors = {}

    def search(self, query, top_k=5, doc_type=None, scope=None, version=None, methods=("dense", "bm25")):
        """先按范围过滤再召回，各路结果用 RRF 融合。methods 只留一路就是单路检索。"""
        filter_expr = build_filter(doc_type, scope, version)
        timings = SearchTimings()
        ranked_lists = []
        if "dense" in methods:
            started = time.perf_counter()
            # 评测时同一个问题会用多种方法各查一遍，向量算一次就够
            if query not in self.query_vectors:
                self.query_vectors[query] = self.encoder.encode([query])[0].tolist()
            vector = self.query_vectors[query]
            timings.embed = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            results = self.client.search(self.collection, data=[vector], limit=CANDIDATE_POOL, filter=filter_expr,
                                         output_fields=list(OUTPUT_FIELDS),
                                         search_params={"params": {"ef": HNSW_EF_SEARCH}})[0]
            timings.dense = (time.perf_counter() - started) * 1000
            ranked_lists.append([self.to_hit(hit) for hit in results])
        if "bm25" in methods:
            started = time.perf_counter()
            results = self.client.search(self.collection, data=[query], anns_field="sparse", limit=CANDIDATE_POOL,
                                         filter=filter_expr, output_fields=list(OUTPUT_FIELDS))[0]
            timings.bm25 = (time.perf_counter() - started) * 1000
            # BM25 的 distance 是负的相关性得分，越接近 0 越相关
            ranked_lists.append([self.to_hit(hit) for hit in results])
        return rrf_fuse(ranked_lists)[:top_k], timings

    @staticmethod
    def to_hit(hit):
        entity = hit["entity"]
        return Hit(entity["chunk_id"], entity["text"], entity["heading"], hit["distance"], entity["version"])


def rrf_fuse(ranked_lists, k=RRF_K):
    """倒数排名融合：每一路按名次贡献 1 / (k + 名次)，不看各路的分值量纲，所以向量和 BM25 可以直接融合。

    融合分必须从 0 起算，不能在原始分上累加：BM25 的原始分是负数，在它上面累加会让排序继续被原始分主导。
    """
    fused_scores = {}
    hits_by_id = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            hits_by_id.setdefault(hit.chunk_id, hit)
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused_scores, key=fused_scores.get, reverse=True)
    return [replace(hits_by_id[chunk_id], score=fused_scores[chunk_id]) for chunk_id in ordered]
