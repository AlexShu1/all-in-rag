"""文本到元数据过滤器的 Milvus 版本。

与 02_text_to_metadata_filter.py 相比只换了执行层：
SelfQueryRetriever = 查询构造链 + 向量库翻译器 + 向量库自查询，
这里保留 LangChain 的查询构造链，把后两步换成「结构化过滤翻译成 Milvus 表达式」和 MilvusClient.search。
"""
import logging
import sys
from pathlib import Path
from typing import Optional, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_settings import get_chat_llm

from langchain.chains.query_constructor.base import AttributeInfo, load_query_constructor_runnable
from langchain_community.document_loaders import BiliBiliLoader
from langchain_core.structured_query import Comparison, Comparator, Operation, Operator
from langchain_huggingface import HuggingFaceEmbeddings
from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient

logging.basicConfig(level=logging.INFO)

COLLECTION_NAME = "bili_self_query_demo"
MILVUS_URI = "http://localhost:19530"  # 服务器模式
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
VIDEO_URLS = [
    "https://www.bilibili.com/video/BV1Bo4y1A7FU",
    "https://www.bilibili.com/video/BV1ug4y157xA",
    "https://www.bilibili.com/video/BV1yh411V7ge",
]
QUERIES = ["时间最短的视频", "时长大于600秒的视频"]
DOCUMENT_CONTENTS = "记录视频标题、作者、观看次数等信息的视频元数据"
DEFAULT_TOP_K = 4  # 与 SelfQueryRetriever 的默认 k 一致
HNSW_INDEX_PARAMS = {"M": 16, "efConstruction": 256}
SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"ef": 128}}

METADATA_FIELD_INFO = [
    AttributeInfo(name="title", description="视频标题（字符串）", type="string"),
    AttributeInfo(name="author", description="视频作者（字符串）", type="string"),
    AttributeInfo(name="view_count", description="视频观看次数（整数）", type="integer"),
    AttributeInfo(name="length", description="视频长度（整数）", type="integer"),
]

# contain/like 的语义与 Milvus 的 like 通配符不对等，不开放给 LLM，避免解析出翻译不了的条件
COMPARATOR_TO_MILVUS = {
    Comparator.EQ: "==",
    Comparator.NE: "!=",
    Comparator.GT: ">",
    Comparator.GTE: ">=",
    Comparator.LT: "<",
    Comparator.LTE: "<=",
}
ALLOWED_OPERATORS = [Operator.AND, Operator.OR, Operator.NOT]


def load_video_documents():
    documents = []
    try:
        for document in BiliBiliLoader(video_urls=VIDEO_URLS).load():
            original = document.metadata
            document.metadata = {
                "title": original.get("title", "未知标题"),
                "author": original.get("owner", {}).get("name", "未知作者"),
                "source": original.get("bvid", "未知ID"),
                "view_count": original.get("stat", {}).get("view", 0),
                "length": original.get("duration", 0),
            }
            documents.append(document)
    except Exception as e:
        print(f"加载BiliBili视频失败: {str(e)}")

    if not documents:
        print("没有成功加载任何视频，程序退出")
        sys.exit(1)
    return documents


def build_video_collection(milvus_client, documents, embed_model):
    if milvus_client.has_collection(COLLECTION_NAME):
        milvus_client.drop_collection(COLLECTION_NAME)

    vectors = embed_model.embed_documents([document.page_content for document in documents])
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=len(vectors[0])),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="author", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="view_count", dtype=DataType.INT64),
        FieldSchema(name="length", dtype=DataType.INT64),
    ]
    schema = CollectionSchema(fields, description="B站视频元数据自查询")
    milvus_client.create_collection(collection_name=COLLECTION_NAME, schema=schema)

    # 演示只用元数据做过滤和展示，字幕正文不入库
    rows = [
        {
            "vector": vector,
            "title": document.metadata["title"],
            "author": document.metadata["author"],
            "view_count": document.metadata["view_count"],
            "length": document.metadata["length"],
        }
        for document, vector in zip(documents, vectors)
    ]
    milvus_client.insert(collection_name=COLLECTION_NAME, data=rows)

    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="vector", index_type="HNSW", metric_type="COSINE", params=HNSW_INDEX_PARAMS
    )
    milvus_client.create_index(collection_name=COLLECTION_NAME, index_params=index_params)
    milvus_client.load_collection(collection_name=COLLECTION_NAME)


def to_milvus_literal(value):
    if isinstance(value, str):
        # 字符串字面量用双引号包裹，值里的反斜杠和双引号必须转义，否则会拼出非法或被篡改的表达式
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, (int, float)):
        return str(value)
    raise ValueError(f"Milvus 表达式不支持的取值类型: {type(value).__name__}")


def to_milvus_expr(structured_filter: Optional[Union[Comparison, Operation]]) -> str:
    """把 LangChain 的结构化过滤翻译成 Milvus 布尔表达式，没有过滤条件时返回空串。"""
    if structured_filter is None:
        return ""
    if isinstance(structured_filter, Comparison):
        comparator = COMPARATOR_TO_MILVUS[structured_filter.comparator]
        value = to_milvus_literal(structured_filter.value)
        return f"{structured_filter.attribute} {comparator} {value}"

    arguments = structured_filter.arguments
    if structured_filter.operator == Operator.NOT:
        if len(arguments) != 1:
            raise ValueError("not 只能取反一个条件")
        return f"not ({to_milvus_expr(arguments[0])})"
    # 嵌套的操作式自带括号，比较式是原子项，所以子条件不需要再逐个包括号
    conjunction = " and " if structured_filter.operator == Operator.AND else " or "
    conditions = [to_milvus_expr(argument) for argument in arguments]
    return f"({conjunction.join(conditions)})"


def print_videos(hits):
    if not hits:
        print("未找到匹配的视频")
        return
    for hit in hits:
        video = hit["entity"]
        print(f"标题: {video['title']}")
        print(f"作者: {video['author']}")
        print(f"观看次数: {video['view_count']}")
        print(f"时长: {video['length']}秒")
        print("=" * 50)


def run_query(query_constructor, milvus_client, embed_model, query):
    print(f"\n--- 查询: '{query}' ---")
    structured_query = query_constructor.invoke({"query": query})
    filter_expr = to_milvus_expr(structured_query.filter)
    limit = structured_query.limit or DEFAULT_TOP_K
    print(f"语义查询: {structured_query.query!r}")
    print(f"元数据过滤: {structured_query.filter}")
    print(f"Milvus 表达式: {filter_expr or '（无过滤）'}")
    print(f"返回条数: {limit}")

    hits = milvus_client.search(
        collection_name=COLLECTION_NAME,
        data=[embed_model.embed_query(structured_query.query)],
        filter=filter_expr,
        limit=limit,
        output_fields=["title", "author", "view_count", "length"],
        search_params=SEARCH_PARAMS,
    )[0]
    print_videos(hits)


def main():
    documents = load_video_documents()
    embed_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
    milvus_client = MilvusClient(uri=MILVUS_URI)
    query_constructor = load_query_constructor_runnable(
        get_chat_llm(temperature=0),
        DOCUMENT_CONTENTS,
        METADATA_FIELD_INFO,
        allowed_comparators=list(COMPARATOR_TO_MILVUS),
        allowed_operators=ALLOWED_OPERATORS,
        enable_limit=True,
    )
    build_video_collection(milvus_client, documents, embed_model)

    try:
        for query in QUERIES:
            run_query(query_constructor, milvus_client, embed_model, query)
    finally:
        # 查询依赖 LLM，解析失败会抛异常，集合的清理不能留在循环之后
        milvus_client.release_collection(COLLECTION_NAME)
        milvus_client.drop_collection(COLLECTION_NAME)


if __name__ == "__main__":
    main()
