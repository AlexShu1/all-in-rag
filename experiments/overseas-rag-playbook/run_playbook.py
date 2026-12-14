"""出海研发团队 RAG 落地实战的配套实验：入库、检索、生成、评测一条命令跑完。

知识库是合成的，结论只说明机制，不代表线上指标。需要调用模型的步骤要环境变量 GLM_KEY，
没有密钥时加 --no-llm 只跑检索侧。多语言问题集先由 translate_queries.py 生成到 data/。
索引规模实验不在这里跑，单独运行 index_scale.py。

用法：
    python run_playbook.py --model /path/to/bge-m3 [--reranker /path/to/bge-reranker-v2-m3]
        [--extra-path /path/to/jieba 所在目录] [--no-llm] > results.log
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR.parents[1] / "code"))

from pymilvus import MilvusClient

import knowledge_base as kb
import store
from embedding import DenseEncoder, Reranker
from experiments_generation import STRONG_MODEL, Usage, answer_report, foreign_report, injection_report, latency_report
from experiments_retrieval import (
    analyzer_probe, analyzer_report, chunking_report, filter_first, ingest_report, multilingual_report, quality_report,
    rerank_report, version_switch_report, wording_report,
)
from service_smoke_test import run as service_smoke_test
from llm_settings import GLM_MODEL, get_openai_client

COLLECTION = "kb_chunks"
DB_PATH = BASE_DIR / "data" / "rag_playbook.db"
CACHE_PATH = BASE_DIR / "data" / "queries_multilingual.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/tmp/xmind_batch/models/bge-m3", help="BGE-M3 的本地目录")
    parser.add_argument("--reranker", default="", help="bge-reranker-v2-m3 的本地目录，不传就跳过重排实验")
    parser.add_argument("--extra-path", default="", help="额外加进 sys.path 的目录，比如独立安装的 jieba")
    parser.add_argument("--no-llm", action="store_true", help="不调用模型，跳过生成、注入、延迟里和模型有关的步骤")
    parser.add_argument("--analyzer-probe", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.extra_path:
        sys.path.append(args.extra_path)
    if args.analyzer_probe:
        analyzer_probe(json.loads(args.analyzer_probe), args.model)
        sys.exit(0)
    return args


def load_cache():
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return None


def run_ingest(args):
    chunks = kb.build_chunks()
    questions = kb.build_questions()
    shutil.rmtree(DB_PATH, ignore_errors=True)
    store_client = MilvusClient(str(DB_PATH))
    encoder = DenseEncoder(args.model)
    if store_client.has_collection(COLLECTION):
        store_client.drop_collection(COLLECTION)
    store.create_collection(store_client, COLLECTION)
    ingest_report(store_client, DB_PATH, COLLECTION, encoder, chunks)
    quality_report(chunks)
    return store_client, encoder, chunks, questions


def run_retrieval(args, store_client, encoder, questions, reranker):
    answerable = [question for question in questions if question["expect"] == "answer"]
    report_questions = [question for question in answerable if question["doc_type"] == "report"]
    retriever = store.Retriever(store_client, COLLECTION, encoder)
    filter_first(retriever, report_questions)
    analyzer_report(args.model, args.extra_path, retriever, answerable)
    wording_report(store_client, encoder, retriever, report_questions)
    multilingual_report(retriever, answerable, load_cache())
    if reranker is not None:
        rerank_report(retriever, reranker, answerable, load_cache())
    chunking_report(store_client, encoder, [question for question in answerable if question["doc_type"] == "faq"])


def run_generation(args, store_client, encoder, questions, reranker, default_model):
    client = get_openai_client()
    retriever = store.Retriever(store_client, COLLECTION, encoder)
    models = [default_model, STRONG_MODEL]
    usage = Usage()
    answer_report(client, models, retriever, questions, usage)
    foreign_report(client, default_model, retriever, questions, load_cache(), usage)
    injection_report(client, models, retriever, usage)
    latency_report(client, default_model, retriever, reranker, questions, load_cache(), usage)
    usage.report()
    service_smoke_test(DB_PATH, args.extra_path)


def main():
    args = parse_args()
    store_client, encoder, chunks, questions = run_ingest(args)
    reranker = Reranker(args.reranker) if args.reranker else None
    run_retrieval(args, store_client, encoder, questions, reranker)
    if not args.no_llm:
        run_generation(args, store_client, encoder, questions, reranker, GLM_MODEL)
    version_switch_report(store_client, COLLECTION, encoder, chunks)


if __name__ == "__main__":
    main()
