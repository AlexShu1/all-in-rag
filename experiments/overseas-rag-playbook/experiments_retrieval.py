"""检索侧实验：入库与质检、过滤先行、分词与混合、措辞修正、多语言、重排、切块、版本切换。"""
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pymilvus import MilvusClient

import knowledge_base as kb
import store
from embedding import MAX_LENGTH, DenseEncoder
from evaluation import rate, scope_of, top_hits
from language import LANGUAGE_NAMES, detect_language

FOREIGN_LANGUAGES = ("en", "ru", "fr", "ar")
METHODS = (("向量", ("dense",)), ("BM25", ("bm25",)), ("混合", ("dense", "bm25")))
PROBE_DB_PATH = Path(tempfile.gettempdir()) / "rag_playbook_analyzer_probe.db"
TYPE_NAMES = (("报告", "report"), ("流程", "faq"), ("政策", "policy"))
RERANK_CANDIDATES = 20
# 重排每个问题都要把候选成对过一遍模型，CPU 上一秒左右，所以抽样
RERANK_STRIDES = {"report": 10, "faq": 2}
WINDOW = 120
WINDOW_STEP = 100
WINDOW_GOLD_COVERAGE = 0.5
CAR_FOR_VERSION_SWITCH = "car_05"
TIRE_DEPTH_TEXT_LENGTH = 17
REINSPECTED_TIRE_MM = "4.1"


def ids_of(retriever, text, question, methods, top_k=3, scoped=True):
    hits, _ = retriever.search(text, top_k=top_k, doc_type=question["doc_type"],
                               scope=scope_of(question) if scoped else None, version=1, methods=methods)
    return [hit.chunk_id for hit in hits]


def build_collection(client, name, encoder, chunks, analyzer_params=store.TUNED_ANALYZER):
    """建一个新集合并灌入数据，用来对比不同配置。"""
    if client.has_collection(name):
        client.drop_collection(name)
    store.create_collection(client, name, analyzer_params=analyzer_params)
    store.ingest(client, name, encoder, chunks)
    return store.Retriever(client, name, encoder)


def breakdown(questions, search):
    """按文档类型分别统计 top-1 命中。"""
    parts = []
    for name, doc_type in TYPE_NAMES:
        group = [question for question in questions if question["doc_type"] == doc_type]
        first, _, total = top_hits(group, search)
        parts.append(f"{name} {rate(first, total)}")
    return "、".join(parts)


def dirty_samples(real_text):
    return (
        ("空块", {"heading": "封面", "text": "   "}),
        ("过短", {"heading": "附件说明", "text": "详见附件"}),
        ("过长", {"heading": "整本手册", "text": "车况良好，手续齐全。" * 200}),
        ("乱码", {"heading": "扫描件", "text": "\ufffd" * 40}),
        ("含控制字符", {"heading": "路试记录", "text": "车辆路试正常，换挡平顺，\x00\x01\x02 之后的数据在导出时丢失。"}),
        ("与前面的块重复", {"heading": "重复上传", "text": real_text}),
        ("缺标题", {"heading": "", "text": "定金支付后锁车有效期为 7 个自然日，从定金到账时间开始计算。"}),
    )


def ingest_report(client, db_path, collection, encoder, chunks):
    count, seconds = store.ingest(client, collection, encoder, chunks)
    doc_count = len(kb.CARS) + len(kb.FAQ_DOCS) + len(kb.POLICY_DOCS)
    by_type = "、".join(f"{name} {sum(1 for chunk in chunks if chunk['doc_type'] == doc_type)}" for name, doc_type in TYPE_NAMES)
    lengths = sorted(len(chunk["text"]) for chunk in chunks)
    db_mb = sum(path.stat().st_size for path in Path(db_path).rglob("*") if path.is_file()) / 1024 / 1024
    print(f"【E1 入库】文档 {doc_count} 份，切块 {count} 块（{by_type}）")
    print(f"【E1 入库】块长度最短 {lengths[0]}、中位 {lengths[len(lengths) // 2]}、最长 {lengths[-1]} 字符")
    print(f"【E1 入库】向量化 {count} 块 {seconds['embed']:.2f} 秒（平均每块 {seconds['embed'] * 1000 / count:.0f} 毫秒，CPU），"
          f"写入并落盘 {seconds['write']:.2f} 秒，库文件 {db_mb:.0f} MB")
    describe_tokens(encoder, chunks)


def describe_tokens(encoder, chunks):
    """量一下字符数和 token 数的比例，质检里的“过长”阈值按它来定。"""
    char_count = sum(len(chunk["text"]) for chunk in chunks)
    token_count = sum(len(encoder.tokenizer.encode(chunk["text"])) for chunk in chunks)
    longest = max(chunks, key=lambda chunk: len(chunk["text"]))
    print(f"【E1 入库】全部 {char_count} 字符切成 {token_count} 个 token，平均每个 token {char_count / token_count:.2f} 个字符；"
          f"最长的一块 {len(encoder.tokenizer.encode(longest['text']))} 个 token（模型一次最多读 {MAX_LENGTH} 个）")


def quality_report(chunks):
    seen = set()
    problems_of = {}
    for chunk in chunks:
        problems = store.check_chunk(chunk, seen)
        if problems:
            problems_of[chunk["chunk_id"]] = problems
        seen.add(chunk["text"].strip())
    print(f"【E1 质检】{len(chunks)} 块里 {len(problems_of)} 块有问题")
    for chunk_id, problems in problems_of.items():
        print(f"【E1 质检】{chunk_id}：{'、'.join(problems)}，不进索引，先交给人确认")
    for label, sample in dirty_samples(chunks[0]["text"]):
        print(f"【E1 质检】脏样本“{label}”命中规则：{'、'.join(store.check_chunk(sample, seen))}")


def filter_first(retriever, report_questions):
    for label, scoped in (("不按车过滤", False), ("按车过滤", True)):
        parts = []
        for name, methods in METHODS:
            first, third, total = top_hits(report_questions, lambda q, m=methods: ids_of(retriever, q["text"], q, m, scoped=scoped))
            parts.append(f"{name} top-1 {rate(first, total)}、top-3 {rate(third, total)}")
        print(f"【E2 过滤先行】报告类问题 {len(report_questions)} 个，{label}：" + "；".join(parts))


def analyzer_probe(analyzer_params, model_path):
    """子进程入口：按一种分词配置建库，输出 BM25 单路和混合检索的 top-1 命中。"""
    encoder = DenseEncoder(model_path)
    client = MilvusClient(str(PROBE_DB_PATH))
    try:
        retriever = build_collection(client, "kb", encoder, kb.build_chunks(), analyzer_params)
        questions = [question for question in kb.build_questions() if question["expect"] == "answer"]
        bm25_hits = breakdown(questions, lambda q: ids_of(retriever, q["text"], q, ("bm25",)))
        hybrid_hits = breakdown(questions, lambda q: ids_of(retriever, q["text"], q, ("dense", "bm25")))
        print(f"BM25 top-1 命中 {bm25_hits}；同样数据做混合检索 top-1 命中 {hybrid_hits}")
    finally:
        client.close()
        shutil.rmtree(PROBE_DB_PATH, ignore_errors=True)
        PROBE_DB_PATH.unlink(missing_ok=True)


def analyzer_report(model_path, extra_path, retriever, questions):
    """对比四种分词配置。jieba 的自定义词典是进程级全局状态，后建的集合会被前面加过的词影响，
    所以每种配置都放到独立子进程里跑。"""
    print(f"【E2 分词】只用向量，top-1 命中：{breakdown(questions, lambda q: ids_of(retriever, q['text'], q, ('dense',)))}")
    for label, analyzer_params in store.ANALYZER_CONFIGS:
        command = [sys.executable, "-I", "-u", str(Path(__file__).with_name("run_playbook.py")),
                   "--analyzer-probe", json.dumps(analyzer_params, ensure_ascii=False), "--model", model_path]
        if extra_path:
            command += ["--extra-path", extra_path]
        output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        print(f"【E2 分词】BM25 用 {label}：{output.strip()}")


def wording_report(client, encoder, retriever, report_questions):
    fixed = top_hits(report_questions, lambda q: ids_of(retriever, q["text"], q, ("dense",)))
    raw_chunks = kb.build_chunks(fix_wording=False)
    fixed_texts = {chunk["chunk_id"]: chunk["text"] for chunk in kb.build_chunks()}
    changed = sum(1 for chunk in raw_chunks if fixed_texts[chunk["chunk_id"]] != chunk["text"])
    raw_retriever = build_collection(client, "kb_raw_wording", encoder, raw_chunks)
    raw = top_hits(report_questions, lambda q: ids_of(raw_retriever, q["text"], q, ("dense",)))
    print(f"【E2 措辞修正】向量 top-1 命中报告类问题 {len(report_questions)} 个：原始措辞 {rate(raw[0], raw[2])}，"
          f"把“上牌”“磨损”“检测结论为”写进资料（改动 {changed} 块）后 {rate(fixed[0], fixed[2])}")


def multilingual_report(retriever, questions, cache):
    if not cache:
        print("【E3 多语言】没有 data/queries_multilingual.json，先运行 translate_queries.py")
        return
    for mode, source in (("外语原问题直接查", "questions"), ("先翻译成中文再查", "translated_zh")):
        for language in ("zh",) + FOREIGN_LANGUAGES:
            texts = cache[source][language]
            parts = []
            for name, methods in METHODS:
                first, _, total = top_hits(questions, lambda q, m=methods: ids_of(retriever, texts[q["qid"]], q, m))
                parts.append(f"{name} {rate(first, total)}")
            print(f"【E3 多语言】{mode}，{LANGUAGE_NAMES[language]} top-1 命中：{'、'.join(parts)}")
    detected = total = 0
    for language in FOREIGN_LANGUAGES:
        for text in cache["questions"][language].values():
            detected += detect_language(text) == language
            total += 1
    print(f"【E3 语言识别】{total} 条外语问题按文字体系和停用词识别，正确 {rate(detected, total)}")
    sample = questions[len(questions) // 3]["qid"]
    for language in FOREIGN_LANGUAGES:
        print(f"【E3 多语言】同一条问题的{LANGUAGE_NAMES[language]}说法：{cache['questions'][language][sample]}")


def rerank_sample(questions):
    """按知识域抽样：报告类抽十分之一，流程类抽一半，政策类全取。"""
    sample = []
    for doc_type, stride in (("report", RERANK_STRIDES["report"]), ("faq", RERANK_STRIDES["faq"]), ("policy", 1)):
        sample += [question for question in questions if question["doc_type"] == doc_type][::stride]
    return sample


def rerank_one_language(retriever, reranker, questions, query_texts):
    """对一种语言跑完重排，返回 (重排前 top-1 命中数, 重排后 top-1 命中数, 金标在候选里的题数, 重排耗时中位秒数)。"""
    before = after = in_candidates = 0
    latencies = []
    for question in questions:
        query = query_texts[question["qid"]]
        hits, _ = retriever.search(query, top_k=RERANK_CANDIDATES, doc_type=question["doc_type"],
                                   scope=scope_of(question), version=1)
        ids = [hit.chunk_id for hit in hits]
        in_candidates += question["gold"][0] in ids
        started = time.perf_counter()
        scores = reranker.score(query, [hit.text for hit in hits])
        latencies.append(time.perf_counter() - started)
        best = max(range(len(hits)), key=lambda index: scores[index])
        before += bool(ids) and ids[0] == question["gold"][0]
        after += hits[best].chunk_id == question["gold"][0]
    return before, after, in_candidates, statistics.median(latencies)


def rerank_report(retriever, reranker, questions, cache):
    if reranker is None or not cache:
        return
    questions = rerank_sample(questions)
    for language in ("zh",) + FOREIGN_LANGUAGES:
        before, after, in_candidates, latency = rerank_one_language(retriever, reranker, questions, cache["translated_zh"][language])
        print(f"【E4 重排】{LANGUAGE_NAMES[language]} {len(questions)} 个问题，混合检索结果（最多 {RERANK_CANDIDATES} 个候选）交给重排模型："
              f"top-1 命中 {rate(before, len(questions))} 变为 {rate(after, len(questions))}，"
              f"金标本来就在候选里 {rate(in_candidates, len(questions))}，重排耗时中位 {latency * 1000:.0f} 毫秒")


def whole_doc_chunks():
    """流程文档整篇当一块。"""
    chunks = []
    for doc in kb.FAQ_DOCS:
        chunks.append({"chunk_id": doc["doc_id"], "doc_type": "faq", "scope": doc["doc_id"], "heading": doc["title"],
                       "text": f"{doc['title']}：{doc_body(doc)}", "version": 1})
    return chunks


def doc_body(doc):
    return "".join(f"{heading}：{text}" for heading, text in doc["sections"])


def window_chunks():
    """流程文档按固定长度滑窗切块，不管小节边界。"""
    chunks = []
    for doc in kb.FAQ_DOCS:
        body = doc_body(doc)
        for index, start in enumerate(range(0, len(body), WINDOW_STEP)):
            piece = body[start:start + WINDOW]
            if len(piece.strip()) < WINDOW_STEP // 2:
                continue
            chunks.append({"chunk_id": f"{doc['doc_id']}@w{index:02d}", "doc_type": "faq", "scope": doc["doc_id"],
                           "heading": doc["title"], "text": f"{doc['title']}：{piece}", "version": 1,
                           "doc_start": start, "doc_end": start + len(piece)})
    return chunks


def section_offsets(doc):
    """每个小节在整篇正文里的 (起点, 终点)，字符位置。"""
    offsets = []
    position = 0
    for heading, text in doc["sections"]:
        length = len(f"{heading}：{text}")
        offsets.append((position, position + length))
        position += length
    return offsets


def window_gold_ids(question, windows):
    """滑窗不按小节切，金标只能退一步：盖住金标小节一半以上文字的窗口都算对。"""
    doc_id, section_index = question["gold"][0].split("#")
    start, end = section_offsets(next(item for item in kb.FAQ_DOCS if item["doc_id"] == doc_id))[int(section_index)]
    return [window["chunk_id"] for window in windows
            if window["scope"] == doc_id and min(window["doc_end"], end) - max(window["doc_start"], start) >= (end - start) * WINDOW_GOLD_COVERAGE]


def chunking_report(client, encoder, faq_questions):
    section_chunks = [chunk for chunk in kb.build_chunks() if chunk["doc_type"] == "faq"]
    windows = window_chunks()
    strategies = (
        ("整篇一块", whole_doc_chunks(), lambda question, ids: ids[0] == question["gold"][0].split("#")[0]),
        ("按小节切块", section_chunks, lambda question, ids: ids[0] == question["gold"][0]),
        (f"固定长度滑窗（{WINDOW} 字，步长 {WINDOW_STEP}）", windows, lambda question, ids: ids[0] in window_gold_ids(question, windows)),
    )
    for name, chunks, is_fine_hit in strategies:
        retriever = build_collection(client, "kb_chunking", encoder, chunks)
        doc_hits = fine_hits = context_chars = 0
        for question in faq_questions:
            hits, _ = retriever.search(question["text"], top_k=3, doc_type="faq", version=1)
            ids = [hit.chunk_id for hit in hits]
            doc_hits += bool(ids) and ids[0].split("#")[0].split("@")[0] == question["gold"][0].split("#")[0]
            fine_hits += bool(ids) and is_fine_hit(question, ids)
            context_chars += sum(len(hit.text) for hit in hits)
        total = len(faq_questions)
        print(f"【E4 切块】{name}：{len(chunks)} 块，平均每块 {sum(len(c['text']) for c in chunks) // len(chunks)} 字；"
              f"top-1 找对文档 {rate(doc_hits, total)}，top-1 正好是金标小块 {rate(fine_hits, total)}；top-3 交给模型共 {context_chars // total} 字")


def row_label(hit):
    return f"{hit.chunk_id.split('#')[1]}@v{hit.version}"


def tire_depth(hit):
    return hit.text[hit.text.index("轮胎剩余"):hit.text.index("轮胎剩余") + TIRE_DEPTH_TEXT_LENGTH]


def version_switch_report(client, collection, encoder, chunks):
    """复检后整份报告升一个版本：新旧版本并存，读取时按版本号过滤，回滚就是改回版本号。"""
    car_id = CAR_FOR_VERSION_SWITCH
    new_chunks = []
    for chunk in chunks:
        if chunk["scope"] != car_id:
            continue
        updated = {**chunk, "version": 2}
        if chunk["chunk_id"] == f"{car_id}#exterior":
            updated["text"] = re.sub(r"最浅 \d\.\d 毫米", f"最浅 {REINSPECTED_TIRE_MM} 毫米", chunk["text"])
        if chunk["chunk_id"] == f"{car_id}#verdict":
            updated["text"] = chunk["text"].replace("检测结论为：通过检测，可上架", "检测结论为：通过检测，轮胎建议更换")
        new_chunks.append(updated)
    _, seconds = store.ingest(client, collection, encoder, new_chunks)
    retriever = store.Retriever(client, collection, encoder)
    question = "轮胎还剩多少毫米？"
    without_version, _ = retriever.search(question, top_k=3, doc_type="report", scope=car_id)
    version_two, _ = retriever.search(question, top_k=3, doc_type="report", scope=car_id, version=2)
    version_one, _ = retriever.search(question, top_k=3, doc_type="report", scope=car_id, version=1)
    rows = client.query(collection, filter=store.build_filter(scope=car_id), output_fields=["row_id"])
    print(f"【E8 版本切换】{car_id} 复检后 {len(new_chunks)} 块以版本 2 写入，耗时 {seconds['write']:.2f} 秒；此时该车的行数 {len(rows)}，新旧版本并存")
    print(f"【E8 版本切换】不写版本条件检索，前 3 名是 {[row_label(hit) for hit in without_version]}，"
          f"新旧版本混在一起；写 version == 2 后前 3 名是 {[row_label(hit) for hit in version_two]}")
    print(f"【E8 版本切换】版本 2 查到的轮胎深度：{tire_depth(version_two[0])}；回滚到版本 1 查到：{tire_depth(version_one[0])}")
    client.delete(collection, filter=store.build_filter(scope=car_id, version=1))
    client.flush(collection)
    rows = client.query(collection, filter=store.build_filter(scope=car_id), output_fields=["row_id"])
    print(f"【E8 版本切换】删除版本 1 后该车的行数 {len(rows)}，只剩新版本")
