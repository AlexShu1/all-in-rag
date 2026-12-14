"""评测用的小工具：命中率统计、取中位数。"""
import statistics


def scope_of(question):
    """报告问题按车过滤，政策问题按国家过滤；流程问题不限范围，因为买家提问时不会说出文档名。"""
    return question["scope"] if question["doc_type"] in ("report", "policy") else None


def top_hits(questions, search, top_k=3):
    """search(question) 返回排好序的块 id 列表。返回 (top-1 命中数, top-k 命中数, 问题数)。"""
    first = 0
    within = 0
    for question in questions:
        ids = search(question)[:top_k]
        first += bool(ids) and ids[0] in question["gold"]
        within += any(chunk_id in question["gold"] for chunk_id in ids)
    return first, within, len(questions)


def rate(hit, total):
    return f"{hit}/{total}"


def median(values):
    return statistics.median(values)
