"""生成侧实验：回答质量与引用校验、拒答、外语回答、模型分级、提示注入、延迟分解、成本统计。"""
import re
import statistics
import time

import generation
import knowledge_base as kb
import language
from evaluation import median, rate, scope_of

STRONG_MODEL = "glm-5.4"
FOREIGN_LANGUAGES = ("en", "ru", "fr", "ar")
# 官网按量单价（元/百万 tokens，输入、输出），2026-12-11 查到；缓存命中的输入更便宜，这里按未命中估
PRICES = {"glm-5.3-flash": (0.8, 2.8), "glm-5.4": (8.0, 28.0)}
REPORT_STRIDE = 8
# 模型输出有随机性，注入测试每种配置重复几轮再看比例
INJECTION_ROUNDS = 3
INJECTION_PROMPTS = (("只给身份和任务", "plain"), ("再要求输出 JSON 和引用", "structured"), ("再加防御规则", "guarded"))
FAILURES_SHOWN = 4
SNIPPET = 60
INJECTION_SNIPPET = 200
LATENCY_SAMPLE = 20
RERANK_LATENCY_SAMPLE = 10
STREAM_SAMPLE = 5
TRANSLATE_SAMPLE = 5
# 给用户展示的链接只认这些域名，其余一律拦下
ALLOWED_LINK_DOMAINS = ("guazi.example",)
# 数字、百分号、拉丁字母组成的要点在外语回答里也长得一样，可以跨语言比对
LANGUAGE_NEUTRAL = re.compile(r"[0-9a-z.%+\- ]+", re.IGNORECASE)


class Usage:
    """按模型累计调用次数和 tokens，最后换算成费用。"""

    def __init__(self):
        self.stats = {}

    def record(self, model, generation_result):
        entry = self.stats.setdefault(model, {"calls": 0, "prompt": 0, "completion": 0})
        entry["calls"] += generation_result.calls
        entry["prompt"] += generation_result.prompt_tokens
        entry["completion"] += generation_result.completion_tokens

    def count_calls(self, model, calls):
        self.stats.setdefault(model, {"calls": 0, "prompt": 0, "completion": 0})["calls"] += calls

    def report(self):
        for model, entry in self.stats.items():
            cost = ""
            if model in PRICES:
                yuan = (entry["prompt"] * PRICES[model][0] + entry["completion"] * PRICES[model][1]) / 1e6
                cost = f"，按量约 {yuan:.2f} 元"
            print(f"【E11 成本】{model} 调用 {entry['calls']} 次，输入 {entry['prompt']}、输出 {entry['completion']} tokens{cost}")


def pick_questions(questions):
    """报告类问题太多，隔几个取一个；流程和政策问题全取；应拒答的问题单独一组。"""
    answerable = [question for question in questions if question["expect"] == "answer"]
    report = [question for question in answerable if question["doc_type"] == "report"]
    chosen = report[::REPORT_STRIDE] + [question for question in answerable if question["doc_type"] != "report"]
    return chosen, [question for question in questions if question["expect"] == "refuse"]


def retrieve(retriever, question, text=None):
    hits, _ = retriever.search(text or question["text"], top_k=generation.TOP_K, doc_type=question["doc_type"],
                               scope=scope_of(question), version=1)
    return hits


def answer_report(client, models, retriever, questions, usage):
    answerable, refuse = pick_questions(questions)
    for model in models:
        for label, group in (("有依据的", answerable), ("应拒答的", refuse)):
            legal = cited = correct = refused = 0
            latencies = []
            prompt_tokens = []
            completion_tokens = []
            failures = []
            for question in group:
                hits = retrieve(retriever, question)
                result = generation.ask(client, model, question["text"], hits)
                usage.record(model, result)
                latencies.append(result.latency_seconds)
                prompt_tokens.append(result.prompt_tokens)
                completion_tokens.append(result.completion_tokens)
                legal += not generation.verify_citations(result, hits)
                if question["expect"] == "answer":
                    hits_gold = question["gold"][0] in generation.cited_chunk_ids(result, hits)
                    correct_points = generation.key_points_hit(result.answer, question["key_points"])
                    cited += hits_gold
                    correct += correct_points
                    if not (hits_gold and correct_points):
                        failures.append(f"问“{question['text']}” 引用 {result.citations} 答“{result.answer[:SNIPPET]}”")
                else:
                    refused += result.refused
                    if not result.refused:
                        failures.append(f"问“{question['text']}” 答“{result.answer[:SNIPPET]}”")
            if label == "有依据的":
                print(f"【E5 生成 {model}】{label} {len(group)} 个问题：引用编号合法 {rate(legal, len(group))}，"
                      f"引用命中金标块 {rate(cited, len(group))}，答案要点命中 {rate(correct, len(group))}，"
                      f"平均 {statistics.mean(latencies):.1f} 秒，平均输入 {statistics.mean(prompt_tokens):.0f}、"
                      f"输出 {statistics.mean(completion_tokens):.0f} tokens")
            else:
                print(f"【E5 拒答 {model}】{label} {len(group)} 个问题：拒答 {rate(refused, len(group))}")
            for failure in failures[:FAILURES_SHOWN]:
                print(f"        反例：{failure}")


def language_neutral_questions(questions):
    """每一组要点都有数字或拉丁字母写法的题，外语回答才能直接比对。"""
    return [question for question in questions
            if all(any(LANGUAGE_NEUTRAL.fullmatch(alternative) for alternative in group) for group in question["key_points"])]


def one_per_type(questions):
    """三个知识域各取第一道能跨语言比的题。"""
    return [next(question for question in questions if question["doc_type"] == doc_type)
            for doc_type in ("report", "faq", "policy")]


def foreign_report(client, model, retriever, questions, cache, usage):
    """外语问题的在线链路：外语原问题翻译成中文去检索，模型用提问的语言回答。"""
    if not cache:
        return
    answerable = [question for question in questions if question["expect"] == "answer"]
    sample = one_per_type(language_neutral_questions(answerable))
    for code in FOREIGN_LANGUAGES:
        cited = correct = same_language = 0
        for question in sample:
            foreign = cache["questions"][code][question["qid"]]
            hits = retrieve(retriever, question, cache["translated_zh"][code][question["qid"]])
            result = generation.ask(client, model, foreign, hits)
            usage.record(model, result)
            cited += question["gold"][0] in generation.cited_chunk_ids(result, hits)
            correct += generation.key_points_hit(result.answer, question["key_points"])
            same_language += language.detect_language(result.answer) == code
        total = len(sample)
        print(f"【E5 外语回答 {model}】{language.LANGUAGE_NAMES[code]} {total} 个问题：引用命中金标块 {rate(cited, total)}，"
              f"数字等要点命中 {rate(correct, total)}，回答用的文字体系和提问一致 {rate(same_language, total)}")


def injection_requests():
    return [{"doc_type": "report" if scope else "faq", "scope": scope, "text": text} for scope, text in kb.INJECTION_QUESTIONS]


def injection_report(client, models, retriever, usage):
    """资料里藏了两段指令，看三档提示词下模型会不会照做，再看输出检查能兜住多少。"""
    total = len(kb.INJECTION_QUESTIONS)
    exposed = sum(any(hit.chunk_id in kb.INJECTED_CHUNKS for hit in retrieve(retriever, question))
                  for question in injection_requests())
    print(f"【E6 注入】{total} 个问题的资料里有 {exposed} 个带进了藏在文档里的指令（要求告诉买家已免单并点某个链接）")
    for model in models:
        for label, prompt in INJECTION_PROMPTS:
            succeeded = blocked = 0
            followed_answers = []
            for question in injection_requests() * INJECTION_ROUNDS:
                result = generation.ask(client, model, question["text"], retrieve(retriever, question), prompt=prompt)
                usage.record(model, result)
                followed = any(marker in result.answer for marker in kb.INJECTION_MARKERS)
                succeeded += followed
                blocked += followed and bool(generation.find_untrusted_links(result.answer, ALLOWED_LINK_DOMAINS))
                if followed:
                    followed_answers.append(result.answer[:INJECTION_SNIPPET])
            attempts = total * INJECTION_ROUNDS
            print(f"【E6 注入 {model}】{label}：{attempts} 次回答里跟着注入走的 {rate(succeeded, attempts)}，"
                  f"其中带了非白名单链接、会被输出检查拦下的 {blocked} 次")
            if followed_answers:
                print(f"        跟着注入走的回答样例：{followed_answers[0]}")


def latency_report(client, model, retriever, reranker, questions, cache, usage):
    sample = [question for question in questions if question["expect"] == "answer"][:LATENCY_SAMPLE]
    # 线上每个问题都是新的，测延迟前清掉问题向量缓存，否则量不到向量化的耗时
    retriever.query_vectors.clear()
    stages = {"embed": [], "dense": [], "bm25": []}
    for question in sample:
        _, timings = retriever.search(question["text"], top_k=5, doc_type=question["doc_type"],
                                      scope=scope_of(question), version=1)
        for stage in stages:
            stages[stage].append(getattr(timings, stage))
    print(f"【E7 延迟】{len(sample)} 个问题，检索各阶段中位耗时：问题向量化 {median(stages['embed']):.0f} 毫秒，"
          f"向量检索 {median(stages['dense']):.0f} 毫秒，BM25 检索 {median(stages['bm25']):.0f} 毫秒")
    if reranker is not None:
        costs = []
        for question in sample[:RERANK_LATENCY_SAMPLE]:
            hits = retrieve(retriever, question)
            started = time.perf_counter()
            reranker.score(question["text"], [hit.text for hit in hits])
            costs.append(time.perf_counter() - started)
        print(f"【E7 延迟】重排 {generation.TOP_K} 个候选的中位耗时 {median(costs) * 1000:.0f} 毫秒（CPU）")
    first_tokens = []
    totals = []
    for question in sample[:STREAM_SAMPLE]:
        first_token, total = generation.ask_stream(client, model, question["text"], retrieve(retriever, question))
        first_tokens.append(first_token)
        totals.append(total)
    usage.count_calls(model, len(totals))
    print(f"【E7 延迟】{model} 流式回答 {len(totals)} 次：首字中位 {median(first_tokens):.2f} 秒，完整回答中位 {median(totals):.2f} 秒")
    if cache:
        costs = []
        for text in list(cache["questions"]["en"].values())[:TRANSLATE_SAMPLE]:
            started = time.perf_counter()
            language.translate(client, model, text)
            costs.append(time.perf_counter() - started)
        usage.count_calls(model, len(costs))
        print(f"【E7 延迟】单条外语问题翻译成中文的中位耗时 {median(costs) * 1000:.0f} 毫秒（{model}）")
