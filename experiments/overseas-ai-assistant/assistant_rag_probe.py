"""海外买家 AI 导购助手实测：范围过滤的先后、跨语言问答检索、检测报告的切块方式。

知识库是合成的中文示例：12 份车辆检测报告（每份 10 个章节）加 10 篇出口流程问答，
流程口径仅为演示，不是真实业务规则。金标是每条问题对应的章节或文档，由数据定义直接给出。
结论只说明机制，不代表线上指标。
"""
import argparse
import math
import re

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "BAAI/bge-m3"
TOP_K = 5
TOP_3 = 3
WINDOW = 100
STEP = 85
FULL_EVIDENCE_RATIO = 0.9
CLEAN_HIT_RATIO = 0.8
LANGS = ("zh", "en", "ru")
LANG_NAMES = {"zh": "中文", "en": "英文", "ru": "俄文"}

# (品牌, 车系, 年款, 万公里, 过户次数, 发动机渗油, 底盘托底, 事故类型, 泡水, 空调, 评级)
CARS = [
    ("丰田", "卡罗拉", 2021, 4.2, 1, False, False, "非事故", "无泡水", "制冷正常", "A"),
    ("比亚迪", "宋PLUS", 2022, 2.5, 0, False, False, "非事故", "无泡水", "制冷正常", "A"),
    ("宝马", "3系", 2021, 3.1, 2, True, False, "一般修复", "无泡水", "制冷正常", "B"),
    ("日产", "轩逸", 2021, 4.6, 1, False, True, "非事故", "无泡水", "制冷偏弱", "B"),
    ("大众", "帕萨特", 2022, 2.2, 1, False, False, "非事故", "泡水", "制冷正常", "C"),
    ("奔驰", "C级", 2021, 3.0, 3, True, True, "结构事故", "无泡水", "制冷正常", "C"),
    ("本田", "CR-V", 2021, 3.9, 2, True, True, "一般修复", "无泡水", "制冷偏弱", "C"),
    ("奥迪", "A6L", 2021, 3.8, 2, False, False, "非事故", "泡水", "制冷正常", "C"),
    ("吉利", "星越L", 2022, 2.7, 0, False, False, "非事故", "无泡水", "制冷正常", "A"),
    ("长城", "炮", 2021, 4.4, 1, False, True, "非事故", "无泡水", "制冷偏弱", "B"),
    ("丰田", "凯美瑞", 2022, 2.0, 0, False, False, "非事故", "无泡水", "制冷正常", "A"),
    ("别克", "GL8", 2021, 4.7, 2, True, False, "一般修复", "无泡水", "制冷正常", "B"),
]
ACCIDENT_TEXT = {
    "非事故": "A、B、C 柱和前后纵梁无切割、焊接和褶皱，水箱框架原厂未拆，属于非事故车。",
    "一般修复": "左前翼子板内衬有拆卸痕迹，水箱框架更换过，前后纵梁和 ABC 柱完好，属于一般事故修复车。",
    "结构事故": "右后纵梁有褶皱并做过拉伸修复，后排安全气囊已更换，属于结构性事故车。",
}
FLOOD_TEXT = {
    "无泡水": "座椅滑轨、安全带根部和地毯线束插头均无泥沙和锈蚀，无泡水痕迹。",
    "泡水": "主驾地板线束插头有泥沙残留，座椅滑轨锈蚀，地毯下有水渍，判定为泡水车。",
}
PAINT = ("有多处细微划痕，左后门有轻微凹陷", "前后保险杠有补漆，右前翼子板有划痕", "漆面状态良好，仅有正常使用痕迹")
TIRE = ("前轮胎纹偏浅，建议近期更换", "四轮胎纹均匀，可继续使用", "右前胎有轻微偏磨")
TREAD = (3, 6, 5)
WEAR = ("磨损明显，主驾座椅表皮有开裂", "有正常使用痕迹", "保养良好，几乎无磨损")
ODOR = ("有轻微烟味，建议做除味处理", "无异味", "有轻微皮革保养剂气味")

# (中文, 英文, 俄文, 金标章节)
REPORT_QUESTIONS = [
    ("这辆车有没有事故？", "Does this car have any accident history?",
     "Была ли эта машина в ДТП?", ("事故排查", "检测结论")),
    ("是泡水车吗？", "Is this a flood-damaged car?",
     "Это затопленный автомобиль?", ("水泡排查", "检测结论")),
    ("发动机漏油吗？", "Does the engine leak oil?",
     "Двигатель подтекает маслом?", ("发动机舱",)),
    ("空调制冷怎么样？", "Does the air conditioning cool well?",
     "Холодит ли кондиционер?", ("电器与路试",)),
    ("过户过几次？", "How many owners has it had?",
     "Сколько было владельцев?", ("车辆信息",)),
    ("表显里程是多少？", "What is the mileage on the odometer?",
     "Какой пробег по одометру?", ("车辆信息",)),
    ("轮胎磨损严重吗？", "Are the tires heavily worn?",
     "Сильно ли изношены шины?", ("外观检测",)),
    ("内饰磨损严重吗？", "Is the interior heavily worn?",
     "Сильно ли изношен салон?", ("内饰检测",)),
    ("底盘有没有托底？", "Has the undercarriage been scraped?",
     "Было ли касание днища?", ("底盘检测",)),
    ("综合评级是多少？", "What is the overall rating?",
     "Каков общий рейтинг?", ("检测结论",)),
]

FAQS = [
    ("锁车与定金", "买家下单需支付锁车定金，标准为车价的 10%，最低 500 美元。锁车有效期 7 天，逾期未付尾款定金不退，车源重新上架。"),
    ("付款方式", "支持美元电汇。尾款须在车辆出库发运前付清，到账以银行水单为准，到账约需 1 到 3 个工作日。"),
    ("结算币种与汇率", "车源统一美元计价，报价单汇率自生成起 24 小时内有效，超时需要重新询价。"),
    ("物流时效", "海运到杰贝阿里港约 20 天，到蒙巴萨港约 35 天，铁路运输到阿拉木图约 15 天，时效不含清关等待时间。"),
    ("出口单证", "每台车随车提供出口许可证、装箱单、商业发票和原产地证，买家需要提供收货人护照或公司注册文件。"),
    ("目的国准入", "车源均为左舵车辆。肯尼亚、坦桑尼亚等右舵国家不允许左舵车上牌，下单前请确认目的国的准入要求。"),
    ("关税与税费", "目的国进口关税、增值税和清关费用由买家承担，按目的国海关税则缴纳，与车价分开结算。"),
    ("退车与质保", "车辆出库前支持无理由退还定金，发运后不支持退车。发动机和变速箱提供 30 天或 1000 公里质保，以先到者为准。"),
    ("车辆检测", "每台车出具 259 项检测报告，覆盖外观、内饰、发动机舱、底盘以及事故、泡水、火烧排查，报告可在车源详情页下载。"),
    ("发票与合同", "尾款到账后 3 个工作日内开具商业发票和购车合同，电子版发送至买家邮箱。"),
]

# (中文, 英文, 俄文, 金标文档)
FAQ_QUESTIONS = [
    ("定金要付多少？", "How much deposit do I need to pay?",
     "Какой депозит нужно заплатить?", "锁车与定金"),
    ("锁车能锁多久？", "How long can a car be reserved for me?",
     "На сколько можно забронировать автомобиль?", "锁车与定金"),
    ("海运到迪拜要多久？", "How long does sea freight to Dubai take?",
     "Сколько идёт морем до Дубая?", "物流时效"),
    ("买完可以退吗？", "Can I return the car after purchase?",
     "Можно ли вернуть автомобиль после покупки?", "退车与质保"),
    ("右舵国家能上牌吗？", "Can I register it in a right-hand-drive country?",
     "Можно ли поставить на учёт в стране с правым рулём?", "目的国准入"),
    ("用什么货币结算？", "Which currency do you settle in?",
     "В какой валюте проходит оплата?", "结算币种与汇率"),
    ("关税谁承担？", "Who pays the import duty?",
     "Кто платит таможенную пошлину?", "关税与税费"),
    ("需要哪些出口单证？", "Which export documents are provided?",
     "Какие экспортные документы предоставляются?", "出口单证"),
]


def build_report(car, index):
    """返回 [(章节标题, 正文), ...]。"""
    brand, series, year, mileage, transfers, oil_leak, underside, accident, flood, ac, grade = car
    if flood == "泡水":
        verdict = "判定为泡水车。"
    else:
        verdict = {"结构事故": "右后纵梁受损修复，判定为结构性事故车。",
                   "一般修复": "有一般事故修复，结构件完好。",
                   "非事故": "无事故、无泡水、无火烧。"}[accident]
    return [
        ("车辆信息", f"{brand}{series}{year}款，表显里程 {mileage} 万公里，过户 {transfers} 次，使用性质为非营运。"),
        ("外观检测", f"漆面{PAINT[index % 3]}。轮胎剩余胎纹约 {TREAD[index % 3]} 毫米，{TIRE[index % 3]}。"),
        ("内饰检测", f"方向盘和主驾座椅{WEAR[index % 3]}，车内{ODOR[index % 3]}，各项功能按键正常。"),
        ("发动机舱", "发动机缸垫处有轻微渗油，建议定期观察，无维修拆装痕迹。" if oil_leak
         else "发动机无渗油无异响，变速箱油液位正常，无维修拆装痕迹。"),
        ("底盘检测", "底盘有轻微托底痕迹，但无变形，悬挂部件无渗漏。" if underside
         else "底盘无变形无锈蚀，半轴防尘套完好，悬挂部件无渗漏。"),
        ("事故排查", ACCIDENT_TEXT[accident]),
        ("水泡排查", FLOOD_TEXT[flood]),
        ("火烧排查", "发动机舱线束和内饰阻燃棉无熔化熏黑痕迹，无火烧痕迹。"),
        ("电器与路试", f"空调{ac}，车机、灯光和车窗升降正常，路试提速平顺，刹车无明显偏跑。"),
        ("检测结论", f"综合评级为 {grade}。{verdict}"),
    ]


class Embedder:
    def __init__(self, model_name, offline):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=offline)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=offline).eval()

    def __call__(self, texts, max_length=256):
        batch = self.tokenizer(list(texts), padding=True, truncation=True, max_length=max_length,
                               return_tensors="pt")
        with torch.no_grad():
            hidden = self.model(**batch).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(hidden, dim=-1)


def rank(scores, candidates):
    return sorted(candidates, key=lambda i: (-scores[i], i))


def bigram_tokens(text):
    runs = re.findall(r"[\u4e00-\u9fff]+", text)
    tokens = [run[i:i + 2] for run in runs for i in range(len(run) - 1)]
    return tokens + re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(tokenized_docs, query_tokens, k1=1.2, b=0.75):
    doc_count = len(tokenized_docs)
    doc_len = np.array([len(tokens) for tokens in tokenized_docs], dtype=float)
    avg_len = doc_len.mean() or 1.0
    scores = np.zeros(doc_count)
    for token in set(query_tokens):
        matched = [(i, tokens.count(token)) for i, tokens in enumerate(tokenized_docs) if token in tokens]
        if not matched:
            continue
        idf = math.log(1 + (doc_count - len(matched) + 0.5) / (len(matched) + 0.5))
        for i, tf in matched:
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len[i] / avg_len))
    return scores


def e1_scope_filter(embedder, reports, faqs):
    """所有车的报告章节和 FAQ 放在同一个库里，问的却是某一台车的情况。"""
    pool = [{"car_id": car_id, "title": title, "text": f"{title}：{body}"}
            for car_id, sections in enumerate(reports) for title, body in sections]
    pool += [{"car_id": None, "title": title, "text": f"{title}：{body}"} for title, body in faqs]
    pool_vectors = embedder([chunk["text"] for chunk in pool])
    questions = [question[0] for question in REPORT_QUESTIONS]
    question_vectors = embedder(questions, max_length=64)
    sims = (question_vectors @ pool_vectors.T).numpy()

    query_count = len(reports) * len(questions)
    foreign = kept = post_hit = pre_top1 = pre_top3 = 0
    for car_id in range(len(reports)):
        for row, question in enumerate(REPORT_QUESTIONS):
            gold = set(question[3])
            order = rank(sims[row], range(len(pool)))
            top = order[:TOP_K]
            foreign += sum(1 for i in top if pool[i]["car_id"] != car_id)
            mine = [i for i in top if pool[i]["car_id"] == car_id]
            kept += len(mine)
            post_hit += any(pool[i]["title"] in gold for i in mine)
            scoped = [i for i in order if pool[i]["car_id"] == car_id][:TOP_K]
            pre_top1 += pool[scoped[0]]["title"] in gold
            pre_top3 += any(pool[i]["title"] in gold for i in scoped[:TOP_3])

    print(f"[E1] {query_count} 条针对某一台车的问题，知识库里共 {len(pool)} 块")
    print(f"     先检索后过滤：前 {TOP_K} 块里 {foreign / (query_count * TOP_K):.0%} 是别的车或 FAQ，"
          f"过滤后平均只剩 {kept / query_count:.2f} 块，{post_hit / query_count:.0%} 的问题还找得到依据章节")
    print(f"     先过滤后检索：top-1 命中依据章节 {pre_top1 / query_count:.0%}，top-{TOP_3} 命中 {pre_top3 / query_count:.0%}")
    order = rank(sims[0], range(len(pool)))[:TOP_3]
    shown = "；".join(f"车{pool[i]['car_id']}·{pool[i]['title']}" for i in order)
    print(f"     示例：问「车 4 {questions[0]}」不过滤时的前 {TOP_3} 块 → {shown}")


def score_ranking(titles, gold, scores):
    """返回 (top-1 是否金标, 金标最高名次的倒数排名，3 名以外记 0)。"""
    if not np.any(scores):
        return False, 0.0
    ordered = rank(scores, range(len(titles)))
    reciprocal = next((1.0 / position for position, i in enumerate(ordered[:TOP_3], start=1)
                       if titles[i] in gold), 0.0)
    return titles[ordered[0]] in gold, reciprocal


def evaluate_scope(questions, lang_index, titles, tokenized, vectors):
    """在一个候选集上评估一批问题，返回 {方法: [(top-1 命中, 倒数排名)]}。"""
    hits = {"BM25": [], "向量": []}
    for row, question in enumerate(questions):
        gold = (question[3],) if isinstance(question[3], str) else question[3]
        lexical = bm25_scores(tokenized, bigram_tokens(question[lang_index]))
        for method, scores in (("BM25", lexical), ("向量", vectors[row])):
            hits[method].append(score_ranking(titles, gold, scores))
    return hits


def collect_hits(embedder, lang_index, reports, report_vectors, faqs, faq_vectors):
    section_count = len(reports[0])
    report_questions = embedder([question[lang_index] for question in REPORT_QUESTIONS], max_length=64)
    faq_questions = embedder([question[lang_index] for question in FAQ_QUESTIONS], max_length=64)
    report_hits = {"BM25": [], "向量": []}
    for car_id, sections in enumerate(reports):
        sims = (report_questions @ report_vectors[car_id * section_count:(car_id + 1) * section_count].T).numpy()
        tokens = [bigram_tokens(body) for _, body in sections]
        part = evaluate_scope(REPORT_QUESTIONS, lang_index, [title for title, _ in sections], tokens, sims)
        for method, pairs in part.items():
            report_hits[method].extend(pairs)
    faq_sims = (faq_questions @ faq_vectors.T).numpy()
    faq_tokens = [bigram_tokens(body) for _, body in faqs]
    faq_hits = evaluate_scope(FAQ_QUESTIONS, lang_index, [title for title, _ in faqs], faq_tokens, faq_sims)
    return report_hits, faq_hits


def format_hits(pairs):
    return f"{np.mean([hit for hit, _ in pairs]):.2f}/{np.mean([reciprocal for _, reciprocal in pairs]):.2f}"


def e2_cross_lingual(embedder, reports, report_vectors, faqs, faq_vectors):
    print(f"[E2] 范围限定后（报告问题只在该车的章节里找，流程问题在 {len(faqs)} 篇里找）："
          f"top-1 准确率 / MRR@{TOP_3}")
    for lang_index, lang in enumerate(LANGS):
        report_hits, faq_hits = collect_hits(embedder, lang_index, reports, report_vectors, faqs, faq_vectors)
        print(f"     {LANG_NAMES[lang]}  报告类 BM25 {format_hits(report_hits['BM25'])}"
              f"  向量 {format_hits(report_hits['向量'])}"
              f"   流程类 BM25 {format_hits(faq_hits['BM25'])}  向量 {format_hits(faq_hits['向量'])}")
    print("     知识库和查询不在同一种语言时，关键词基本失效；向量能跨语言，但准确率有折损")


def build_layouts(reports):
    """每份报告拼成纯文本，并记下各章节标题、正文在文本里的位置：[(全文, [(标题, 标题位置, 正文位置), ...])]。"""
    layouts = []
    for sections in reports:
        full, spans = "", []
        for title, body in sections:
            title_start = len(full)
            full += title
            body_start = len(full)
            full += body
            spans.append((title, (title_start, body_start), (body_start, len(full))))
        layouts.append((full, spans))
    return layouts


def build_fixed_chunks(layouts):
    """按固定长度滑窗切块，并记下每块的位置和所在报告的章节布局。"""
    chunks, ranges = [], []
    for car_id, (full, spans) in enumerate(layouts):
        starts = list(range(0, max(len(full) - WINDOW, 0) + 1, STEP))
        if starts[-1] + WINDOW < len(full):
            starts.append(len(full) - WINDOW)
        for start in starts:
            chunks.append((car_id, full[start:start + WINDOW]))
            ranges.append((car_id, (start, start + WINDOW), spans))
    return chunks, ranges


def overlapped(start, end, span):
    return max(0, min(end, span[1]) - max(start, span[0]))


def judge_chunk(start, end, spans, gold):
    """只对着金标衡量一个块：(含完整金标证据, 金标内容纯度, 带金标章节标题)。"""
    best_coverage, gold_inside, titled = 0.0, 0, False
    for title, title_span, body_span in spans:
        section_inside = sum(overlapped(start, end, span) for span in (title_span, body_span))
        section_len = title_span[1] - title_span[0] + body_span[1] - body_span[0]
        if title in gold:
            best_coverage = max(best_coverage, section_inside / section_len)
            gold_inside += section_inside
            titled = titled or overlapped(start, end, title_span) == title_span[1] - title_span[0]
    return best_coverage >= FULL_EVIDENCE_RATIO, gold_inside / (end - start), titled


def e3_chunking(embedder, reports, report_vectors):
    """报告按章节切成 10 块，对比无视章节的固定长度滑窗。"""
    section_count = len(reports[0])
    layouts = build_layouts(reports)
    fixed_chunks, ranges = build_fixed_chunks(layouts)
    fixed_vectors = embedder([text for _, text in fixed_chunks])
    vectors = embedder([question[0] for question in REPORT_QUESTIONS], max_length=64)
    verdicts = {"按章节": [], "滑窗": []}
    for car_id, sections in enumerate(reports):
        _, spans = layouts[car_id]
        fixed_ids = [i for i, (chunk_car, _) in enumerate(fixed_chunks) if chunk_car == car_id]
        fixed_sims = (vectors @ fixed_vectors[fixed_ids].T).numpy()
        section_sims = (vectors @ report_vectors[car_id * section_count:(car_id + 1) * section_count].T).numpy()
        for row, question in enumerate(REPORT_QUESTIONS):
            gold = set(question[3])
            best = rank(section_sims[row], range(section_count))[0]
            verdicts["按章节"].append(judge_chunk(spans[best][1][0], spans[best][2][1], spans, gold))
            best_window = fixed_ids[rank(fixed_sims[row], range(len(fixed_ids)))[0]]
            verdicts["滑窗"].append(judge_chunk(*ranges[best_window][1], spans, gold))

    print(f"[E3] {len(reports)} 份报告 × {len(REPORT_QUESTIONS)} 个中文问题，只看 top-1 那一块："
          f"按章节切共 {len(reports) * section_count} 块，固定 {WINDOW} 字滑窗共 {len(fixed_chunks)} 块")
    for method, triples in verdicts.items():
        clean = np.mean([full and purity >= CLEAN_HIT_RATIO for full, purity, _ in triples])
        print(f"     {method}：含完整金标证据 {np.mean([v[0] for v in triples]):.0%}，"
              f"金标内容纯度 {np.mean([v[1] for v in triples]):.0%}，"
              f"证据完整且纯度不低于八成 {clean:.0%}，带章节标题 {np.mean([v[2] for v in triples]):.0%}")
    print(f"     滑窗样例（第二块从句子中间开始，三个章节挤在一块）：{fixed_chunks[1][1]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--offline", action="store_true", help="模型已在本地时不去网络解析")
    args = parser.parse_args()

    reports = [build_report(car, index) for index, car in enumerate(CARS)]
    faqs = [(title, body) for title, body in FAQS]
    embedder = Embedder(args.model, args.offline)
    report_vectors = embedder([f"{title}：{body}" for sections in reports for title, body in sections])
    faq_vectors = embedder([f"{title}：{body}" for title, body in faqs])
    print(f"知识库：{len(reports)} 份检测报告（每份 {len(reports[0])} 章）加 {len(faqs)} 篇流程问答；"
          f"向量模型 {args.model}，维度 {report_vectors.shape[1]}；torch {torch.__version__}")
    e1_scope_filter(embedder, reports, faqs)
    e2_cross_lingual(embedder, reports, report_vectors, faqs, faq_vectors)
    e3_chunking(embedder, reports, report_vectors)


if __name__ == "__main__":
    main()
